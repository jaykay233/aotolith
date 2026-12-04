#!/usr/bin/env python3
"""Keep the QK GEMM's B operand in F16 to halve its bandwidth.

§35.2 closed the arithmetic: the QK GEMM re-reads its B operand once per 7-row
M-block, which is 237 GB over a 10k run, and 237 GB in the measured 26.88 s is
8.83 GB/s against a 9.0 GB/s 8-core DRAM ceiling. The kernel is a bandwidth stream
with the FMA units at 20%, so halving the bytes is worth more than any arithmetic
change.

`K_f32` is 4 bytes per element and is written by the pack purely so `simd_gemm` can
`vle32` it. This keeps the packed tile as `_Float16` instead (32 KB instead of
64 KB), widening each B vector once inside the microkernel with `vfwcvt` before a
non-widening `vfmacc`. Per 7-row block that trades one `vle32` for one `vle16` plus
one `vfwcvt`, so arithmetic per MAC rises while bytes halve - the right trade with
5x of FMA throughput unused.

Bit-exactness: the values accumulated are `(float) k_f16[dk]`, exactly what the
previously stored `K_f32` held, and the kk loop still runs in ascending order with a
single rounding per element. Nothing about the summation order changes.

Touches four places, all of which must agree on the per-thread scratch stride:
  simd-gemm.h is not touched; the kernel lives with the other attention helpers in
  spacemit/ssm_conv_rvv.cpp, and ops.cpp/ime.cpp agree on the added 32 KB.

Usage: fa_qk_f16b.py [--revert]
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"
KER = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ssm_conv_rvv.cpp"
IME = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

# ---------------------------------------------------------------- declarations
DECL_OLD = """void fa_k_pack_transposed(const uint16_t * k_row0, int64_t row_stride_bytes,
                          int kv_tile, int64_t dk_total, int kv_tile_sz, float * dst);
}
#endif"""

DECL_NEW = """void fa_k_pack_transposed(const uint16_t * k_row0, int64_t row_stride_bytes,
                          int kv_tile, int64_t dk_total, int kv_tile_sz, float * dst);
// F16 form of the same pack, feeding the f16-B GEMM below (see fa_qk_f16b.py).
void fa_k_pack_transposed_f16(const uint16_t * k_row0, int64_t row_stride_bytes,
                              int kv_tile, int64_t dk_total, int kv_tile_sz, uint16_t * dst);
// C[M x N] = A[M x K] * B[K x N] with B in F16; same accumulation order as
// simd_gemm_nc, so the result is bit-identical.
void fa_qk_gemm_f16b(float * C, const float * A, const uint16_t * B16, int M, int K, int N);
}
#endif"""

# ---------------------------------------------------------------- scratch stride
BASE_OLD = """        float * base  = (float *) params->wdata + ith*(Q_TILE_SZ*DK + 2*Q_TILE_SZ*KV_TILE_SZ + Q_TILE_SZ*DV + KV_TILE_SZ*DV + KV_TILE_SZ*DK + CACHE_LINE_SIZE_F32);"""

BASE_NEW = """        // Per-thread stride; KF16_FLOATS is the F16 K tile counted in float slots so
        // the whole block stays one `float *` stride. Must match ime.cpp's work_size.
        const int KF16_FLOATS = (int) ((KV_TILE_SZ * DK) / 2);
        float * base  = (float *) params->wdata + ith*(Q_TILE_SZ*DK + 2*Q_TILE_SZ*KV_TILE_SZ + Q_TILE_SZ*DV + KV_TILE_SZ*DV + KV_TILE_SZ*DK + KF16_FLOATS + CACHE_LINE_SIZE_F32);"""

PTR_OLD = """        float * K_f32  = V32 + KV_TILE_SZ * DV;
"""

PTR_NEW = """        float * K_f32  = V32 + KV_TILE_SZ * DV;
        uint16_t * K_f16 = (uint16_t *)(K_f32 + KV_TILE_SZ * DK);
"""

# ---------------------------------------------------------------- pack + gemm call
PACK_OLD = """#if defined(GGML_USE_CPU_RISCV64_SPACEMIT) && defined(__riscv_v_intrinsic)
            if (kv_type == GGML_TYPE_F16) {
                spacemit_kernels::rvv::fa_k_pack_transposed(
                        (const uint16_t *) ((const char *)k->data + ic*nbk1 + ik2*nbk2 + ik3*nbk3),
                        (int64_t) nbk1, kv_tile, DK, KV_TILE_SZ, K_f32);
            } else
#endif"""

PACK_NEW = """#if defined(GGML_USE_CPU_RISCV64_SPACEMIT) && defined(__riscv_v_intrinsic)
            if (kv_type == GGML_TYPE_F16) {
                spacemit_kernels::rvv::fa_k_pack_transposed_f16(
                        (const uint16_t *) ((const char *)k->data + ic*nbk1 + ik2*nbk2 + ik3*nbk3),
                        (int64_t) nbk1, kv_tile, DK, KV_TILE_SZ, K_f16);
            } else
#endif"""

GEMM_OLD = """            simd_gemm_nc(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);"""

GEMM_NEW = """#if defined(GGML_USE_CPU_RISCV64_SPACEMIT) && defined(__riscv_v_intrinsic)
            if (kv_type == GGML_TYPE_F16) {
                // B stays F16: half the bytes, which is what this GEMM is bound by.
                spacemit_kernels::rvv::fa_qk_gemm_f16b(KQ, (const float *)Q_q, K_f16,
                                                       (int) Q_TILE_SZ, (int) DK, (int) KV_TILE_SZ);
            } else
#endif
            simd_gemm_nc(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);"""

# ---------------------------------------------------------------- work_size
WS_OLD = """                    // Tiled flash attention scratch (tile sizes defined in common.h)
                    // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + padding
                    size_t prefill = sizeof(float) *
                                     (GGML_FA_TILE_Q * DK + 2 * GGML_FA_TILE_Q * GGML_FA_TILE_KV + GGML_FA_TILE_Q * DV +
                                      GGML_FA_TILE_KV * DV + GGML_FA_TILE_KV * DK) *
                                     n_tasks;"""

WS_NEW = """                    // Tiled flash attention scratch (tile sizes defined in common.h)
                    // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + K_f16 + padding
                    size_t prefill = sizeof(float) *
                                     (GGML_FA_TILE_Q * DK + 2 * GGML_FA_TILE_Q * GGML_FA_TILE_KV + GGML_FA_TILE_Q * DV +
                                      GGML_FA_TILE_KV * DV + GGML_FA_TILE_KV * DK +
                                      GGML_FA_TILE_KV * DK / 2) *
                                     n_tasks;"""

# ---------------------------------------------------------------- kernels
KER_ANCHOR = "// Blocked transpose of one K tile: K_f32[dk][tk] from K's natural [tk][dk]."

KER_CODE = r'''// F16 form of fa_k_pack_transposed: same blocked transpose, no widening, so it is
// a pure bit copy into K_f16[dk * kv_tile_sz + tk].
void fa_k_pack_transposed_f16(const uint16_t * k_row0, int64_t row_stride_bytes,
                              int kv_tile, int64_t dk_total, int kv_tile_sz, uint16_t * dst) {
    constexpr int BLK_D = 32;
    uint16_t scratch[64 * BLK_D];

    GGML_ASSERT(kv_tile <= 64 && kv_tile_sz >= kv_tile);

    for (int64_t dk0 = 0; dk0 < dk_total; dk0 += BLK_D) {
        const int nd = (int) (dk_total - dk0 < BLK_D ? dk_total - dk0 : BLK_D);

        for (int tk = 0; tk < kv_tile; ++tk) {
            const uint16_t * src = (const uint16_t *) ((const char *) k_row0 + (int64_t) tk * row_stride_bytes) + dk0;
            uint16_t *       out = scratch + (size_t) tk * BLK_D;
            int              p   = 0;
            while (p < nd) {
                const size_t vl = __riscv_vsetvl_e16m1((size_t) (nd - p));
                __riscv_vse16_v_u16m1(out + p, __riscv_vle16_v_u16m1(src + p, vl), vl);
                p += (int) vl;
            }
        }

        for (int dk = 0; dk < nd; ++dk) {
            uint16_t * out = dst + (size_t) (dk0 + dk) * kv_tile_sz;
            int        p   = 0;
            while (p < kv_tile) {
                const size_t      vl = __riscv_vsetvl_e16m4((size_t) (kv_tile - p));
                const vuint16m4_t v  = __riscv_vlse16_v_u16m4(scratch + (size_t) p * BLK_D + dk,
                                                              (ptrdiff_t) BLK_D * (ptrdiff_t) sizeof(uint16_t), vl);
                __riscv_vse16_v_u16m4(out + p, v, vl);
                p += (int) vl;
            }
        }
    }
}

// C[M x N] = A[M x K] * B[K x N] with B in F16, 7 rows per block like simd_gemm.
//
// B is re-read once per block, which is what bounds the QK GEMM (8.83 GB/s against
// a 9.0 GB/s ceiling). Keeping B as F16 halves those bytes; the widening is done
// once per B vector rather than being reloaded.
void fa_qk_gemm_f16b(float * C, const float * A, const uint16_t * B16, int M, int K, int N) {
    int ii = 0;
    for (; ii + 7 <= M; ii += 7) {
        for (int jj = 0; jj < N; ) {
            const size_t vl = __riscv_vsetvl_e32m4((size_t) (N - jj));

            vfloat32m4_t a0 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            vfloat32m4_t a1 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            vfloat32m4_t a2 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            vfloat32m4_t a3 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            vfloat32m4_t a4 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            vfloat32m4_t a5 = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            vfloat32m4_t a6 = __riscv_vfmv_v_f_f32m4(0.0f, vl);

            const _Float16 * Bp = (const _Float16 *) B16 + jj;

            for (int kk = 0; kk < K; ++kk) {
                const vfloat16m2_t h = __riscv_vle16_v_f16m2(Bp + (ptrdiff_t) kk * N, vl);
                const vfloat32m4_t b = __riscv_vfwcvt_f_f_v_f32m4(h, vl);

                a0 = __riscv_vfmacc_vf_f32m4(a0, A[0 * K + kk], b, vl);
                a1 = __riscv_vfmacc_vf_f32m4(a1, A[1 * K + kk], b, vl);
                a2 = __riscv_vfmacc_vf_f32m4(a2, A[2 * K + kk], b, vl);
                a3 = __riscv_vfmacc_vf_f32m4(a3, A[3 * K + kk], b, vl);
                a4 = __riscv_vfmacc_vf_f32m4(a4, A[4 * K + kk], b, vl);
                a5 = __riscv_vfmacc_vf_f32m4(a5, A[5 * K + kk], b, vl);
                a6 = __riscv_vfmacc_vf_f32m4(a6, A[6 * K + kk], b, vl);
            }

            __riscv_vse32_v_f32m4(C + jj + 0 * N, a0, vl);
            __riscv_vse32_v_f32m4(C + jj + 1 * N, a1, vl);
            __riscv_vse32_v_f32m4(C + jj + 2 * N, a2, vl);
            __riscv_vse32_v_f32m4(C + jj + 3 * N, a3, vl);
            __riscv_vse32_v_f32m4(C + jj + 4 * N, a4, vl);
            __riscv_vse32_v_f32m4(C + jj + 5 * N, a5, vl);
            __riscv_vse32_v_f32m4(C + jj + 6 * N, a6, vl);

            jj += (int) vl;
        }
        A += 7 * K;
        C += 7 * N;
    }

    for (; ii < M; ++ii) {
        for (int jj = 0; jj < N; ) {
            const size_t vl = __riscv_vsetvl_e32m4((size_t) (N - jj));
            vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            for (int kk = 0; kk < K; ++kk) {
                const vfloat16m2_t h = __riscv_vle16_v_f16m2((const _Float16 *) B16 + jj + (ptrdiff_t) kk * N, vl);
                acc = __riscv_vfmacc_vf_f32m4(acc, A[kk], __riscv_vfwcvt_f_f_v_f32m4(h, vl), vl);
            }
            __riscv_vse32_v_f32m4(C + jj, acc, vl);
            jj += (int) vl;
        }
        A += K;
        C += N;
    }
}

'''

EDITS_OPS = [(DECL_OLD, DECL_NEW), (BASE_OLD, BASE_NEW), (PTR_OLD, PTR_NEW),
             (PACK_OLD, PACK_NEW), (GEMM_OLD, GEMM_NEW)]
EDITS_KER = [(KER_ANCHOR, KER_CODE + KER_ANCHOR)]
EDITS_IME = [(WS_OLD, WS_NEW)]


def apply(path, edits, revert):
    src = open(path).read()
    for old, new in edits:
        a, b = (new, old) if revert else (old, new)
        if src.count(a) != 1:
            print("%s: anchor count %d for\n%s" % (path, src.count(a), a[:70]))
            return None
        src = src.replace(a, b, 1)
    return src


def main():
    revert = "--revert" in sys.argv
    if not revert and "fa_qk_gemm_f16b" in open(OPS).read():
        print("already applied")
        return 0

    ops = apply(OPS, EDITS_OPS, revert)
    ker = apply(KER, EDITS_KER, revert)
    ime = apply(IME, EDITS_IME, revert)
    if ops is None or ker is None or ime is None:
        return 1

    open(OPS, "w").write(ops)
    open(KER, "w").write(ker)
    open(IME, "w").write(ime)
    print("f16-B QK GEMM %s" % ("reverted" if revert else "applied"))
    return 0


sys.exit(main())
