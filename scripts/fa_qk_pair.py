"""Run the QK GEMM on two KV tiles at once, at N = 128 instead of N = 64.

Section 51's in-process benchmark (scripts/fa_gemm_bench2.py) measured one
`simd_gemm_nc` call at M=512 K=256 on a flat L2-resident buffer:

    N=32  x4    0.978 ms/call   3.913 ms total   1.07 GMAC/s
    N=64  x2    1.013 ms/call   2.027 ms total   4.14 GMAC/s
    N=128 x1    1.046 ms/call   1.046 ms total  16.04 GMAC/s
    N=256 x1    1.948 ms/call   1.948 ms total  17.23 GMAC/s

Cost per call is flat across N = 32/64/128 and doubles only at 256. Inside the process
`csrr vlenb` is 128, so an f32 m4 group is 128 lanes wide, and the machine charges for the
lanes it reserves rather than the lanes it uses. QK's N is DK = 64, so half of every
group was idle. PV's N is DV = 256 and was already full width, which is why section 51's
m8 test on PV found nothing.

This pairs two adjacent KV tiles into one QK call at N = 128 and halves QK's instruction
count. QK at 0.645 ms/tile and 42.8% of attention thread-seconds is the largest identified
item left in the kernel.

Bit-exactness:

  - `simd_gemm_nc` overwrites C, and a GEMM has no cross-lane operation, so column j of
    the pair goes through exactly the same sequence of vfmacc as column j of a lone tile.
  - The softmax still advances one 64-tile at a time, in the same order, so `M`, `S` and
    the `expf(Mold - Mnew)` rescale sequence are unchanged. That sequence is what the
    masked anchor detects when the tile height itself is changed (section 43.2), so it is
    the part that must not move, and it does not.
  - PV stays per tile: the rescale of `VKQ32` sits between the two tiles' contributions, so
    merging them would change the accumulation order. It gets a row stride instead, since
    KQ now holds 128 columns and PV reads 64 of them.

Skipping is preserved. The mask for both halves is built before the GEMM so a fully-masked
pair still costs nothing but the mask scan, and a half that is masked out is skipped before
it touches `VKQ32`, exactly as before.

Usage: fa_qk_pair.py [--revert]
"""
import sys

ROOT = "/home/bianbu/workspace/llama.cpp-omni/"
OPS = ROOT + "ggml/src/ggml-cpu/ops.cpp"
SG = ROOT + "ggml/src/ggml-cpu/simd-gemm.h"
RV = ROOT + "ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp"
SSM = ROOT + "ggml/src/ggml-cpu/spacemit/ssm_conv_rvv.cpp"
IME = ROOT + "ggml/src/ggml-cpu/spacemit/ime.cpp"

# ---------------------------------------------------------------- simd-gemm.h

SG_PAIRS = [
    # ukernel gains a leading dimension for A
    ("""template <int RM, bool CLEAR = false>
static inline void rvv_simd_gemm_ukernel(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, size_t vl)
{""",
     """template <int RM, bool CLEAR = false>
static inline void rvv_simd_gemm_ukernel(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A, int lda,
    const float * GGML_RESTRICT B,
    int K, int N, size_t vl)
{"""),

    ("""                              acc_0 = __riscv_vfmacc_vf_f32m4(acc_0, A[0 * K + kk], b_0, vl);
        if constexpr (RM > 1) acc_1 = __riscv_vfmacc_vf_f32m4(acc_1, A[1 * K + kk], b_0, vl);
        if constexpr (RM > 2) acc_2 = __riscv_vfmacc_vf_f32m4(acc_2, A[2 * K + kk], b_0, vl);
        if constexpr (RM > 3) acc_3 = __riscv_vfmacc_vf_f32m4(acc_3, A[3 * K + kk], b_0, vl);
        if constexpr (RM > 4) acc_4 = __riscv_vfmacc_vf_f32m4(acc_4, A[4 * K + kk], b_0, vl);
        if constexpr (RM > 5) acc_5 = __riscv_vfmacc_vf_f32m4(acc_5, A[5 * K + kk], b_0, vl);
        if constexpr (RM > 6) acc_6 = __riscv_vfmacc_vf_f32m4(acc_6, A[6 * K + kk], b_0, vl);""",
     """                              acc_0 = __riscv_vfmacc_vf_f32m4(acc_0, A[0 * lda + kk], b_0, vl);
        if constexpr (RM > 1) acc_1 = __riscv_vfmacc_vf_f32m4(acc_1, A[1 * lda + kk], b_0, vl);
        if constexpr (RM > 2) acc_2 = __riscv_vfmacc_vf_f32m4(acc_2, A[2 * lda + kk], b_0, vl);
        if constexpr (RM > 3) acc_3 = __riscv_vfmacc_vf_f32m4(acc_3, A[3 * lda + kk], b_0, vl);
        if constexpr (RM > 4) acc_4 = __riscv_vfmacc_vf_f32m4(acc_4, A[4 * lda + kk], b_0, vl);
        if constexpr (RM > 5) acc_5 = __riscv_vfmacc_vf_f32m4(acc_5, A[5 * lda + kk], b_0, vl);
        if constexpr (RM > 6) acc_6 = __riscv_vfmacc_vf_f32m4(acc_6, A[6 * lda + kk], b_0, vl);"""),

    ("""static inline void rvv_simd_gemm_dispatch_tail(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, int KN, int remaining_rows)""",
     """static inline void rvv_simd_gemm_dispatch_tail(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A, int lda,
    const float * GGML_RESTRICT B,
    int K, int N, int KN, int remaining_rows)"""),

    ("""                rvv_simd_gemm_ukernel<RM, CLEAR>(C + jj, A, B + jj, K, N, KN);
            }
            if (jj < N) {
                rvv_simd_gemm_ukernel<RM, CLEAR>(C + jj, A, B + jj, K, N, N - jj);
            }
        } else {
            rvv_simd_gemm_dispatch_tail<RM - 1, CLEAR>(C, A, B, K, N, KN, remaining_rows);""",
     """                rvv_simd_gemm_ukernel<RM, CLEAR>(C + jj, A, lda, B + jj, K, N, KN);
            }
            if (jj < N) {
                rvv_simd_gemm_ukernel<RM, CLEAR>(C + jj, A, lda, B + jj, K, N, N - jj);
            }
        } else {
            rvv_simd_gemm_dispatch_tail<RM - 1, CLEAR>(C, A, lda, B, K, N, KN, remaining_rows);"""),

    # impl gains lda
    ("""static void simd_gemm_impl(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    const int KN = (int)__riscv_vlenb();
    int64_t ii = 0;
    for (; ii + GEMM_RM <= M; ii += GEMM_RM) {
        int64_t jj = 0;
        for (; jj + KN <= N; jj += KN) {
            rvv_simd_gemm_ukernel<GEMM_RM, CLEAR>(C + jj, A, B + jj, K, N, KN);
        }
        if (jj < N) {
            rvv_simd_gemm_ukernel<GEMM_RM, CLEAR>(C + jj, A, B + jj, K, N, N - jj);
        }
        A += GEMM_RM * K;
        C += GEMM_RM * N;
    }

    int remaining_rows = M - ii;
    rvv_simd_gemm_dispatch_tail<GEMM_RM - 1, CLEAR>(C, A, B, K, N, KN, remaining_rows);
}""",
     """static void simd_gemm_impl(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A, int lda,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    const int KN = (int)__riscv_vlenb();
    int64_t ii = 0;
    for (; ii + GEMM_RM <= M; ii += GEMM_RM) {
        int64_t jj = 0;
        for (; jj + KN <= N; jj += KN) {
            rvv_simd_gemm_ukernel<GEMM_RM, CLEAR>(C + jj, A, lda, B + jj, K, N, KN);
        }
        if (jj < N) {
            rvv_simd_gemm_ukernel<GEMM_RM, CLEAR>(C + jj, A, lda, B + jj, K, N, N - jj);
        }
        A += GEMM_RM * lda;
        C += GEMM_RM * N;
    }

    int remaining_rows = M - ii;
    rvv_simd_gemm_dispatch_tail<GEMM_RM - 1, CLEAR>(C, A, lda, B, K, N, KN, remaining_rows);
}"""),

    ("""    simd_gemm_impl<false>(C, A, B, M, K, N);
}

// C[M x N] = A[M x K] * B[K x N], for a C whose previous contents do not matter.
static void simd_gemm_nc(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    simd_gemm_impl<true>(C, A, B, M, K, N);
}""",
     """    simd_gemm_impl<false>(C, A, K, B, M, K, N);
}

// C[M x N] = A[M x K] * B[K x N], for a C whose previous contents do not matter.
static void simd_gemm_nc(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    simd_gemm_impl<true>(C, A, K, B, M, K, N);
}

// C[M x N] += A[lda] * B[K x N], where A's rows are `lda` apart and only the first K
// entries of each row are read. Used by flash attention's PV multiply, whose operand
// sits inside a wider tile. The values read, and their order, are the same as a compact
// copy would give, so this is bit-identical to copying first and skipping the copy.
static void simd_gemm_lda(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A, int lda,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    simd_gemm_impl<false>(C, A, lda, B, M, K, N);
}"""),

    # scalar fallback: same treatment
    ("""static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    for (int64_t i = 0; i < M; i++) {
        for (int64_t j = 0; j < N; j++) {
            float sum = C[i * N + j];
            for (int64_t kk = 0; kk < K; kk++) {
                sum += A[i * K + kk] * B[kk * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}""",
     """static void simd_gemm_lda(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A, int lda,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    for (int64_t i = 0; i < M; i++) {
        for (int64_t j = 0; j < N; j++) {
            float sum = C[i * N + j];
            for (int64_t kk = 0; kk < K; kk++) {
                sum += A[i * lda + kk] * B[kk * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    simd_gemm_lda(C, A, K, B, M, K, N);
}"""),
]

# the scalar path also needs a simd_gemm_nc, which it does not currently declare
SG_SCALAR_NC = ("""static void simd_gemm_nc(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)""", None)


# --------------------------------------------------------------- fa_mask_tile

MASK_PAIRS = [
    ("""bool fa_mask_tile(const uint16_t * mask_row0, int64_t row_stride_bytes, int64_t col_offset,
                  int tile_rows, int kv_tile, int kv_tile_sz, float slope, float * dst);""",
     """bool fa_mask_tile(const uint16_t * mask_row0, int64_t row_stride_bytes, int64_t col_offset,
                  int tile_rows, int kv_tile, int kv_tile_sz, float slope, float * dst,
                  int dst_stride = -1);"""),

    ("""bool fa_mask_tile(const uint16_t * mask_row0, int64_t row_stride_bytes, int64_t col_offset,
                  int tile_rows, int kv_tile, int kv_tile_sz, float slope, float * dst) {
    const size_t          vmax = __riscv_vsetvlmax_e16m2();""",
     """bool fa_mask_tile(const uint16_t * mask_row0, int64_t row_stride_bytes, int64_t col_offset,
                  int tile_rows, int kv_tile, int kv_tile_sz, float slope, float * dst,
                  int dst_stride) {
    if (dst_stride < 0) {
        dst_stride = kv_tile_sz;
    }
    const size_t          vmax = __riscv_vsetvlmax_e16m2();"""),

    ("""        const _Float16 * src = (const _Float16 *) ((const char *) mask_row0 + tq * row_stride_bytes) + col_offset;
        float *          out = dst + tq * kv_tile_sz;""",
     """        const _Float16 * src = (const _Float16 *) ((const char *) mask_row0 + tq * row_stride_bytes) + col_offset;
        float *          out = dst + tq * dst_stride;"""),
]


# ------------------------------------------------------------------- ops.cpp

OPS_PAIRS = [
    # QK_COLS next to the tile constants
    ("""    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;
    static constexpr int KV_TILE_SZ = ggml_fa_tile_config::KV;""",
     """    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;
    static constexpr int KV_TILE_SZ = ggml_fa_tile_config::KV;
    // The QK GEMM runs on two KV tiles at once. See the note above the tile loop.
    static constexpr int QK_COLS    = 2 * KV_TILE_SZ;"""),

    # scratch layout note
    ("""        // Per-thread scratch layout:
        // Q_q:    Q_TILE_SZ * DK (converted Q tile — F32 for GEMM, KV type for scalar)
        // KQ:     Q_TILE_SZ * KV_TILE_SZ (attention scores in float)
        // mask:   Q_TILE_SZ * KV_TILE_SZ (mask in float)
        // VKQ32:  Q_TILE_SZ * DV (FP32 output accumulator)
        // V32:    KV_TILE_SZ * DV (F32 buffer for V tile)
        // K_f32:  KV_TILE_SZ * DK (F32 buffer for K tile — GEMM path)
        float * base  = (float *) params->wdata + ith*(Q_TILE_SZ*DK + 2*Q_TILE_SZ*KV_TILE_SZ + Q_TILE_SZ*DV + KV_TILE_SZ*DV + KV_TILE_SZ*DK + CACHE_LINE_SIZE_F32);""",
     """        // Per-thread scratch layout:
        // Q_q:    Q_TILE_SZ * DK (converted Q tile — F32 for GEMM, KV type for scalar)
        // KQ:     Q_TILE_SZ * QK_COLS (attention scores in float, two KV tiles)
        // mask:   Q_TILE_SZ * QK_COLS (mask in float, two KV tiles)
        // VKQ32:  Q_TILE_SZ * DV (FP32 output accumulator)
        // V32:    KV_TILE_SZ * DV (F32 buffer for one V tile)
        // K_f32:  DK * QK_COLS (F32 buffer for two K tiles — GEMM path)
        float * base  = (float *) params->wdata + ith*(Q_TILE_SZ*DK + 2*Q_TILE_SZ*QK_COLS + Q_TILE_SZ*DV + KV_TILE_SZ*DV + DK*QK_COLS + CACHE_LINE_SIZE_F32);"""),

    ("""        float * KQ     = (float *)((char *)base + Q_TILE_SZ * DK * sizeof(float));
        float * mask32 = KQ + Q_TILE_SZ * KV_TILE_SZ;
        float * VKQ32  = mask32 + Q_TILE_SZ * KV_TILE_SZ;""",
     """        float * KQ     = (float *)((char *)base + Q_TILE_SZ * DK * sizeof(float));
        float * mask32 = KQ + Q_TILE_SZ * QK_COLS;
        float * VKQ32  = mask32 + Q_TILE_SZ * QK_COLS;"""),

    ("""        memset(VKQ32, 0, Q_TILE_SZ * DV * sizeof(float));
        memset(mask32, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(float));""",
     """        memset(VKQ32, 0, Q_TILE_SZ * DV * sizeof(float));
        memset(mask32, 0, Q_TILE_SZ * QK_COLS * sizeof(float));"""),
]


def read(p):
    with open(p) as f:
        return f.read()


def write(p, s):
    with open(p, "w") as f:
        f.write(s)


def apply(pairs, path):
    s = read(path)
    for old, new in pairs:
        if s.count(old) != 1:
            raise SystemExit("%s: anchor count %d for %r"
                             % (path.split("/")[-1], s.count(old), old[:60]))
        s = s.replace(old, new, 1)
    write(path, s)


OPS_LOOP_START = "        memset(K_f32, 0, DK * KV_TILE_SZ * sizeof(float));\n"
OPS_LOOP_END = "            simd_gemm(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);\n        }\n"

OPS_LOOP = r'''        memset(V32,   0, KV_TILE_SZ * DV * sizeof(float));

        // Two KV tiles at a time for the QK GEMM.
        //
        // Inside the process __riscv_vlenb() reads 128, so an f32 m4 group is 128 lanes
        // wide, and one simd_gemm call costs the same whether it fills 32, 64 or 128 of
        // those lanes (measured: 0.98 / 1.01 / 1.05 ms for M=512 K=256 at N=32/64/128,
        // and 1.95 ms at N=256). QK's N is DK = 64, so half of every group was idle;
        // pairing two tiles makes N = 128 and halves the instruction count. PV's N is
        // DV = 256 and was already full width, which is why widening it showed nothing.
        //
        // Bit-exact: simd_gemm_nc overwrites C and a GEMM has no cross-lane operation,
        // so column j of the pair goes through the same sequence of vfmacc as column j
        // of a lone tile. The softmax still advances one 64-tile at a time in the same
        // order, so M, S and the expf(Mold - Mnew) rescale sequence are unchanged - that
        // sequence is exactly what the masked anchor detects when the tile height itself
        // moves (see FINDINGS_V47.md section 43.2).
        for (int64_t ic = 0; ic < nek1; ic += QK_COLS) {
            const int n_tiles = (nek1 - ic > KV_TILE_SZ) ? 2 : 1;

            // Mask both halves before the GEMM, so a fully masked pair still costs only
            // the scan. A half that is masked out is skipped before it touches VKQ32.
            bool pair_skip[2] = { false, false };
            if (mask) {
                const char * mrow0 = (const char *) mask->data + iq1*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3];
                for (int t2 = 0; t2 < n_tiles; t2++) {
                    const int64_t ict     = ic + t2 * KV_TILE_SZ;
                    const int     kv_tile = (int) std::min((int64_t) KV_TILE_SZ, nek1 - ict);
                    float *       mhalf   = mask32 + t2 * KV_TILE_SZ;

                    bool can_skip = true;
#if defined(GGML_USE_CPU_RISCV64_SPACEMIT) && defined(__riscv_v_intrinsic)
                    can_skip = spacemit_kernels::rvv::fa_mask_tile(
                            (const uint16_t *) mrow0, (int64_t) mask->nb[1], ict,
                            tile_rows, kv_tile, KV_TILE_SZ, slope, mhalf, QK_COLS);
#else
                    for (int tq = 0; tq < tile_rows; tq++) {
                        const ggml_fp16_t * mp_row = (const ggml_fp16_t *)(mrow0 + tq*mask->nb[1]);
                        for (int tk = 0; tk < kv_tile; tk++) {
                            mhalf[tq * QK_COLS + tk] = slope * GGML_CPU_FP16_TO_FP32(mp_row[ict + tk]);
                            if (mhalf[tq * QK_COLS + tk] != -INFINITY) {
                                can_skip = false;
                            }
                        }
                        for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                            mhalf[tq * QK_COLS + tk] = -INFINITY;
                        }
                    }
#endif
                    pair_skip[t2] = can_skip;
                }

                if (pair_skip[0] && pair_skip[1]) {
                    continue;
                }
            }

            // Pack K for both halves transposed: K_f32[dk * QK_COLS + col]. Zero-pad the
            // tail of the last tile so the GEMM always works on QK_COLS columns.
            memset(K_f32, 0, DK * QK_COLS * sizeof(float));
            for (int t2 = 0; t2 < n_tiles; t2++) {
                const int64_t ict     = ic + t2 * KV_TILE_SZ;
                const int     kv_tile = (int) std::min((int64_t) KV_TILE_SZ, nek1 - ict);
                float *       khalf   = K_f32 + t2 * KV_TILE_SZ;
#if defined(GGML_USE_CPU_RISCV64_SPACEMIT) && defined(__riscv_v_intrinsic)
                if (kv_type == GGML_TYPE_F16) {
                    spacemit_kernels::rvv::fa_k_pack_transposed(
                            (const uint16_t *) ((const char *) k->data + ict*nbk1 + ik2*nbk2 + ik3*nbk3),
                            (int64_t) nbk1, kv_tile, DK, QK_COLS, khalf);
                } else
#endif
                for (int tk = 0; tk < kv_tile; tk++) {
                    const char * k_data = (const char *)k->data + (ict + tk)*nbk1 + ik2*nbk2 + ik3*nbk3;
                    if (kv_type == GGML_TYPE_F16) {
                        const ggml_fp16_t * k_f16 = (const ggml_fp16_t *)k_data;
                        for (int64_t dk = 0; dk < DK; dk++) {
                            khalf[dk * QK_COLS + tk] = GGML_CPU_FP16_TO_FP32(k_f16[dk]);
                        }
                    } else {
                        const float * k_f32_src = (const float *)k_data;
                        for (int64_t dk = 0; dk < DK; dk++) {
                            khalf[dk * QK_COLS + tk] = k_f32_src[dk];
                        }
                    }
                }
            }
            // No clear: simd_gemm_nc seeds its accumulators at zero, which is the
            // same bits as loading a zeroed tile. See FA_DROP_KQ_CLEAR.
            simd_gemm_nc(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, QK_COLS);
            ggml_vec_scale_f32(Q_TILE_SZ * QK_COLS, KQ, scale);

            // Set padded KQ entries to -inf so softmax gives them zero weight
            for (int t2 = 0; t2 < n_tiles; t2++) {
                const int64_t ict     = ic + t2 * KV_TILE_SZ;
                const int     kv_tile = (int) std::min((int64_t) KV_TILE_SZ, nek1 - ict);
                if (kv_tile < KV_TILE_SZ) {
                    float * khalf = KQ + t2 * KV_TILE_SZ;
                    for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                        for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                            khalf[tq * QK_COLS + tk] = -INFINITY;
                        }
                    }
                }
            }

            if (logit_softcap != 0.0f) {
                ggml_vec_tanh_f32(Q_TILE_SZ * QK_COLS, KQ, KQ);
                ggml_vec_scale_f32(Q_TILE_SZ * QK_COLS, KQ, logit_softcap);
            }

            if (mask) {
                ggml_vec_add_f32(tile_rows * QK_COLS, KQ, KQ, mask32);
            }

            for (int t2 = 0; t2 < n_tiles; t2++) {
                if (pair_skip[t2]) {
                    continue;
                }

                const int64_t ict     = ic + t2 * KV_TILE_SZ;
                const int     kv_tile = (int) std::min((int64_t) KV_TILE_SZ, nek1 - ict);
                float *       KQt     = KQ + t2 * KV_TILE_SZ;

                bool skip[Q_TILE_SZ] = {};

                for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                    float * kq_row = KQt + tq * QK_COLS;

                    float tile_max;
                    ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);

                    if (tile_max == -INFINITY) {
                        skip[tq] = true;
                        continue;
                    }

                    const float Mold = M[tq];
                    const float Mnew = fmaxf(Mold, tile_max);

                    if (Mnew > Mold) {
                        const float ms = expf(Mold - Mnew);
                        ggml_vec_scale_f32(DV, VKQ32 + tq * DV, ms);
                        S[tq] *= ms;
                    }
                    M[tq] = Mnew;


                    S[tq] += ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew);
                }

                // V accumulation: VKQ32 += softmax(KQ) * V
                // Pack V tile to contiguous F32, zero-padded
                for (int tk = 0; tk < kv_tile; tk++) {
                    const char * v_data = (const char *)v->data + (ict + tk)*nbv1 + iv2*nbv2 + iv3*nbv3;
                    if (kv_type == GGML_TYPE_F16) {
#if defined(GGML_USE_CPU_RISCV64_SPACEMIT) && defined(__riscv_v_intrinsic)
                        spacemit_kernels::rvv::fa_f16_to_f32_row((const uint16_t *) v_data, DV, V32 + tk * DV);
#else
                        ggml_fp16_to_fp32_row((const ggml_fp16_t *)v_data, V32 + tk * DV, DV);
#endif
                    } else {
                        memcpy(V32 + tk * DV, v_data, DV * sizeof(float));
                    }
                }
                for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                    if (skip[tq]) {
                        memset(KQt + tq * QK_COLS, 0, KV_TILE_SZ * sizeof(float));
                    }
                }
                // KQt rows are QK_COLS apart and only the first KV_TILE_SZ are live, so
                // this needs the strided form. Not merged across the pair: the rescale of
                // VKQ32 above sits between the two tiles' contributions.
                simd_gemm_lda(VKQ32, KQt, QK_COLS, V32, Q_TILE_SZ, KV_TILE_SZ, DV);
            }
        }
'''


def main():
    if "--revert" in sys.argv:
        for path in (OPS, SG, SSM, IME):
            bak = "/tmp/fa_qk_pair_" + path.split("/")[-1]
            write(path, read(bak))
        print("restored")
        return 0

    for path in (OPS, SG, SSM, IME):
        write("/tmp/fa_qk_pair_" + path.split("/")[-1], read(path))

    apply(SG_PAIRS, SG)
    apply(MASK_PAIRS[:1], OPS)          # declaration
    apply(MASK_PAIRS[1:], SSM)          # definition
    apply(OPS_PAIRS, OPS)

    # The tile loop itself: replace the whole region between two unique anchors.
    s = read(OPS)
    i = s.index(OPS_LOOP_START)
    j = s.index(OPS_LOOP_END) + len(OPS_LOOP_END)
    if s.count(OPS_LOOP_START) != 1 or s.count(OPS_LOOP_END) != 1:
        raise SystemExit("tile loop anchors are not unique")
    s = s[:i] + OPS_LOOP + s[j:]
    write(OPS, s)

    # Scratch size: ime.cpp sizes the per-thread prefill buffer.
    s = read(IME)
    old = """                    size_t prefill = sizeof(float) *
                                     (GGML_FA_TILE_Q * DK + 2 * GGML_FA_TILE_Q * GGML_FA_TILE_KV + GGML_FA_TILE_Q * DV +
                                      GGML_FA_TILE_KV * DV + GGML_FA_TILE_KV * DK) *
                                     n_tasks;"""
    new = """                    // KQ and mask now hold two KV tiles each, and K_f32 follows.
                    size_t prefill = sizeof(float) *
                                     (GGML_FA_TILE_Q * DK + 4 * GGML_FA_TILE_Q * GGML_FA_TILE_KV +
                                      GGML_FA_TILE_Q * DV + GGML_FA_TILE_KV * DV + 2 * GGML_FA_TILE_KV * DK) *
                                     n_tasks;"""
    if s.count(old) != 1:
        raise SystemExit("ime.cpp scratch anchor count %d" % s.count(old))
    write(IME, s.replace(old, new, 1))

    print("QK pairing applied")
    return 0


sys.exit(main())
