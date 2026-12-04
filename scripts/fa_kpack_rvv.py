#!/usr/bin/env python3
"""Vectorised K-tile transpose for tiled flash attention.

`ops.cpp`'s tiled attention packs the K tile into `K_f32[dk * KV_TILE_SZ + tk]`
with a scalar double loop:

    for (int tk = 0; tk < kv_tile; tk++) {
        const ggml_fp16_t * k_f16 = ...;
        for (int64_t dk = 0; dk < DK; dk++) {
            K_f32[dk * KV_TILE_SZ + tk] = GGML_CPU_FP16_TO_FP32(k_f16[dk]);
        }
    }

That is `DK * kv_tile` = 16 384 scalar conversions and stores per tile, each store
landing 256 B away from the previous one. Doubling this block (`GGML_FA_KPACK_X2`)
cost 27.3 s of the 77.7 s op, which makes it the largest single component of
attention - the same strided-gather shape that §30.6 fixed in `SSM_CONV` for 3.2x.

This replaces it with the blocked form used there. A 32-wide block of `dk` is
gathered from every token into an L1-resident scratch (contiguous loads and
contiguous stores), then scattered out by `dk` with a strided *load* from L1 and a
contiguous store to `K_f32`. Both passes are vectorised and the scratch is 8 KB.

The values written are identical - f16 widened to f32, same element, same address -
so this is bit-exact and the three output hashes are unchanged.

Usage: fa_kpack_rvv.py [--revert]
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"
KER = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ssm_conv_rvv.cpp"

DECL_OLD = """void fa_f16_to_f32_row(const uint16_t * src, int64_t n, float * dst);
}
#endif"""

DECL_NEW = """void fa_f16_to_f32_row(const uint16_t * src, int64_t n, float * dst);
// Blocked transpose of one K tile into K_f32[dk * kv_tile_sz + tk]; bit-identical
// to the scalar loop it replaces. See fa_kpack_rvv.py.
void fa_k_pack_transposed(const uint16_t * k_row0, int64_t row_stride_bytes,
                          int kv_tile, int64_t dk_total, int kv_tile_sz, float * dst);
}
#endif"""

CALL_OLD = """            for (int tk = 0; tk < kv_tile; tk++) {
                const char * k_data = (const char *)k->data + (ic + tk)*nbk1 + ik2*nbk2 + ik3*nbk3;
                if (kv_type == GGML_TYPE_F16) {
                    const ggml_fp16_t * k_f16 = (const ggml_fp16_t *)k_data;
                    for (int64_t dk = 0; dk < DK; dk++) {
                        K_f32[dk * KV_TILE_SZ + tk] = GGML_CPU_FP16_TO_FP32(k_f16[dk]);
                    }
                } else {
                    const float * k_f32_src = (const float *)k_data;
                    for (int64_t dk = 0; dk < DK; dk++) {
                        K_f32[dk * KV_TILE_SZ + tk] = k_f32_src[dk];
                    }
                }
            }"""

CALL_NEW = """#if defined(GGML_USE_CPU_RISCV64_SPACEMIT) && defined(__riscv_v_intrinsic)
            if (kv_type == GGML_TYPE_F16) {
                spacemit_kernels::rvv::fa_k_pack_transposed(
                        (const uint16_t *) ((const char *)k->data + ic*nbk1 + ik2*nbk2 + ik3*nbk3),
                        (int64_t) nbk1, kv_tile, DK, KV_TILE_SZ, K_f32);
            } else
#endif
            for (int tk = 0; tk < kv_tile; tk++) {
                const char * k_data = (const char *)k->data + (ic + tk)*nbk1 + ik2*nbk2 + ik3*nbk3;
                if (kv_type == GGML_TYPE_F16) {
                    const ggml_fp16_t * k_f16 = (const ggml_fp16_t *)k_data;
                    for (int64_t dk = 0; dk < DK; dk++) {
                        K_f32[dk * KV_TILE_SZ + tk] = GGML_CPU_FP16_TO_FP32(k_f16[dk]);
                    }
                } else {
                    const float * k_f32_src = (const float *)k_data;
                    for (int64_t dk = 0; dk < DK; dk++) {
                        K_f32[dk * KV_TILE_SZ + tk] = k_f32_src[dk];
                    }
                }
            }"""

KER_ANCHOR = """// Widen one row of F16 to F32."""

KER_CODE = """// Blocked transpose of one K tile: K_f32[dk][tk] from K's natural [tk][dk].
//
// The scalar form does dk_total * kv_tile individual f16 loads, each widened and
// stored 256 B apart, which measured 27.3 s of a 77.7 s attention op. Here a
// BLK_D-wide slice of dk for every token is gathered into an L1 scratch with
// contiguous loads and stores, then written out per dk with a strided load from
// the scratch and a contiguous store. Same values, same addresses, so bit-exact.
void fa_k_pack_transposed(const uint16_t * k_row0, int64_t row_stride_bytes,
                          int kv_tile, int64_t dk_total, int kv_tile_sz, float * dst) {
    constexpr int BLK_D = 32;
    float scratch[64 * BLK_D];  // kv_tile <= kv_tile_sz <= 64, enforced by the caller

    GGML_ASSERT(kv_tile <= 64 && kv_tile_sz >= kv_tile);

    for (int64_t dk0 = 0; dk0 < dk_total; dk0 += BLK_D) {
        const int nd = (int) (dk_total - dk0 < BLK_D ? dk_total - dk0 : BLK_D);

        // Gather: nd contiguous f16 per token, widened into scratch[tk * BLK_D].
        for (int tk = 0; tk < kv_tile; ++tk) {
            const _Float16 * src = (const _Float16 *) ((const char *) k_row0 + (int64_t) tk * row_stride_bytes) + dk0;
            float *          out = scratch + (size_t) tk * BLK_D;
            int              p   = 0;
            while (p < nd) {
                const size_t       vl = __riscv_vsetvl_e16m1((size_t) (nd - p));
                const vfloat16m1_t h  = __riscv_vle16_v_f16m1(src + p, vl);
                __riscv_vse32_v_f32m2(out + p, __riscv_vfwcvt_f_f_v_f32m2(h, vl), vl);
                p += (int) vl;
            }
        }

        // Scatter: one dk at a time, tk elements with stride BLK_D, stored contiguous.
        for (int dk = 0; dk < nd; ++dk) {
            float * out = dst + (size_t) (dk0 + dk) * kv_tile_sz;
            int     p   = 0;
            while (p < kv_tile) {
                const size_t       vl = __riscv_vsetvl_e32m4((size_t) (kv_tile - p));
                const vfloat32m4_t v  = __riscv_vlse32_v_f32m4(scratch + (size_t) p * BLK_D + dk,
                                                               (ptrdiff_t) BLK_D * (ptrdiff_t) sizeof(float), vl);
                __riscv_vse32_v_f32m4(out + p, v, vl);
                p += (int) vl;
            }
        }
    }
}

"""

EDITS_OPS = [(DECL_OLD, DECL_NEW), (CALL_OLD, CALL_NEW)]
EDITS_KER = [(KER_ANCHOR, KER_CODE + KER_ANCHOR)]


def main():
    ops = open(OPS).read()
    ker = open(KER).read()
    revert = "--revert" in sys.argv

    if revert:
        for new, old in EDITS_OPS:
            if new not in ops:
                print("ops: missing anchor\n%s" % new[:70])
                return 1
            ops = ops.replace(new, old, 1)
        for new, old in EDITS_KER:
            if new not in ker:
                print("ker: missing anchor")
                return 1
            ker = ker.replace(new, old, 1)
        open(OPS, "w").write(ops)
        open(KER, "w").write(ker)
        print("kpack rvv reverted")
        return 0

    if "fa_k_pack_transposed" in ops:
        print("already applied")
        return 0

    for old, new in EDITS_OPS:
        if ops.count(old) != 1:
            print("ops: anchor count %d for\n%s" % (ops.count(old), old[:70]))
            return 1
        ops = ops.replace(old, new, 1)
    for old, new in EDITS_KER:
        if ker.count(old) != 1:
            print("ker: anchor count %d" % ker.count(old))
            return 1
        ker = ker.replace(old, new, 1)

    open(OPS, "w").write(ops)
    open(KER, "w").write(ker)
    print("kpack rvv applied")
    return 0


sys.exit(main())
