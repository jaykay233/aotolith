// Cross-row vectorised SSM convolution for d_conv == 4.
//
// x[i] = ((s[i*ncs+0]*c[i*4+0] + s[i*ncs+1]*c[i*4+1])
//                       + s[i*ncs+2]*c[i*4+2]) + s[i*ncs+3]*c[i*4+3]
//
// The generic loop in ops.cpp is vectorised across the four taps and reduces
// with vfredosum: one serial four-deep chain per row, 1024 rows per thread.
// That chain is the 500 us. This kernel vectorises across rows instead, so each
// lane accumulates its own row's taps in tap order and the reduction disappears.
//
// Bit-exactness against the generic path comes from two things:
//   - lane-parallel accumulation preserves tap order per row,
//   - this file is compiled with -ffp-contract=off (see ggml-cpu/CMakeLists.txt),
//     which keeps every product a separate rounded multiply and every add a
//     separate rounded add. Intrinsics alone do not guarantee that: gcc will
//     fuse vfadd(vmul) into vfmacc when contraction is allowed.
//
// s is strided: row i starts at s + i*ncs, where ncs = d_conv - 1 + n_t. For
// prefill n_t is the ubatch, so the row stride is tens of KB and each gather
// pulls one element per cache line. That traffic is unchanged from the generic
// loop; what changes is that the loads no longer sit behind a reduction.
//
// Two attempts to trade that gather for contiguous loads were both slower and
// are recorded in FINDINGS_V47.md section 20: visiting rows outer makes the
// strided write the new problem, because the op transposes (src0 is token-major,
// dst is row-major), and no ordering removes both strided sides.
//
// This file also carries `ggml_vec_mad_f16_rvv`, the widening f32 vector form of
// ggml_vec_mad_f16 that flash attention calls once per key. It sits here for the
// same reason as above: -ffp-contract=off is what makes mul-then-add reproduce
// the scalar tail of ggml_vec_mad_f16 bit for bit.

#include <cstddef>
#include <cstdint>

#if !defined(__riscv_v_intrinsic)
#    error "ssm_conv_rvv.cpp needs the riscv vector intrinsics"
#endif

#include "ggml-impl.h"

#include <riscv_vector.h>

namespace spacemit_kernels::rvv {

void ssm_conv_nc4(const float * s, const float * c, float * x, int64_t ir, int64_t ncs) {
    const ptrdiff_t stride_s = (ptrdiff_t) ncs * (ptrdiff_t) sizeof(float); // d_conv - 1 + n_t
    const ptrdiff_t stride_c = (ptrdiff_t) 4 * (ptrdiff_t) sizeof(float);   // d_conv

    int64_t i = 0;
    while (i < ir) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t) (ir - i));
        const float * sp = s + (size_t) i * (size_t) ncs;
        const float * cp = c + (size_t) i * 4;

        const vfloat32m1_t p0 = __riscv_vfmul_vv_f32m1(
                __riscv_vlse32_v_f32m1(sp + 0, stride_s, vl),
                __riscv_vlse32_v_f32m1(cp + 0, stride_c, vl), vl);
        const vfloat32m1_t p1 = __riscv_vfmul_vv_f32m1(
                __riscv_vlse32_v_f32m1(sp + 1, stride_s, vl),
                __riscv_vlse32_v_f32m1(cp + 1, stride_c, vl), vl);
        const vfloat32m1_t p2 = __riscv_vfmul_vv_f32m1(
                __riscv_vlse32_v_f32m1(sp + 2, stride_s, vl),
                __riscv_vlse32_v_f32m1(cp + 2, stride_c, vl), vl);
        const vfloat32m1_t p3 = __riscv_vfmul_vv_f32m1(
                __riscv_vlse32_v_f32m1(sp + 3, stride_s, vl),
                __riscv_vlse32_v_f32m1(cp + 3, stride_c, vl), vl);

        vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(p0, p1, vl);
        sum = __riscv_vfadd_vv_f32m1(sum, p2, vl);
        sum = __riscv_vfadd_vv_f32m1(sum, p3, vl);

        __riscv_vse32_v_f32m1(x + i, sum, vl);
        i += (int64_t) vl;
    }
}

} // namespace spacemit_kernels::rvv

// z[i] = x[i] * y[i]. One multiply per element and nothing else, so every
// vector form is bit-identical to the scalar loop by construction: no
// contraction, no reassociation, no reduction.
//
// The scalar loop in vec.h has no SIMD branch at all, and the gated delta net
// calls it once per state row per token to apply exp(g) to the transposed
// state: S_v rows of S_v elements, 40 layers, every token. At 4k that is 1.3
// billion scalar multiplies.
//
// z and x alias in the gated delta net's call (the row is scaled in place), so
// the parameters carry no restrict: loads happen before the store either way.
extern "C" void ggml_vec_mul_f32_rvv(const int n, float * z, const float * x, const float * y) {
    int i = 0;
    while (i < n) {
        const size_t vl = __riscv_vsetvl_e32m8((size_t) (n - i));
        const vfloat32m8_t vx = __riscv_vle32_v_f32m8(x + i, vl);
        const vfloat32m8_t vy = __riscv_vle32_v_f32m8(y + i, vl);
        __riscv_vse32_v_f32m8(z + i, __riscv_vfmul_vv_f32m8(vx, vy, vl), vl);
        i += (int) vl;
    }
}

// Widening f32 vector form of ggml_vec_mad_f16:
//   y[i] = fp16(f32(y[i]) + f32(x[i]) * v)
// which is what the scalar tail of ggml_vec_mad_f16 computes. Flash attention
// calls it once per key to accumulate VKQ += v * exp(s - M), so this loop is
// half of the attention block at long context.
extern "C" void ggml_vec_mad_f16_rvv(const int n, ggml_fp16_t * GGML_RESTRICT y, const ggml_fp16_t * GGML_RESTRICT x, const float v) {
    int i = 0;
    while (i < n) {
        const size_t vl = __riscv_vsetvl_e32m4((size_t) (n - i));

        const vfloat16m2_t yh = __riscv_vle16_v_f16m2((const _Float16 *) (y + i), vl);
        const vfloat16m2_t xh = __riscv_vle16_v_f16m2((const _Float16 *) (x + i), vl);

        const vfloat32m4_t yf = __riscv_vfwcvt_f_f_v_f32m4(yh, vl);
        const vfloat32m4_t xf = __riscv_vfwcvt_f_f_v_f32m4(xh, vl);

        // Separate multiply and add, matching the scalar tail under
        // -ffp-contract=off.
        const vfloat32m4_t p = __riscv_vfmul_vf_f32m4(xf, v, vl);
        const vfloat32m4_t s = __riscv_vfadd_vv_f32m4(yf, p, vl);

        const vfloat16m2_t r = __riscv_vfncvt_f_f_w_f16m2(s, vl);

        __riscv_vse16_v_f16m2((_Float16 *) (y + i), r, vl);

        i += (int) vl;
    }
}

namespace spacemit_kernels::rvv {

// Convert one mask tile from F16 to the scaled F32 form the tiled attention
// kernel adds to KQ, and report whether the whole tile is masked out.
//
// Returns true when every entry is -inf, i.e. when the caller can skip the tile.
// The scan happens on the F16 data with a vector compare, so a skipped tile
// costs one pass of compares instead of a full convert-and-store. The scalar
// loop this replaces converted and stored every tile before discovering that
// half of them were unused, which is why this section measured 26.9% of tiled
// attention.
//
// Only conversion and a single rounded multiply, so the bytes are identical to
// `slope * fp16_to_fp32(mp_row[ic + tk])`.
bool fa_mask_tile(const uint16_t * mask_row0, int64_t row_stride_bytes, int64_t col_offset,
                  int tile_rows, int kv_tile, int kv_tile_sz, float slope, float * dst) {
    const size_t          vmax = __riscv_vsetvlmax_e16m2();
    const vfloat16m2_t vneg_inf = __riscv_vfmv_v_f_f16m2((_Float16) -__builtin_inff(), vmax);

    // Pass 1: does any entry of the tile survive the mask? Stop at the first one.
    bool any_valid = false;
    for (int tq = 0; tq < tile_rows && !any_valid; ++tq) {
        const _Float16 * src = (const _Float16 *) ((const char *) mask_row0 + tq * row_stride_bytes) + col_offset;
        for (int tk = 0; tk < kv_tile; ) {
            const size_t vl = __riscv_vsetvl_e16m2((size_t) (kv_tile - tk));
            const vfloat16m2_t v = __riscv_vle16_v_f16m2(src + tk, vl);
            const vbool8_t     m = __riscv_vmfne_vv_f16m2_b8(v, vneg_inf, vl);
            if (__riscv_vfirst_m_b8(m, vl) >= 0) {
                any_valid = true;
                break;
            }
            tk += (int) vl;
        }
    }

    if (!any_valid) {
        return true; // every entry is -inf, the caller skips the tile
    }

    // Pass 2: widen, scale, store, and pad the tail with -inf.
    for (int tq = 0; tq < tile_rows; ++tq) {
        const _Float16 * src = (const _Float16 *) ((const char *) mask_row0 + tq * row_stride_bytes) + col_offset;
        float *          out = dst + tq * kv_tile_sz;

        for (int tk = 0; tk < kv_tile; ) {
            const size_t vl = __riscv_vsetvl_e16m2((size_t) (kv_tile - tk));
            const vfloat16m2_t v = __riscv_vle16_v_f16m2(src + tk, vl);
            const vfloat32m4_t f = __riscv_vfwcvt_f_f_v_f32m4(v, vl);
            const vfloat32m4_t s = __riscv_vfmul_vf_f32m4(f, slope, vl);
            __riscv_vse32_v_f32m4(out + tk, s, vl);
            tk += (int) vl;
        }
        for (int t2 = kv_tile; t2 < kv_tile_sz; ++t2) {
            out[t2] = -__builtin_inff();
        }
    }

    return false;
}

// Widen one row of F16 to F32. This is the shape of the V tile pack and of
// every other row conversion flash attention does; pure conversion, so the
// bytes are identical.
void fa_f16_to_f32_row(const uint16_t * src, int64_t n, float * dst) {
    int64_t i = 0;
    while (i < n) {
        const size_t vl = __riscv_vsetvl_e32m4((size_t) (n - i));
        const vfloat16m2_t h = __riscv_vle16_v_f16m2((const _Float16 *) (src + i), vl);
        __riscv_vse32_v_f32m4(dst + i, __riscv_vfwcvt_f_f_v_f32m4(h, vl), vl);
        i += (int64_t) vl;
    }
}

} // namespace spacemit_kernels::rvv
