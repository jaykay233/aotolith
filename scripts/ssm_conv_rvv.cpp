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
// See FINDINGS_V47.md section 13.2.

#include <cstddef>
#include <cstdint>

#if !defined(__riscv_v_intrinsic)
#    error "ssm_conv_rvv.cpp needs the riscv vector intrinsics"
#endif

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
