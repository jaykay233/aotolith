#!/usr/bin/env python3
"""Blocked-transpose SSM_CONV: make both the read and the write contiguous.

The op is a transposed convolution across a sliding window:

    src0  [d_conv]      [d_inner]      channel-major, taps contiguous
    src1  [d_conv]      [d_inner]      the convolution weights
    dst   [d_inner]     [d_conv-1+n_t] channel-major, tokens contiguous

`ggml_compute_forward_ssm_conv_f32` walks tokens outermost. For one token it
needs `s[i1*ncs + tap]` across all channels, i.e. a stride of `ncs` floats -
16.4 KB at prefill - per channel. The RVV kernel vectorises across channels to
match, so every vector load is `vlse32` with a 16 KB stride: 128 lanes addressing
a 2 MB span to use 16 useful bytes of each line. Section 29.2 measured
`w=4099x8192` at 430 ms for 134 MB in and 134 MB out, i.e. 313 MB/s against a
4.4 GB/s board.

Section 20 tried visiting channels outer instead and found the write becomes the
problem: `dst[c][t]` has token stride `nr*4` = 32 KB, so 32 tokens of one channel
are 32 separate scalar stores. That conclusion is correct and is why this is a
blocked transpose rather than a loop reorder.

Blocking fixes both sides at once. Read `n_c` channels x `BT` tokens: for each
channel, `s[i1*ncs + t0 .. t0+BT+2]` is `BT+3` contiguous floats, one and a bit
cache lines. Write one token row at a time: `x[it*nr + ir0 .. +n_c]` is `n_c`
contiguous floats. The transpose between those two orientations happens in a
per-thread L1 scratch buffer of `BT * n_c` floats, which at 32 x 32 is 4 KB.

Arithmetic is untouched. The generic expression is

    x[i] = ((s[0]*c[0] + s[1]*c[1]) + s[2]*c[2]) + s[3]*c[3]

with separate rounded multiply and add at each step (this file is compiled with
-ffp-contract=off, see ggml-cpu/CMakeLists.txt), and the blocked kernel evaluates
exactly that, per token, in the same order. Only which loop index is innermost
changes, and no index appears twice in the expression, so the result is
bit-identical by construction.

Usage: ssm_conv_blocked.py [--revert]
"""
import sys

RVVC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ssm_conv_rvv.cpp"
OPS  = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

KERNEL_ANCHOR = """} // namespace spacemit_kernels::rvv
"""

KERNEL_NEW = """// Blocked-transpose form of ssm_conv_nc4, see ssm_conv_blocked.py.
//
// Reads BT+3 contiguous floats per channel and writes n_c contiguous floats per
// token, transposing through `scratch` (n_t * n_c floats, L1-resident).
//
//   s   channel i1's taps for tokens t0.. start at s + i1*ncs
//   c   channel i1's 4 weights at c + i1*4
//   x   dst for channel i1, token it is at x + it*row_stride + i1
void ssm_conv_nc4_blk(const float * s, const float * c, float * x,
                      int64_t n_c, int64_t n_t, int64_t ncs,
                      int64_t row_stride, float * scratch) {
    // Gather: one channel at a time, n_t tokens at once. The loads are
    // contiguous; the stores go to scratch with stride n_c, which is 128 B at
    // n_c = 32 and stays in L1 for the whole block.
    for (int64_t i1 = 0; i1 < n_c; ++i1) {
        const float * sp = s + i1 * ncs;
        const float * cp = c + i1 * 4;
        const float w0 = cp[0];
        const float w1 = cp[1];
        const float w2 = cp[2];
        const float w3 = cp[3];

        int64_t it = 0;
        while (it < n_t) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t) (n_t - it));
            const float * p = sp + it;
            // separate multiply then add at every step, matching the generic
            // expression under -ffp-contract=off
            vfloat32m1_t a = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(p + 0, vl), w0, vl);
            const vfloat32m1_t b = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(p + 1, vl), w1, vl);
            a = __riscv_vfadd_vv_f32m1(a, b, vl);
            const vfloat32m1_t d = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(p + 2, vl), w2, vl);
            a = __riscv_vfadd_vv_f32m1(a, d, vl);
            const vfloat32m1_t e = __riscv_vfmul_vf_f32m1(__riscv_vle32_v_f32m1(p + 3, vl), w3, vl);
            a = __riscv_vfadd_vv_f32m1(a, e, vl);

            __riscv_vsse32_v_f32m1(scratch + it * n_c + i1, (ptrdiff_t) n_c * (ptrdiff_t) sizeof(float), a, vl);
            it += (int64_t) vl;
        }
    }

    // Scatter: one token row at a time, now contiguous on both ends.
    for (int64_t it = 0; it < n_t; ++it) {
        const float * src = scratch + it * n_c;
        float * dstp = x + it * row_stride;
        int64_t i1 = 0;
        while (i1 < n_c) {
            const size_t vl = __riscv_vsetvl_e32m4((size_t) (n_c - i1));
            __riscv_vse32_v_f32m4(dstp + i1, __riscv_vle32_v_f32m4(src + i1, vl), vl);
            i1 += (int64_t) vl;
        }
    }
}

} // namespace spacemit_kernels::rvv
"""

DECL_ANCHOR = """namespace spacemit_kernels::rvv {
void ssm_conv_nc4(const float * s, const float * c, float * x, int64_t ir, int64_t ncs);
}
#define GGML_SSM_CONV_NC4_RVV 1"""

DECL_NEW = """namespace spacemit_kernels::rvv {
void ssm_conv_nc4(const float * s, const float * c, float * x, int64_t ir, int64_t ncs);
void ssm_conv_nc4_blk(const float * s, const float * c, float * x,
                      int64_t n_c, int64_t n_t, int64_t ncs,
                      int64_t row_stride, float * scratch);
}
#define GGML_SSM_CONV_NC4_RVV 1"""

LOOP_ANCHOR = """    for (int i3 = 0; i3 < n_s; ++i3) {
        for (int i2 = 0; i2 < n_t; ++i2) {"""

LOOP_NEW = """#if defined(GGML_SSM_CONV_NC4_RVV)
    if (nc == 4 && ir > 0) {
        // Blocked transpose, see ssm_conv_blocked.py. A 32-token block covers
        // one and a bit cache lines per channel on the read side, and 32
        // channels is one full line per token on the write side.
        constexpr int64_t BLK_T = 32;
        constexpr int64_t BLK_C = 32;
        const int64_t row_stride = (int64_t) dst->nb[1] / (int64_t) sizeof(float);

        static thread_local std::vector<float> ssm_scratch;
        const size_t need = (size_t) (BLK_T * BLK_C);
        if (ssm_scratch.size() < need) {
            ssm_scratch.resize(need);
        }

        for (int i3 = 0; i3 < n_s; ++i3) {
            for (int64_t t0 = 0; t0 < n_t; t0 += BLK_T) {
                const int64_t nt = MIN(BLK_T, (int64_t) n_t - t0);
                for (int64_t c0 = 0; c0 < ir; c0 += BLK_C) {
                    const int64_t ncc = MIN(BLK_C, (int64_t) ir - c0);
                    const float * sb = (const float *) ((const char *) src0->data +
                            (ir0 + c0)*(src0->nb[1]) + t0*(src0->nb[0]) + i3*(src0->nb[2]));
                    const float * cb = (const float *) ((const char *) src1->data +
                            (ir0 + c0)*(src1->nb[1]));
                    float * xb = (float *) ((char *) dst->data +
                            (ir0 + c0)*(dst->nb[0]) + t0*(dst->nb[1]) + i3*(dst->nb[2]));

                    spacemit_kernels::rvv::ssm_conv_nc4_blk(sb, cb, xb, ncc, nt, ncs, row_stride,
                                                           ssm_scratch.data());
                }
            }
        }
        return;
    }
#endif

    for (int i3 = 0; i3 < n_s; ++i3) {
        for (int i2 = 0; i2 < n_t; ++i2) {"""


def main():
    rvvc = open(RVVC).read()
    ops = open(OPS).read()

    if "--revert" in sys.argv:
        rvvc = rvvc.replace(KERNEL_NEW, KERNEL_ANCHOR, 1)
        ops = ops.replace(LOOP_NEW, LOOP_ANCHOR, 1)
        ops = ops.replace(DECL_NEW, DECL_ANCHOR, 1)
        open(RVVC, "w").write(rvvc)
        open(OPS, "w").write(ops)
        print("reverted")
        return 0

    if KERNEL_NEW in rvvc:
        print("already applied")
        return 0
    for name, hay, needle in (("kernel", rvvc, KERNEL_ANCHOR),
                              ("decl", ops, DECL_ANCHOR),
                              ("loop", ops, LOOP_ANCHOR)):
        # KERNEL_ANCHOR appears twice (one namespace closes early for the C
        # entry points); anchor on the last occurrence.
        cnt = hay.count(needle)
        if name == "kernel":
            if cnt != 2:
                print("kernel anchor count %d" % cnt)
                return 1
        elif cnt != 1:
            print("%s anchor count %d" % (name, cnt))
            return 1

    # insert the kernel before the LAST namespace close
    idx = rvvc.rfind(KERNEL_ANCHOR)
    rvvc = rvvc[:idx] + KERNEL_NEW + rvvc[idx + len(KERNEL_ANCHOR):]
    ops = ops.replace(DECL_ANCHOR, DECL_NEW, 1)
    ops = ops.replace(LOOP_ANCHOR, LOOP_NEW, 1)
    open(RVVC, "w").write(rvvc)
    open(OPS, "w").write(ops)
    print("ssm_conv blocked transpose applied")
    return 0


sys.exit(main())
