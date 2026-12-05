"""Vectorise ggml_vec_max_f32 for RVV.

Section 53.6 split attention's softmax and found the per-row maximum is 66.7% of it:
100.36 thread-seconds out of 684 at 10k, against 11.66 s for the running-state rescale
and 38.38 s for the exponentials. The function it calls is a scalar loop:

    inline static void ggml_vec_max_f32(const int n, float * s, const float * x) {
        float max = -INFINITY;
        for (int i = 0; i < n; ++i) {
            max = MAX(max, x[i]);
        }
        *s = max;
    }

`MAX` is `((a) > (b) ? (a) : (b))`, which on a vector machine with dependent branchy
selects costs about 31 cycles per element here (2013 cycles for the 64-wide attention row),
so a 64-element max is 1.9 us of a 2.3 us softmax row.

Taking the maximum is order-independent: for any permutation of a set of finite values the
result is the same, bit for bit. So a vector reduction cannot move the reference stream,
and this is the one rearrangement in this loop that is safe on its own terms rather than by
an argument about tolerances.

NaN and signed zero are the two cases where a reduction is not order-free, and neither can
occur in the inputs that reach this function: attention scores are finite floats or
-INFINITY (the mask adds -inf, the padding is set to -inf), and the soft-max op and
flash-attn paths feed the same kind of data. The -INFINITY seed matches the scalar
initialiser, so an all-masked row still yields -INFINITY and the caller's skip branch fires
exactly as before.

The m4 group is used because at vlenb = 128 it holds 128 lanes, so a 64-element row is one
load and one reduction rather than two.

Usage: vec_max_rvv.py [--revert]
"""
import sys

VEC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/vec.h"
BAK = "/tmp/vec.h.maxrvv"

OLD = """inline static void ggml_vec_max_f32(const int n, float * s, const float * x) {
#ifndef GGML_USE_ACCELERATE
    float max = -INFINITY;
    for (int i = 0; i < n; ++i) {
        max = MAX(max, x[i]);
    }
    *s = max;
#else
    vDSP_maxv(x, 1, s, n);
#endif
}"""

NEW = """inline static void ggml_vec_max_f32(const int n, float * s, const float * x) {
#if defined(__riscv_v_intrinsic)
    // A maximum is order-independent for finite values, so a vector reduction produces
    // the same bits as the scalar loop. See vec_max_rvv.py.
    vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(-INFINITY, 1);
    for (int i = 0; i < n; ) {
        const size_t       vl = __riscv_vsetvl_e32m4((size_t) (n - i));
        const vfloat32m4_t v  = __riscv_vle32_v_f32m4(x + i, vl);
        vmax = __riscv_vfredmax_vs_f32m4_f32m1(v, vmax, vl);
        i += (int) vl;
    }
    *s = __riscv_vfmv_f_s_f32m1_f32(vmax);
#elif !defined(GGML_USE_ACCELERATE)
    float max = -INFINITY;
    for (int i = 0; i < n; ++i) {
        max = MAX(max, x[i]);
    }
    *s = max;
#else
    vDSP_maxv(x, 1, s, n);
#endif
}"""


def main():
    src = open(VEC).read()
    if "--revert" in sys.argv:
        open(VEC, "w").write(open(BAK).read())
        print("restored from %s" % BAK)
        return 0

    with open(BAK, "w") as f:
        f.write(src)

    if src.count(OLD) != 1:
        raise SystemExit("anchor count %d" % src.count(OLD))
    open(VEC, "w").write(src.replace(OLD, NEW, 1))
    print("vectorised max applied")
    return 0


sys.exit(main())
