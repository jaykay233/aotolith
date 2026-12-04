#!/usr/bin/env python3
"""Vectorise ggml_vec_mul_f32 for RVV.

The scalar loop in vec.h has no SIMD branch at all:

    for (int i = 0; i < n; ++i) z[i] = x[i]*y[i];

The gated delta net calls it once per state row per token to apply exp(g) to
the transposed state: S_v rows of S_v elements per head per token, 40 layers.
At 4k that is 1.3 billion scalar multiplies, and GATED_DELTA_NET is 16.9% of
prefill (FINDINGS_V47.md section 23).

One multiply per element and nothing else: no contraction, no reassociation, no
reduction, so the m8 vector form is bit-identical to the scalar loop by
construction. The kernel lives in ssm_conv_rvv.cpp, which is already built with
-fp-contract=off.

Usage: patch_mul_f32.py [--revert]
"""
import sys

VEC_H = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/vec.h"

MUL_ANCHOR = """inline static void ggml_vec_mul_f32 (const int n, float * z, const float * x, const float * y) { for (int i = 0; i < n; ++i) z[i]  = x[i]*y[i];   }
"""

MUL_NEW = """#if defined(__riscv_v_intrinsic) && defined(GGML_USE_CPU_RISCV64_SPACEMIT)
// Defined in ggml-cpu/spacemit/ssm_conv_rvv.cpp (built with -ffp-contract=off).
// One multiply per element, so any vector form is bit-identical to the loop
// below.
#ifdef __cplusplus
extern "C"
#endif
void ggml_vec_mul_f32_rvv(const int n, float * z, const float * x, const float * y);
#endif

inline static void ggml_vec_mul_f32 (const int n, float * z, const float * x, const float * y) {
#if defined(__riscv_v_intrinsic) && defined(GGML_USE_CPU_RISCV64_SPACEMIT)
    ggml_vec_mul_f32_rvv(n, z, x, y);
#else
    for (int i = 0; i < n; ++i) z[i]  = x[i]*y[i];
#endif
}
"""


def main():
    src = open(VEC_H).read()

    if "--revert" in sys.argv:
        if MUL_NEW not in src:
            print("no fast path")
            return 0
        src = src.replace(MUL_NEW, MUL_ANCHOR, 1)
        open(VEC_H, "w").write(src)
        print("reverted")
        return 0

    if MUL_NEW in src:
        print("already applied")
        return 0
    if src.count(MUL_ANCHOR) != 1:
        print("anchor count %d" % src.count(MUL_ANCHOR))
        return 1

    src = src.replace(MUL_ANCHOR, MUL_NEW, 1)
    open(VEC_H, "w").write(src)
    print("mul_f32 rvv path added")
    return 0


sys.exit(main())
