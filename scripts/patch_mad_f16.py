#!/usr/bin/env python3
"""Vectorise ggml_vec_mad_f16 for RVV, which flash attention calls once per key.

`ggml_vec_mad_f16` in ggml-cpu/vec.h picks a SIMD path through `GGML_F16_VEC`,
and `GGML_F16_VEC` is defined only for x86 and ARM. In the RISC-V block of
`simd-mappings.h` only `GGML_SIMD` is defined, so on this target `GGML_F16_VEC`
is undefined and the function falls through to `np = 0` and the scalar tail:

    y[i] = fp16(f32(y[i]) + f32(x[i])*v);

Flash attention calls this once per key with n = DV = 256 to accumulate
`VKQ += v * exp(s - M)`, so at 10k context that is
`n_head * n_tokens * n_keys * DV` scalar conversions, multiplies and adds. The
QK dot product already has an RVV path (`vfwmacc` plus an ordered `vfredusum`),
which is why the attention block measured 21 GMAC/s against the ~43 GMAC/s that
the f32 vector unit sustains: half of it is this loop. See FINDINGS_V47.md §21.

The replacement widens both operands to f32, multiplies, adds, and narrows back,
which is the operation the scalar tail performs. It lives in ssm_conv_rvv.cpp
because that file is compiled with -ffp-contract=off, so the multiply and the
add stay separate rounded operations exactly as in the scalar tail.

Usage: patch_mad_f16.py [--revert]
"""
import sys

VEC_H = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/vec.h"
MAD_ANCHOR = """inline static void ggml_vec_mad_f16(const int n, ggml_fp16_t * GGML_RESTRICT y, const ggml_fp16_t * GGML_RESTRICT x, const float v) {
"""
MAD_NEW = """#if defined(__riscv_v_intrinsic) && defined(__riscv_zvfh) && defined(GGML_USE_CPU_RISCV64_SPACEMIT)
// Widening f32 vector version, defined in ggml-cpu/spacemit/ssm_conv_rvv.cpp,
// which is built with -ffp-contract=off so that mul and add stay separate.
#ifdef __cplusplus
extern "C"
#endif
void ggml_vec_mad_f16_rvv(const int n, ggml_fp16_t * GGML_RESTRICT y, const ggml_fp16_t * GGML_RESTRICT x, const float v);
#endif

inline static void ggml_vec_mad_f16(const int n, ggml_fp16_t * GGML_RESTRICT y, const ggml_fp16_t * GGML_RESTRICT x, const float v) {
#if defined(__riscv_v_intrinsic) && defined(__riscv_zvfh) && defined(GGML_USE_CPU_RISCV64_SPACEMIT)
    ggml_vec_mad_f16_rvv(n, y, x, v);
    return;
#endif
"""


def main():
    src = open(VEC_H).read()

    if "--revert" in sys.argv:
        if MAD_NEW not in src:
            print("no fast path")
            return 0
        src = src.replace(MAD_NEW, MAD_ANCHOR, 1)
        open(VEC_H, "w").write(src)
        print("reverted")
        return 0

    if MAD_NEW in src:
        print("already applied")
        return 0
    if src.count(MAD_ANCHOR) != 1:
        print("anchor count %d" % src.count(MAD_ANCHOR))
        return 1

    src = src.replace(MAD_ANCHOR, MAD_NEW, 1)
    open(VEC_H, "w").write(src)
    print("mad_f16 rvv path added")
    return 0


sys.exit(main())
