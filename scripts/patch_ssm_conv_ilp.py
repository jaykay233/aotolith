#!/usr/bin/env python3
"""Specialise ggml_compute_forward_ssm_conv_f32 on nc == 4, bit-exactly.

Section 12 of FINDINGS_V47.md recorded two results: interleaving four rows while
the tap loop stays rolled is bit-exact but buys nothing, and unrolling the taps
is 1.56x faster but changes the reduction.

The interleave is not what changes the reduction. Row 0 still accumulates tap0,
tap1, tap2, tap3 in that order in both versions; nesting rows inside that
sequence leaves each row's own order untouched. What changed the answer is that
gcc vectorised the unrolled block and reduced the four products with a vector
horizontal sum.

So this version keeps the four-row interleave, keeps each row's exact statement
order, and turns vectorisation off for just this helper. Four independent
accumulator chains give the sixteen loads somewhere to go, and the arithmetic
stays in the reference order, so the output must be bit-exact.

Usage: patch_ssm_conv_ilp.py [--revert]
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

HELPER = """// Four rows of the SSM convolution in flight, taps unrolled to nc == 4.
//
// The generic loop below is vectorised by gcc into vmul + vfredosum, i.e. four
// products followed by an ordered reduction: multiply, then add, never fused.
// Writing the taps out by hand gives gcc the chance to contract each pair into
// fmadd.s, and fma(a,b,c) rounds once where round(a*b)+c rounds twice, so the
// last bits differ and greedy decode takes a different token. fp-contract=off
// restores the reference arithmetic; no-tree-vectorize keeps the four rows as
// four independent scalar chains. Verified by md5 of the generated text.
__attribute__((optimize("no-tree-vectorize", "fp-contract=off")))
static void ggml_ssm_conv_nc4(const float * __restrict s, const float * __restrict c,
                              float * __restrict x, int64_t ir, int64_t ncs) {
    int64_t i1 = 0;
    for (; i1 + 4 <= ir; i1 += 4) {
        const float * s0 = s + (size_t) (i1    ) * ncs;
        const float * s1 = s + (size_t) (i1 + 1) * ncs;
        const float * s2 = s + (size_t) (i1 + 2) * ncs;
        const float * s3 = s + (size_t) (i1 + 3) * ncs;
        const float * c0 = c + (size_t) (i1    ) * 4;
        const float * c1 = c + (size_t) (i1 + 1) * 4;
        const float * c2 = c + (size_t) (i1 + 2) * 4;
        const float * c3 = c + (size_t) (i1 + 3) * 4;
        float sumf0 = 0.0f, sumf1 = 0.0f, sumf2 = 0.0f, sumf3 = 0.0f;
        sumf0 += s0[0] * c0[0];
        sumf1 += s1[0] * c1[0];
        sumf2 += s2[0] * c2[0];
        sumf3 += s3[0] * c3[0];
        sumf0 += s0[1] * c0[1];
        sumf1 += s1[1] * c1[1];
        sumf2 += s2[1] * c2[1];
        sumf3 += s3[1] * c3[1];
        sumf0 += s0[2] * c0[2];
        sumf1 += s1[2] * c1[2];
        sumf2 += s2[2] * c2[2];
        sumf3 += s3[2] * c3[2];
        sumf0 += s0[3] * c0[3];
        sumf1 += s1[3] * c1[3];
        sumf2 += s2[3] * c2[3];
        sumf3 += s3[3] * c3[3];
        x[i1 + 0] = sumf0;
        x[i1 + 1] = sumf1;
        x[i1 + 2] = sumf2;
        x[i1 + 3] = sumf3;
    }
    for (; i1 < ir; ++i1) {
        const float * sp = s + (size_t) i1 * ncs;
        const float * cp = c + (size_t) i1 * 4;
        float sumf = 0.0f;
        sumf += sp[0] * cp[0];
        sumf += sp[1] * cp[1];
        sumf += sp[2] * cp[2];
        sumf += sp[3] * cp[3];
        x[i1] = sumf;
    }
}

"""

ANCHOR = "static void ggml_compute_forward_ssm_conv_f32("

OLD = """            for (int i1 = 0; i1 < ir; ++i1) {
                // rowwise dot product
                // NOTE: not using ggml_vec_dot_f32, because its sum is in double precision
                float sumf = 0.0f;

                // d_conv
                for (int i0 = 0; i0 < nc; ++i0) {
                    sumf += s[i0 + i1*ncs] * c[i0 + i1*nc];
                }
                x[i1] = sumf;
            }
"""

NEW = """            if (nc == 4) {
                ggml_ssm_conv_nc4(s, c, x, ir, ncs);
            } else
            for (int i1 = 0; i1 < ir; ++i1) {
                // rowwise dot product
                // NOTE: not using ggml_vec_dot_f32, because its sum is in double precision
                float sumf = 0.0f;

                // d_conv
                for (int i0 = 0; i0 < nc; ++i0) {
                    sumf += s[i0 + i1*ncs] * c[i0 + i1*nc];
                }
                x[i1] = sumf;
            }
"""


def main():
    revert = "--revert" in sys.argv
    s = open(OPS).read()

    if revert:
        if s.count(HELPER) != 1 or s.count(NEW) != 1:
            print("revert: patched text not found")
            return 1
        s = s.replace(HELPER, "", 1).replace(NEW, OLD, 1)
        open(OPS, "w").write(s)
        print("reverted")
        return 0

    if s.count(NEW) == 1 and s.count(HELPER) == 1:
        print("already applied")
        return 0
    if s.count(ANCHOR) != 1:
        print("anchor not found (count=%d)" % s.count(ANCHOR))
        return 1
    if s.count(OLD) != 1:
        print("row loop not found (count=%d)" % s.count(OLD))
        return 1

    s = s.replace(ANCHOR, HELPER + ANCHOR, 1)
    s = s.replace(OLD, NEW, 1)
    open(OPS, "w").write(s)
    print("installed nc==4 ILP helper, vectorisation off")
    return 0


sys.exit(main())
