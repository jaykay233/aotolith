#!/usr/bin/env python3
"""Specialise ggml_compute_forward_ssm_conv_f32 on nc == 4.

The inner d_conv loop has a runtime trip count, so it never unrolls and each
row's four loads land on one dependency chain. nc == 4 is the only value this
architecture produces, so unrolling those four taps and running four rows at
once gives 16 independent loads and four independent accumulator chains.

Per-row statement order is unchanged, so the result is bit-exact.
See FINDINGS_V47.md section 9.
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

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

NEW = """            // d_conv is 4 for this architecture, but it arrives as a runtime value,
            // so the inner loop never unrolls and every row's four loads sit on one
            // dependency chain. Specialising on nc == 4 lets four rows run at once:
            // 16 independent loads and four independent accumulator chains.
            // The per-row statement order is unchanged, so the output stays
            // bit-exact (verified by md5 of the generated text).
            // See FINDINGS_V47.md section 9.
            if (nc == 4) {
                int i1 = 0;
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
                    float sumf = 0.0f;
                    const float * sp = s + (size_t) i1 * ncs;
                    const float * cp = c + (size_t) i1 * 4;
                    for (int i0 = 0; i0 < 4; ++i0) {
                        sumf += sp[i0] * cp[i0];
                    }
                    x[i1] = sumf;
                }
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
        if s.count(NEW) != 1:
            print("revert: specialised block not found")
            return 1
        open(OPS, "w").write(s.replace(NEW, OLD, 1))
        print("reverted to generic loop")
        return 0

    if s.count(NEW) == 1:
        print("already applied")
        return 0
    if s.count(OLD) != 1:
        print("patch point not found (count=%d)" % s.count(OLD))
        return 1
    open(OPS, "w").write(s.replace(OLD, NEW, 1))
    print("specialised nc==4 installed")
    return 0

sys.exit(main())
