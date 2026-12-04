#!/usr/bin/env python3
"""Fuse the four passes of the gated delta net inner loop into one row walk.

One_chunk walks the transposed state four times per token:

    row j *= exp(g)            (read row, write row)
    delta[j] = dot(row j, k)   (read row)
    row j  += delta[j] * k     (read row, write row)
    attn[j]  = dot(row j, q)   (read row)

Every one of those touches only row j. Nothing in row j's update depends on any
other row, so the four walks can be one walk that finishes a row before moving
on, and the row's 512 bytes stay in L1 instead of being pushed out to L2 three
times between passes. The state is S_v*S_v = 64 KB per head, which does not fit
in L1 next to the two heads a thread owns.

No arithmetic changes: same calls, same order, same rounding, so the output is
bit-identical. GGML_GDN_FUSED=0 puts the original four walks back for A/B.
"""
import sys

P = "ggml/src/ggml-cpu/ops.cpp"

OLD = """            if (kda) {
                // precompute exp(g) into delta scratch (reused below)
                for (int64_t i = 0; i < S_v; ++i) {
                    delta[i] = expf(g_d[i]);
                }
                // S[i][:] *= exp(g[i]) => for each row j of M: M[j][i] *= exp(g[i])
                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                }
            } else {
                ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
            }

            // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)
            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                delta[j] = (v_d[j] - sum) * beta_val;
            }

            // outer product: S[i][j] += k[i] * delta[j] => M[j][i] += delta[j] * k[i]
            for (int64_t j = 0; j < S_v; ++j) {
                ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
            }

            // attn_out[j] = sum_i S[i][j] * q[i] = dot(row j of M, q)
            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, q_d, 0, 1);
                attn_data[j] = sum * scale;
            }
"""

NEW = """            if (gdn_fused) {
                // Every step below touches only row j of the transposed state:
                // scale it by exp(g), dot it with k, move it along k by that
                // dot, dot it with q. No row's update reads another row, so the
                // four walks over the state become one walk that finishes a row
                // before moving on, and each row's 512 bytes stay in L1 for all
                // four steps. Same calls in the same order, so the result is
                // bit-identical.
                if (kda) {
                    for (int64_t i = 0; i < S_v; ++i) {
                        delta[i] = expf(g_d[i]);
                    }
                }
                const float g_scale = kda ? 1.0f : expf(g_d[0]);

                for (int64_t j = 0; j < S_v; ++j) {
                    float * row = &s_out[j * S_v];

                    if (kda) {
                        // S[i][j] *= exp(g[i])
                        ggml_vec_mul_f32(S_v, row, row, delta);
                    } else {
                        ggml_vec_scale_f32(S_v, row, g_scale);
                    }

                    // delta[j] = sum_i S[i][j] * k[i]
                    float sum = 0.0f;
                    ggml_vec_dot_f32(S_v, &sum, 0, row, 0, k_d, 0, 1);
                    const float dj = (v_d[j] - sum) * beta_val;

                    // outer product: S[i][j] += k[i] * delta[j]
                    ggml_vec_mad_f32(S_v, row, k_d, dj);

                    // attn_out[j] = sum_i S[i][j] * q[i]
                    float asum = 0.0f;
                    ggml_vec_dot_f32(S_v, &asum, 0, row, 0, q_d, 0, 1);
                    attn_data[j] = asum * scale;
                }
            } else {
            if (kda) {
                // precompute exp(g) into delta scratch (reused below)
                for (int64_t i = 0; i < S_v; ++i) {
                    delta[i] = expf(g_d[i]);
                }
                // S[i][:] *= exp(g[i]) => for each row j of M: M[j][i] *= exp(g[i])
                for (int64_t j = 0; j < S_v; ++j) {
                    ggml_vec_mul_f32(S_v, &s_out[j * S_v], &s_out[j * S_v], delta);
                }
            } else {
                ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
            }

            // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)
            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, k_d, 0, 1);
                delta[j] = (v_d[j] - sum) * beta_val;
            }

            // outer product: S[i][j] += k[i] * delta[j] => M[j][i] += delta[j] * k[i]
            for (int64_t j = 0; j < S_v; ++j) {
                ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
            }

            // attn_out[j] = sum_i S[i][j] * q[i] = dot(row j of M, q)
            for (int64_t j = 0; j < S_v; ++j) {
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, &s_out[j * S_v], 0, q_d, 0, 1);
                attn_data[j] = sum * scale;
            }
            }
"""

# Declare the switch once per op instead of once per token.
SCALE_OLD = """    const float scale = 1.0f / sqrtf((float) S_v);
"""
SCALE_NEW = """    const float scale = 1.0f / sqrtf((float) S_v);

    static const bool gdn_fused = [] {
        const char * e = getenv("GGML_GDN_FUSED");
        return !(e && e[0] == '0');
    }();
"""


def main():
    revert = "--revert" in sys.argv
    src = open(P).read()

    if revert:
        if NEW in src:
            src = src.replace(NEW, OLD, 1).replace(SCALE_NEW, SCALE_OLD, 1)
            open(P, "w").write(src)
            print("gdn fused pass reverted")
        else:
            print("nothing to revert")
        return

    if NEW in src:
        print("already applied")
        return
    if src.count(OLD) != 1:
        print("gdn anchor count %d" % src.count(OLD))
        sys.exit(1)
    if src.count(SCALE_OLD) != 1:
        print("scale anchor count %d" % src.count(SCALE_OLD))
        sys.exit(1)
    src = src.replace(OLD, NEW, 1).replace(SCALE_OLD, SCALE_NEW, 1)
    open(P, "w").write(src)
    print("gdn inner loop fused")


main()
