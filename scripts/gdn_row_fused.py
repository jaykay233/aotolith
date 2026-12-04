#!/usr/bin/env python3
"""Fuse the four per-token passes over the GDN state matrix into one per-row loop.

The delta-rule recurrence keeps a state matrix per (head, sequence). It is stored
transposed, so row j is contiguous. Per token the generic code walks the whole
matrix four times:

    for j: row *= exp(g)             pass 1
    for j: delta[j] = (v[j] - row.k) * beta
    for j: row += k * delta[j]       pass 3
    for j: attn[j]  = row.q * scale

Every one of those steps reads or writes only row j. Nothing couples two rows:
delta[j] is computed from row j alone and applied to row j alone. So the four
loops can be one loop over j, and then each 512-byte row (S_v = 128 floats) is
used by all four steps while it is still in L1 instead of being re-streamed from
L2/DRAM. That is 384 KB of traffic per token-head collapsed to 128 KB.

The arithmetic is untouched: the same ggml_vec_mul_f32 / ggml_vec_dot_f32 /
ggml_vec_mad_f32 calls in the same order on the same elements. Only the loop
nesting and the temporary that holds delta[j] change, and delta[j] was already a
scalar per row. So this is bit-exact by construction rather than by measurement.

Usage: gdn_row_fused.py [--revert]
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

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

NEW = """            // One pass over the state matrix instead of four. Each row is
            // scaled, projected onto k, rank-1 updated, and projected onto q
            // while it is still hot; every step is row-local so this is the
            // same arithmetic in the same order.
            const float g_scalar = kda ? 0.0f : expf(g_d[0]);
            if (kda) {
                // exp(g) is per column, shared by every row
                for (int64_t i = 0; i < S_v; ++i) {
                    delta[i] = expf(g_d[i]);
                }
            }

            for (int64_t j = 0; j < S_v; ++j) {
                float * row = &s_out[j * S_v];

                // S[i][:] *= exp(g[i]) => for row j of M: M[j][i] *= exp(g[i])
                if (kda) {
                    ggml_vec_mul_f32(S_v, row, row, delta);
                } else {
                    ggml_vec_scale_f32(S_v, row, g_scalar);
                }

                // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, row, 0, k_d, 0, 1);
                const float dj = (v_d[j] - sum) * beta_val;

                // outer product: S[i][j] += k[i] * delta[j] => M[j][i] += delta[j] * k[i]
                ggml_vec_mad_f32(S_v, row, k_d, dj);

                // attn_out[j] = sum_i S[i][j] * q[i] = dot(row j of M, q)
                float sum_q = 0.0f;
                ggml_vec_dot_f32(S_v, &sum_q, 0, row, 0, q_d, 0, 1);
                attn_data[j] = sum_q * scale;
            }
"""


def main():
    src = open(OPS).read()
    if "--revert" in sys.argv:
        if NEW in src:
            src = src.replace(NEW, OLD, 1)
            open(OPS, "w").write(src)
            print("reverted")
        else:
            print("not applied")
        return 0

    if NEW in src:
        print("already applied")
        return 0
    if src.count(OLD) != 1:
        print("anchor count %d" % src.count(OLD))
        return 1
    src = src.replace(OLD, NEW, 1)
    open(OPS, "w").write(src)
    print("gdn row-fused")
    return 0


sys.exit(main())
