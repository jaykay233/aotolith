#!/usr/bin/env python3
"""Fuse the four per-token passes over the gated-delta-net state (3x less traffic).

`ggml_compute_forward_gated_delta_net_one_chunk` streams the whole `S_v x S_v` state
four times per token per head:

    1. decay            S *= exp(g)          read 64 KB + write 64 KB
    2. delta dot        delta[j] = dot(Mj,k) read 64 KB
    3. outer product    Mj += k * delta[j]   read 64 KB + write 64 KB
    4. attn dot         attn[j] = dot(Mj,q)  read 64 KB
                                             --------------------------
                                             384 KB per token-head

At S_v = 128 that is 64 KB of state. Sixteen heads over eight threads puts 128 KB of
state per thread against a 64 KB L1, so the four passes run out of L2. The 10k profile
has GATED_DELTA_NET at 62.42 s and 0.27 TMAC, i.e. 7.5 GMAC/s, and 384 KB x 16 heads x
8511 tokens x 30 layers is 1.5 TB, which at 62.42 s is 24.5 GB/s - consistent with
being served from L2 rather than L1.

Every one of those steps is row-local: `delta[j]` depends only on row `j`, the update
`Mj += k*delta[j]` touches only row `j`, and `attn[j]` depends only on row `j`. Nothing
reads another row's result. So the four passes collapse into one pass that reads a row,
decays it, dots it against `k`, updates it, dots it against `q`, and writes it back:

    read 64 KB + write 64 KB = 128 KB per token-head   (3x less)

`delta` is not needed as an array at all - `delta[j]` was always consumed by row `j`
immediately - so the value becomes a local scalar and the `delta` buffer keeps holding
`exp(g)`, exactly as the kda path already used it. No work-buffer sizing changes.

Bit-exactness: each row runs the same `ggml_vec_*` calls on the same values in the same
order as before. Only the interleaving across `j` changes, and there is no cross-row
dependency, so every output is bit-identical.

Usage: gdn_fuse.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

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

NEW = """            // GDN_FUSED_ROW_BEGIN (see gdn_fuse.py)
            // All four steps below are row-local, so they run in one pass over the
            // state instead of four. Same ggml_vec_* calls per row, same order, so the
            // output is bit-identical.
            if (kda) {
                // exp(g) for the whole token, reused by every row (L1-resident).
                for (int64_t i = 0; i < S_v; ++i) {
                    delta[i] = expf(g_d[i]);
                }
            }
            const float g_scale = kda ? 1.0f : expf(g_d[0]);

            for (int64_t j = 0; j < S_v; ++j) {
                float * row = &s_out[j * S_v];

                // decay
                if (kda) {
                    ggml_vec_mul_f32(S_v, row, row, delta);
                } else {
                    ggml_vec_scale_f32(S_v, row, g_scale);
                }

                // delta[j] = dot(row j, k), consumed immediately - local scalar.
                float sum = 0.0f;
                ggml_vec_dot_f32(S_v, &sum, 0, row, 0, k_d, 0, 1);
                const float dj = (v_d[j] - sum) * beta_val;

                // outer product
                ggml_vec_mad_f32(S_v, row, k_d, dj);

                // attn_out[j] = dot(updated row j, q)
                float asum = 0.0f;
                ggml_vec_dot_f32(S_v, &asum, 0, row, 0, q_d, 0, 1);
                attn_data[j] = asum * scale;
            }
            // GDN_FUSED_ROW_END
"""


def main():
    src = open(SRC).read()
    if "--revert" in sys.argv:
        if NEW not in src:
            print("fused block not present")
            return 0
        src = src.replace(NEW, OLD, 1)
        open(SRC, "w").write(src)
        print("gdn fusion removed")
        return 0

    if "GDN_FUSED_ROW_BEGIN" in src:
        print("already applied")
        return 0
    if src.count(OLD) != 1:
        print("anchor count %d" % src.count(OLD))
        return 1
    src = src.replace(OLD, NEW, 1)
    open(SRC, "w").write(src)
    print("gdn fusion applied")
    return 0


sys.exit(main())
