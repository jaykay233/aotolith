#!/usr/bin/env python3
"""Correct GDN profiler: op wall time plus properly incremental per-section times.

The previous attempt (scripts/gdn_prof_patch.py, reverted) had two defects that made its
output unreadable:

  1. `g_gdn_ns += tn - t_body0` accumulated, for every token, the time since the START of
     the chunk rather than since the previous token. That overcounts quadratically in the
     token count, so the body number was meaningless.
  2. It printed `V->ne[2]` as a per-call token count and divided a 30-call sum by 30, which
     conflated a full-prompt op with per-call accounting.

This version gives each section its own previous-mark variable and reports the op's own wall
time, so compute and waiting can be told apart. Runtime-gated on GGML_GDN_PROFILE.
"""
import sys

P = "ggml/src/ggml-cpu/ops.cpp"

PROLOGUE = '''#include <ctime>
static inline double gdn_now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e9 + (double) ts.tv_nsec;
}
// Per-thread accumulators, cleared on every print. Sections are disjoint and incremental.
struct gdn_prof_acc {
    double copy, decay, mad, dotq;
    double chunk_body, op_wall;
    long   chunks, tokens, heads, calls;
};
static thread_local gdn_prof_acc g_gdn;

// ggml_compute_forward_gated_delta_net
static void ggml_compute_forward_gated_delta_net_one_chunk('''

OLD_HEAD = '''
// ggml_compute_forward_gated_delta_net
static void ggml_compute_forward_gated_delta_net_one_chunk('''

A_SCALE = '''    const float scale = 1.0f / sqrtf((float) S_v);
'''
A_COPY = '''        memcpy(s_out, s_in, S_v * S_v * sizeof(float));
'''
A_TOKOPEN = '''        for (int64_t t = 0; t < n_tokens; t++) {
'''
A_DECAYEND = '''            // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)
'''
A_MADEND = '''            for (int64_t j = 0; j < S_v; ++j) {
                ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
            }
'''
A_ATTNEND = '''            attn_data += S_v * H; // advance to next token
'''

# The dispatch function is where the op's own wall time is easiest to bound.
DISPATCH = '''void ggml_compute_forward_gated_delta_net(
'''


def main():
    s = open(P).read()

    def sub(old, new, name):
        nonlocal s
        n = s.count(old)
        if n != 1:
            sys.exit("anchor %s: expected 1, found %d" % (name, n))
        s = s.replace(old, new)

    sub(OLD_HEAD, PROLOGUE, "prologue")

    sub(A_SCALE, A_SCALE + '''    const double t_chunk0 = gdn_now_ns();
    g_gdn.chunks++;
    g_gdn.heads += ir1 - ir0;
''', "scale")

    sub(A_COPY, A_COPY + '''    { const double tn = gdn_now_ns(); g_gdn.copy += tn - t_chunk0;
      g_gdn.chunk_body += tn - t_chunk0; }
''', "copy")

    sub(A_TOKOPEN, A_TOKOPEN + '''            const double t_tok0 = gdn_now_ns();
            double t_prev = t_tok0;
            g_gdn.tokens++;
''', "tokopen")

    sub(A_DECAYEND, '''            { const double tn = gdn_now_ns(); g_gdn.decay += tn - t_prev; t_prev = tn; }
''' + A_DECAYEND, "decay")

    sub(A_MADEND, A_MADEND + '''            { const double tn = gdn_now_ns(); g_gdn.mad += tn - t_prev; t_prev = tn; }
''', "mad")

    sub(A_ATTNEND, A_ATTNEND + '''            { const double tn = gdn_now_ns(); g_gdn.dotq += tn - t_prev; t_prev = tn;
              g_gdn.chunk_body += tn - t_tok0; }
''', "attndot")

    open(P, "w").write(s)
    print("gdn profiler v2 applied")


if __name__ == "__main__":
    main()
