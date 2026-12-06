#!/usr/bin/env python3
"""Temporary GDN section profiler.

FINDINGS 84.4 left a gap between the model's GATED_DELTA_NET and the same row walk run
standalone at the model's shape, and section 84.5 could not close it by reasoning. Per call
the model has 16 heads and roughly 258 tokens; eight threads taking two heads each should
need 2 x 258 x 20.7 us = 10.7 ms, and the op reports 51.0 ms.

Guessing at the cause is what 84.4 did not resolve, so this times the state copy, the decay,
the delta dot and the attn dot separately inside one_chunk. Whichever holds the time decides
the next move. Runtime-gated on GGML_GDN_PROFILE, so the shipped path is unaffected.
"""
import sys

P = "ggml/src/ggml-cpu/ops.cpp"

PROLOGUE = '''static inline double gdn_now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e9 + (double) ts.tv_nsec;
}
static thread_local double g_gdn_sec[4];   // 0 state copy, 1 decay, 2 delta-dot+mad, 3 attn-dot
static thread_local double g_gdn_ns;       // whole one_chunk body

// ggml_compute_forward_gated_delta_net
static void ggml_compute_forward_gated_delta_net_one_chunk('''

OLD_HEAD = '''
// ggml_compute_forward_gated_delta_net
static void ggml_compute_forward_gated_delta_net_one_chunk('''

BODY_OPEN = '''    const float scale = 1.0f / sqrtf((float) S_v);
'''

MARK_OPEN = '''    const double t_body0 = gdn_now_ns();
    double t_mark = t_body0;
'''

STATE_COPY = '''        memcpy(s_out, s_in, S_v * S_v * sizeof(float));
'''

MARK_COPY = '''    t_mark = gdn_now_ns(); g_gdn_sec[0] += t_mark - t_body0;
'''

DECAY_END = '''            // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)
'''

MARK_DECAY = '''            { const double tn = gdn_now_ns(); g_gdn_sec[1] += tn - t_mark; t_mark = tn; }
'''

MAD_END = '''            for (int64_t j = 0; j < S_v; ++j) {
                ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
            }
'''

MARK_MAD = '''            { const double tn = gdn_now_ns(); g_gdn_sec[2] += tn - t_mark; t_mark = tn; }
'''

ATTN_END = '''            attn_data += S_v * H; // advance to next token
'''

MARK_ATTN = '''            { const double tn = gdn_now_ns(); g_gdn_sec[3] += tn - t_mark; g_gdn_ns += tn - t_body0; }
'''

REPORT_ANCHOR = '''    if (ith == 0) {
      ggml_threadpool_chunk_set(params->threadpool, nth);
    }
'''

REPORT = '''    static int64_t gdn_calls = 0;
    if (ith == 0 && getenv("GGML_GDN_PROFILE") != nullptr) {
        gdn_calls++;
        if (gdn_calls % 30 == 1) {
            fprintf(stderr, "[gdn-prof] call=%lld ntok=%lld heads=%lld th0_body=%.2fms "
                    "copy=%.2f decay=%.2f dotk+mad=%.2f dotq=%.2f\\n",
                    (long long) gdn_calls, (long long) V->ne[2], (long long) V->ne[1],
                    g_gdn_ns / 1e6, g_gdn_sec[0] / 1e6, g_gdn_sec[1] / 1e6,
                    g_gdn_sec[2] / 1e6, g_gdn_sec[3] / 1e6);
            g_gdn_sec[0] = g_gdn_sec[1] = g_gdn_sec[2] = g_gdn_sec[3] = 0.0;
            g_gdn_ns = 0.0;
        }
    }
'''


def main():
    s = open(P).read()

    def sub_once(old, new, name):
        n = s.count(old)
        if n != 1:
            sys.exit("anchor %s: expected exactly 1, found %d" % (name, n))
        return s.replace(old, new)

    s = sub_once(OLD_HEAD, PROLOGUE, "prologue")
    s = sub_once(BODY_OPEN, BODY_OPEN + MARK_OPEN, "body_open")
    s = sub_once(STATE_COPY, STATE_COPY + MARK_COPY, "state_copy")
    s = sub_once(DECAY_END, MARK_DECAY + DECAY_END, "decay")
    s = sub_once(MAD_END, MAD_END + MARK_MAD, "mad")
    s = sub_once(ATTN_END, ATTN_END + MARK_ATTN, "attn")
    s = sub_once(REPORT_ANCHOR, REPORT + REPORT_ANCHOR, "report")

    open(P, "w").write(s)
    print("GDN section profiler applied")


if __name__ == "__main__":
    main()
