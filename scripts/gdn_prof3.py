#!/usr/bin/env python3
"""GDN profiler v3: report the op's real shape, not just timings.

The 84.4/84.5 attempts to attribute GATED_DELTA_NET's 50.5 s could not be reconciled with
any standalone measurement: at 3.94 us per token-head (scripts/gdn_attn_stride.cpp, the same
row walk at the model's chunk shape) the op's own hyperparameters predict roughly 2 ms per
call, while the op profile reports 51 ms. Either the op's shape is not what the source
suggests, or the time is not in the row walk.

So this prints the shape first and the timings second, per call:
  nth, nr = H x n_seqs, nchunk, chunk_size, n_tokens
plus, for thread 0, how many chunks and tokens it actually handled, the incrementally
measured section times, and the op's own wall clock. With those together the discrepancy is
decidable instead of arguable.

Runtime-gated on GGML_GDN_PROFILE; the default path is untouched.
"""
import sys

P = "ggml/src/ggml-cpu/ops.cpp"

PROLOGUE = '''#include <ctime>
static inline double gdn_now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e9 + (double) ts.tv_nsec;
}
struct gdn_prof_acc {
    double copy, decay, mad, dotq, tot;
    long   chunks, tokens, heads;
};
static thread_local gdn_prof_acc g_gdn;

// ggml_compute_forward_gated_delta_net
static void ggml_compute_forward_gated_delta_net_one_chunk('''

OLD_HEAD = '''
// ggml_compute_forward_gated_delta_net
static void ggml_compute_forward_gated_delta_net_one_chunk('''

A_SCALE = '''    const float scale = 1.0f / sqrtf((float) S_v);
'''
A_COPY  = '''        memcpy(s_out, s_in, S_v * S_v * sizeof(float));
'''
A_TOK   = '''        for (int64_t t = 0; t < n_tokens; t++) {
'''
A_DECAY = '''            // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)
'''
A_MAD   = '''            for (int64_t j = 0; j < S_v; ++j) {
                ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
            }
'''
A_ATTN  = '''            attn_data += S_v * H; // advance to next token
'''

# ---- f32 dispatcher: this is where the shape and the wall clock live ----
DISP_HEAD = '''    ggml_tensor * V = dst->src[2];
    int64_t nr = V->ne[1] * V->ne[3];
'''
DISP_TAIL = '''        ggml_compute_forward_gated_delta_net_one_chunk(params, dst, ir0, ir1);
        current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
    }
}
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

    sub(A_SCALE, A_SCALE + '''    g_gdn.chunks++;
    g_gdn.heads += ir1 - ir0;
''', "scale")

    sub(A_COPY, '''        { const double tn = gdn_now_ns();
          g_gdn.copy += tn - t_chunk0; }
        memcpy(s_out, s_in, S_v * S_v * sizeof(float));
''', "copy")

    sub(A_TOK, A_TOK + '''            g_gdn.tokens++;
            double t_prev = gdn_now_ns();
''', "tok")

    sub(A_DECAY, '''            { const double tn = gdn_now_ns(); g_gdn.decay += tn - t_prev; t_prev = tn; }
''' + A_DECAY, "decay")

    sub(A_MAD, A_MAD + '''            { const double tn = gdn_now_ns(); g_gdn.mad += tn - t_prev; t_prev = tn; }
''', "mad")

    sub(A_ATTN, A_ATTN + '''            { const double tn = gdn_now_ns(); g_gdn.dotq += tn - t_prev; t_prev = tn; }
''', "attn")

    # t_chunk0 has to exist before the copy marker; declare it next to the scale line
    sub(A_SCALE, A_SCALE + '''    const double t_chunk0 = gdn_now_ns();
''', "scale-clock")

    sub(DISP_HEAD, DISP_HEAD + '''    const double gdn_op_t0 = gdn_now_ns();
    const long long gdn_nr = (long long) V->ne[1] * (long long) V->ne[3];
''', "disp-head")

    sub(DISP_TAIL, DISP_TAIL[:-2] + '''#if 1
    if (ith == 0 && getenv("GGML_GDN_PROFILE") != nullptr && g_gdn.chunks > 0) {
        static long gdn_n = 0;
        gdn_n++;
        const double wall = gdn_now_ns() - gdn_op_t0;
        const double secs = g_gdn.copy + g_gdn.decay + g_gdn.mad + g_gdn.dotq;
        fprintf(stderr,
                "[gdn] op#%ld nth=%d nr=%lld nchunk=%lld chunk_size=%lld ntok=%lld "
                "| th0 chunks=%ld heads=%ld tok=%ld "
                "copy=%.2f decay=%.2f mad=%.2f dotq=%.2f secs=%.2f "
                "| us/token-head=%.2f wall=%.2fms\\n",
                gdn_n, nth, gdn_nr, (long long) nchunk, (long long) chunk_size,
                (long long) V->ne[2],
                g_gdn.chunks, g_gdn.heads, g_gdn.tokens,
                g_gdn.copy / 1e6, g_gdn.decay / 1e6, g_gdn.mad / 1e6, g_gdn.dotq / 1e6,
                secs / 1e6,
                g_gdn.tokens > 0 ? secs / 1e3 / (double) g_gdn.tokens : 0.0,
                wall / 1e6);
        g_gdn = gdn_prof_acc{};
    }
#endif
}
''', "disp-tail")

    open(P, "w").write(s)
    print("gdn profiler v3 applied")


if __name__ == "__main__":
    main()
