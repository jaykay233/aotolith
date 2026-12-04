#!/usr/bin/env python3
"""Temporary section accounting for ggml_compute_forward_gated_delta_net_one_chunk.

GATED_DELTA_NET is 16.9% of 4k prefill (35.6 s) while doing about 5 GMAC, which
is 18 MMAC/s per thread against a ~43 GMAC/s f32 vector peak. Every pass over
the state is on an m8 RVV path now (dot, mad, scale, mul), so the time has to be
in one section or outside the arithmetic. Sections:

    state_in   memcpy of the input state into the work buffer, once per head
    scale      loop preamble + exp(g) + the row scale pass
    dot_k      delta[j] = (v[j] - dot(row j, k)) * beta
    mad        row j += delta[j] * k
    dot_q      attn[j] = dot(row j, q) * scale
    snap       attn_data += and the K > 1 per-token snapshot memcpy

Marks advance a local `g_ts`, so they compose: the mark after the K > 1 block
still fires when the branch is not taken, so nothing between iterations is
dropped. TOKENS counts token iterations (the per-head init does not).

Diagnostic only. Run with GGML_GDN_SECTIONS=1. Totals accumulate across every
call of the op in one run, so the last printed block is the run total.

Usage: gdn_sections.py [--revert]
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

BEGIN = "            // GDN_SECTIONS_BEGIN\n"
END = "            // GDN_SECTIONS_END\n"

GLOBALS = """#include <cstdio>
#include <cstdlib>
#include <ctime>

namespace gdn_section_cycles {
// One row per thread, one column per section. Each thread only writes its own
// row, so there are no races; thread 0 sums the rows when it prints.
//   0 state_in, 1 scale, 2 dot_k, 3 mad, 4 dot_q, 5 snap, 6 tokens
enum { STATE_IN, SCALE, DOTK, MAD, DOTQ, SNAP, TOKENS, NSEC };
static uint64_t g_sec[64][NSEC];

// rdcycle traps in user mode on this board, so the clock is CLOCK_MONOTONIC
// through the vDSO. Units are nanoseconds; sections are microseconds, so the
// ~25 ns call cost is noise.
static inline uint64_t rd() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

static inline void add(int ith, int sec, uint64_t c0, uint64_t c1) {
    if (ith >= 0 && ith < 64) {
        g_sec[ith][sec] += c1 - c0;
    }
}

static void report(int nth) {
    if (!getenv("GGML_GDN_SECTIONS")) {
        return;
    }
    uint64_t t[NSEC] = {0};
    for (int th = 0; th < nth && th < 64; ++th) {
        for (int s = 0; s < NSEC; ++s) {
            t[s] += g_sec[th][s];
        }
    }
    const uint64_t tot = t[STATE_IN] + t[SCALE] + t[DOTK] + t[MAD] + t[DOTQ] + t[SNAP];
    if (tot == 0) {
        return;
    }
    static const char * names[NSEC] = {"state_in", "scale", "dot_k", "mad", "dot_q", "snap"};
    fprintf(stderr, "GDN_SECTIONS total=%.3fs token_heads=%llu\\n", (double) tot / 1e9,
            (unsigned long long) t[TOKENS]);
    for (int s = 0; s < NSEC; ++s) {
        const double per = t[TOKENS] ? (double) t[s] / (double) t[TOKENS] : 0.0;
        fprintf(stderr, "GDN_SECTIONS   %-8s %8.3fs %5.1f%%  %7.0f ns/tokhead\\n", names[s],
                (double) t[s] / 1e9, 100.0 * (double) t[s] / (double) tot, per * 1e9);
    }
}
} // namespace gdn_section_cycles

"""

# mark(sec) goes BEFORE the anchor: it closes the section that just ran.
MARKS = [
    ("STATE_IN", '        // attn output pointer for first token of this (head, seq)\n'),
    ("SCALE",    "            // delta[j] = sum_i S[i][j] * k[i] = dot(row j of M, k)\n"),
    ("DOTK",     "            // outer product: S[i][j] += k[i] * delta[j] => M[j][i] += delta[j] * k[i]\n"),
    ("MAD",      "            // attn_out[j] = sum_i S[i][j] * q[i] = dot(row j of M, q)\n"),
    ("DOTQ",     "            attn_data += S_v * H; // advance to next token\n"),
]

# The snapshot mark goes after the whole K > 1 block so it fires every token,
# whether or not the slot was in range, and so it measures the memcpy itself.
SNAP_ANCHOR = """                    memcpy(curr_state_o, s_out, S_v * S_v * sizeof(float));
                }
            }
        }
"""
SNAP_NEW = """                    memcpy(curr_state_o, s_out, S_v * S_v * sizeof(float));
                }
            }
            { const uint64_t gdn_n = gdn_section_cycles::rd(); gdn_section_cycles::add(ith, gdn_section_cycles::SNAP, g_ts, gdn_n); g_ts = gdn_n; }
        }
"""

TOKENS_ANCHOR = "        for (int64_t t = 0; t < n_tokens; t++) {\n"
TOKENS_NEW = (TOKENS_ANCHOR +
              "            gdn_section_cycles::g_sec[ith < 0 || ith >= 64 ? 0 : ith]"
              "[gdn_section_cycles::TOKENS]++;\n")

INIT_ANCHOR = "        memcpy(s_out, s_in, S_v * S_v * sizeof(float));\n"
INIT_NEW = ("            uint64_t g_ts = gdn_section_cycles::rd();\n" + BEGIN + INIT_ANCHOR)

FN = "static void ggml_compute_forward_gated_delta_net_one_chunk(\n"

REPORT_ANCHOR = """        ggml_compute_forward_gated_delta_net_one_chunk(params, dst, ir0, ir1);
        current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
    }
}
"""

REPORT_NEW = """        ggml_compute_forward_gated_delta_net_one_chunk(params, dst, ir0, ir1);
        current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
    }
    ggml_barrier(params->threadpool);
    if (ith == 0) {
        gdn_section_cycles::report(nth);
    }
}
"""


def mark(sec):
    return ("            { const uint64_t gdn_n = gdn_section_cycles::rd(); "
            "gdn_section_cycles::add(ith, gdn_section_cycles::%s, g_ts, gdn_n); g_ts = gdn_n; }\n" % sec)


def main():
    src = open(OPS).read()

    if "--revert" in sys.argv:
        if BEGIN not in src:
            print("no instrumentation")
            return 0
        # Regions that embed BEGIN must be undone before BEGIN itself is
        # removed, or they no longer match and their marks are left behind.
        src = src.replace(INIT_NEW, INIT_ANCHOR, 1)
        src = src.replace(SNAP_NEW, SNAP_ANCHOR, 1)
        src = src.replace(TOKENS_NEW, TOKENS_ANCHOR, 1)
        src = src.replace(BEGIN, "", 1)
        src = src.replace(END, "", 1)
        src = src.replace(GLOBALS, "", 1)
        src = src.replace(REPORT_NEW, REPORT_ANCHOR, 1)
        for sec, _ in MARKS:
            src = src.replace(mark(sec), "", 1)
        open(OPS, "w").write(src)
        print("reverted")
        return 0

    if BEGIN in src:
        print("already applied")
        return 0
    for name, anchor in MARKS:
        if src.count(anchor) != 1:
            print("anchor %s count %d" % (name, src.count(anchor)))
            return 1
    for name, anchor in (("SNAP", SNAP_ANCHOR), ("TOKENS", TOKENS_ANCHOR), ("INIT", INIT_ANCHOR),
                         ("FN", FN), ("REPORT", REPORT_ANCHOR)):
        if src.count(anchor) != 1:
            print("anchor %s count %d" % (name, src.count(anchor)))
            return 1

    src = src.replace(FN, GLOBALS + FN, 1)
    src = src.replace(REPORT_ANCHOR, REPORT_NEW, 1)
    src = src.replace(INIT_ANCHOR, INIT_NEW, 1)
    src = src.replace(SNAP_ANCHOR, SNAP_NEW, 1)
    src = src.replace(TOKENS_ANCHOR, TOKENS_NEW, 1)

    for sec, anchor in MARKS:
        src = src.replace(anchor, mark(sec) + anchor, 1)

    # close the token-loop region
    src = src.replace(SNAP_NEW, SNAP_NEW + END, 1)

    open(OPS, "w").write(src)
    print("gdn section instrumentation added")
    return 0


sys.exit(main())
