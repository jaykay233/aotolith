#!/usr/bin/env python3
"""Temporary cycle accounting for the tiled flash-attention loop.

The tiled path measures 2.17 GMAC/s at 10k context while its `simd_gemm` is a
respectable RVV m4 kernel, so the time must be in the code around the two GEMMs:
the per-q-tile K transpose repack, the V pack, the mask conversion (including
the tiles that are then skipped for being fully masked) and the softmax. This
inserts rdcycle marks at each boundary and prints totals at the end of the op.

Marks advance a local `fa_ts`, so they compose: a section that is measured in
two pieces (the mask block has an early `continue` for skipped tiles) still
sums correctly.

Diagnostic only. Run with GGML_FA_SECTIONS=1.

Usage: fa_sections.py [--revert]
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

BEGIN = "            // FA_SECTIONS_BEGIN\n"
END = "            // FA_SECTIONS_END\n"

GLOBALS = """#include <cstdio>
#include <cstdlib>
#include <ctime>

namespace fa_section_cycles {
// One row per thread, one column per section. Each thread only writes its own
// row, so there are no races; thread 0 sums the rows when it prints.
//   0 mask, 1 K repack, 2 QK gemm, 3 softmax, 4 V repack, 5 PV gemm, 6 tiles
enum { MASK, KREPACK, QKGEMM, SOFTMAX, VREPACK, PVGEMM, TILES, NSEC };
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
    if (!getenv("GGML_FA_SECTIONS")) {
        return;
    }
    uint64_t t[NSEC] = {0};
    for (int th = 0; th < nth && th < 64; ++th) {
        for (int s = 0; s < NSEC; ++s) {
            t[s] += g_sec[th][s];
        }
    }
    const uint64_t tot = t[MASK] + t[KREPACK] + t[QKGEMM] + t[SOFTMAX] + t[VREPACK] + t[PVGEMM];
    if (tot == 0) {
        return;
    }
    static const char * names[NSEC] = {"mask", "k_repack", "qk_gemm", "softmax", "v_repack", "pv_gemm"};
    fprintf(stderr, "FA_SECTIONS total=%.3fs tiles=%llu\\n", (double) tot / 1e9,
            (unsigned long long) t[TILES]);
    for (int s = 0; s < NSEC - 1; ++s) {
        fprintf(stderr, "FA_SECTIONS   %-9s %8.3fs %5.1f%%  %8.0f cyc/tile\\n", names[s],
                (double) t[s] / 1e9, 100.0 * (double) t[s] / (double) tot,
                t[TILES] ? (double) t[s] / (double) t[TILES] : 0.0);
    }
}
} // namespace fa_section_cycles

"""

# section name -> (anchor that ends the section)
MARKS = [
    ("MASK",     "                if (can_skip) {\n"),
    ("MASK",     "            // Pack K tile transposed: K_f32[dk][kv] so KV_TILE is contiguous (SIMD dim)\n"),
    ("KREPACK",  "            memset(KQ, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(float));\n"),
    ("QKGEMM",   "            bool skip[Q_TILE_SZ] = {};\n"),
    ("SOFTMAX",  "            // V accumulation: VKQ32 += softmax(KQ) * V\n"),
    ("VREPACK",  "            simd_gemm(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);\n"),
]

PV_LINE = "            simd_gemm(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);\n"
LOOP_START = "        for (int64_t ic = 0; ic < nek1; ic += KV_TILE_SZ) {\n"
FN = "static void ggml_compute_forward_flash_attn_ext_tiled(\n"

REPORT_ANCHOR = """            current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
        }
    }
}

void ggml_compute_forward_flash_attn_ext(
"""

REPORT_NEW = """            current_chunk = ggml_threadpool_chunk_add(params->threadpool, 1);
        }
        ggml_barrier(params->threadpool);
        if (ith == 0) {
            fa_section_cycles::report(nth);
        }
    }
}

void ggml_compute_forward_flash_attn_ext(
"""


def mark(sec):
    return ("            { const uint64_t fa_n = fa_section_cycles::rd(); "
            "fa_section_cycles::add(ith, fa_section_cycles::%s, fa_ts, fa_n); fa_ts = fa_n; }\n" % sec)


def main():
    src = open(OPS).read()

    if "--revert" in sys.argv:
        if BEGIN not in src:
            print("no instrumentation")
            return 0
        src = src.replace(BEGIN, "", 1)
        src = src.replace(END, "", 1)
        src = src.replace(GLOBALS, "", 1)
        src = src.replace(REPORT_NEW, REPORT_ANCHOR, 1)
        src = src.replace("            uint64_t fa_ts = fa_section_cycles::rd();\n", "", 1)
        src = src.replace("            { const uint64_t fa_n = fa_section_cycles::rd(); "
                          "fa_section_cycles::add(ith, fa_section_cycles::TILES, 0, 1); }\n", "", 1)
        for sec, _ in MARKS:
            src = src.replace(mark(sec), "", 1)
        src = src.replace(mark("PVGEMM"), "", 1)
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
    if src.count(LOOP_START) != 1 or src.count(FN) != 1 or src.count(REPORT_ANCHOR) != 1:
        print("structural anchor count wrong")
        return 1

    src = src.replace(FN, GLOBALS + FN, 1)
    src = src.replace(REPORT_ANCHOR, REPORT_NEW, 1)

    src = src.replace(LOOP_START,
                      LOOP_START +
                      "            { const uint64_t fa_n = fa_section_cycles::rd(); "
                      "fa_section_cycles::add(ith, fa_section_cycles::TILES, 0, 1); }\n"
                      "            uint64_t fa_ts = fa_section_cycles::rd();\n" + BEGIN, 1)

    for sec, anchor in MARKS:
        src = src.replace(anchor, mark(sec) + anchor, 1)

    # close the last section and the marker region
    src = src.replace(PV_LINE, PV_LINE + mark("PVGEMM") + END, 1)

    open(OPS, "w").write(src)
    print("fa section instrumentation added")
    return 0


sys.exit(main())
