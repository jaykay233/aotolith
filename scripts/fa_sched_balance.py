#!/usr/bin/env python3
"""Balance the attention q-tile schedule, which is currently shaped by row order.

`ggml_compute_forward_flash_attn_ext_tiled` costs more for later q rows: a tile at
row `iq1` loops over `iq1/Q_TILE + 1` KV tiles, so the last tile of a head does 17x
the work of the first. The scheduler in the caller slices the q rows into
`nth * 4 = 32` equal contiguous chunks of 4256 rows, which at `Q_TILE = 512` is about
8 q-tiles per chunk, and hands them out through `ggml_threadpool_chunk_add`.

Because `nr = neq1 * neq2 = 8511 * 16` and a chunk is 4256 rows, the chunks alternate
inside a head:

    chunk 0  rows 0..4255     q-tiles  0..8   ~44 KV-tile visits
    chunk 1  rows 4256..8510  q-tiles  8..16  ~117 KV-tile visits
    chunk 2  rows 8512..      head 1, q-tiles 0..8    ~44
    ...

so the chunk list is cheap, expensive, cheap, expensive, ... and the *last* chunk in
the list is an expensive one. Dynamic stealing cannot fix a tail that is handed out
last, so the run ends with some threads on a 117-visit chunk while the rest idle.

Two knobs, both bit-exact: which thread computes a q row cannot change that row's
output, because every tile accumulates its own rows independently.

    GGML_FA_LPT=1     hand out chunks in descending cost (reverse order), so the
                      expensive ones start first and the tail is cheap
    GGML_FA_CHUNKS=n  set chunks per thread (default 4); a larger n makes chunks
                      smaller and lets stealing balance the within-chunk variance

Usage: fa_sched_balance.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

OLD = """        // 4x chunks per thread
        int nth_scaled = nth * 4;
        int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
        int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

        if (nth == 1 || nchunk < nth || disable_chunking) {
            nchunk = nth;
        }

        if (ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }

        ggml_barrier(params->threadpool);

        const int64_t dr = (nr + nchunk - 1) / nchunk;
"""

NEW = """        // FA_SCHED_BALANCE_BEGIN (see fa_sched_balance.py)
        // Chunk order and granularity are measurement knobs; neither can change a
        // row's output, since every q tile accumulates its own rows independently.
        static const int  fa_chunk_mult = [] {
            const char * s = getenv("GGML_FA_CHUNKS");
            const int    v = s ? atoi(s) : 4;
            return v > 0 ? v : 4;
        }();
        static const bool fa_lpt = getenv("GGML_FA_LPT") != nullptr;

        int nth_scaled = nth * fa_chunk_mult;
        int64_t chunk_size = (nr + nth_scaled - 1) / nth_scaled;
        int64_t nchunk     = (nr + chunk_size - 1) / chunk_size;

        if (nth == 1 || nchunk < nth || disable_chunking) {
            nchunk = nth;
        }

        if (ith == 0) {
            ggml_threadpool_chunk_set(params->threadpool, nth);
        }

        ggml_barrier(params->threadpool);

        const int64_t dr = (nr + nchunk - 1) / nchunk;
        // FA_SCHED_BALANCE_END
"""

OLD2 = """        while (current_chunk < nchunk) {
            const int64_t ir0 = dr * current_chunk;
            const int64_t ir1 = MIN(ir0 + dr, nr);

            if (use_tiled) {
                ggml_compute_forward_flash_attn_ext_tiled(params, dst, ir0, ir1);"""

NEW2 = """        while (current_chunk < nchunk) {
            // Cost rises with the row index, so reverse the mapping when LPT is on:
            // these all run under GGML_FA_SCHED_BALANCE, a no-op when the knob is off.
            const int64_t ck  = fa_lpt ? (nchunk - 1 - current_chunk) : current_chunk;
            const int64_t ir0 = dr * ck;
            const int64_t ir1 = MIN(ir0 + dr, nr);

            if (use_tiled) {
                ggml_compute_forward_flash_attn_ext_tiled(params, dst, ir0, ir1);"""


def main():
    src = open(SRC).read()
    if "--revert" in sys.argv:
        for new, old in ((NEW, OLD), (NEW2, OLD2)):
            if new not in src:
                print("missing anchor:\n%s" % new[:70])
                return 1
        src = src.replace(NEW, OLD, 1)
        src = src.replace(NEW2, OLD2, 1)
        open(SRC, "w").write(src)
        print("sched balance removed")
        return 0

    if "FA_SCHED_BALANCE_BEGIN" in src:
        print("already applied")
        return 0
    if src.count(OLD) != 1 or src.count(OLD2) != 1:
        print("anchor counts %d / %d" % (src.count(OLD), src.count(OLD2)))
        return 1
    src = src.replace(OLD, NEW, 1)
    src = src.replace(OLD2, NEW2, 1)
    if "#include <cstdlib>" not in src:
        src = src.replace("#include <cstdint>\n", "#include <cstdint>\n#include <cstdlib>\n", 1)
    open(SRC, "w").write(src)
    print("sched balance applied")
    return 0


sys.exit(main())
