#!/usr/bin/env python3
"""Keep the tiled flash-attention dispatch threshold at 64 rows.

Raising `GGML_FA_TILE_Q` to 256 for the repack amortisation (section 28) also
raised the threshold that decides whether the tiled path runs at all, because the
dispatch test was `neq1 >= Q_TILE_SZ`. That would push every batch of 64-255 rows
onto the generic non-tiled path, which is a silent regression for small prefill
chunks - the 4k and 10k numbers would not show it, since those chunks are 4096 and
8511 rows.

The tiled kernel already clamps its work per pass with
`tile_rows = MIN(Q_TILE_SZ, ...)`, so it runs correctly for any row count. Only the
dispatch threshold needs to stay at the value it had.

Usage: fa_dispatch_min.py [--revert]
"""
import sys

HDR = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/common.h"
OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

HDR_OLD = "#define GGML_FA_TILE_Q  256\n"
HDR_NEW = """#define GGML_FA_TILE_Q  256
// Rows needed to take the tiled path at all. Independent of the tile height: the
// kernel clamps to the real row count, and the tile height is chosen for the K
// repack amortisation, not for this decision.
#define GGML_FA_TILE_Q_MIN 64
"""

OPS_OLD = """                                k->type == v->type &&
                                neq1 >= Q_TILE_SZ);"""
OPS_NEW = """                                k->type == v->type &&
                                neq1 >= GGML_FA_TILE_Q_MIN);"""


def main():
    hdr = open(HDR).read()
    ops = open(OPS).read()

    if "--revert" in sys.argv:
        if HDR_NEW in hdr:
            hdr = hdr.replace(HDR_NEW, HDR_OLD, 1)
            open(HDR, "w").write(hdr)
        if OPS_NEW in ops:
            ops = ops.replace(OPS_NEW, OPS_OLD, 1)
            open(OPS, "w").write(ops)
        print("reverted")
        return 0

    if HDR_NEW in hdr and OPS_NEW in ops:
        print("already applied")
        return 0
    if HDR_OLD not in hdr:
        print("header anchor missing: set Q_TILE to 256 first")
        return 1
    if ops.count(OPS_OLD) != 1:
        print("ops anchor count %d" % ops.count(OPS_OLD))
        return 1

    hdr = hdr.replace(HDR_OLD, HDR_NEW, 1)
    ops = ops.replace(OPS_OLD, OPS_NEW, 1)
    open(HDR, "w").write(hdr)
    open(OPS, "w").write(ops)
    print("dispatch threshold pinned at 64")
    return 0


sys.exit(main())
