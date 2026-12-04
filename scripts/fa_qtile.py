#!/usr/bin/env python3
"""Set the flash-attention query tile size.

Section 28 measured the tiled attention at 10k: `k_repack` is 34.1% of it and
`qk_gemm` 30.0%. The repack transposes a 256-wide K tile for the GEMM's `B[K x N]`
requirement, and the loop nest is q-tile outer / kv-tile inner, so for one kv tile
the same K is transposed once per q tile. At 8511 tokens that is 133 times.

Raising `GGML_FA_TILE_Q` amortises one transposed K tile over more query rows:
2x fewer transposes at 128, 4x at 256. What it costs is causal granularity - a
taller q tile reaches further into the KV range, so it evaluates some tiles that
are entirely masked. At 8511 tokens that is +2.3% MAC at 128 and +6.8% at 256 on
the two GEMMs.

The change is a tile size, so every query row still softmaxes over the same KV
tiles in the same order; only how many rows share a pass over K changes. Output is
expected to be bit-identical, which the standard prompt checks.

Usage: fa_qtile.py <64|128|256>
"""
import re
import sys

HDR = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/common.h"


def main():
    if len(sys.argv) != 2:
        print("usage: fa_qtile.py <64|128|256>")
        return 2
    want = int(sys.argv[1])
    if want not in (64, 128, 256, 512):
        print("tile must be 64, 128, 256 or 512")
        return 2

    src = open(HDR).read()
    new, n = re.subn(r"^#define GGML_FA_TILE_Q\s+\d+$", "#define GGML_FA_TILE_Q  %d" % want, src, flags=re.M)
    if n != 1:
        print("expected one GGML_FA_TILE_Q define, found %d" % n)
        return 1
    open(HDR, "w").write(new)
    print("GGML_FA_TILE_Q = %d" % want)
    return 0


sys.exit(main())
