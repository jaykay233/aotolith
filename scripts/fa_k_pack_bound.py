#!/usr/bin/env python3
"""Raise the K-pack helper's tile bound so `GGML_FA_TILE_KV` can exceed 64.

`fa_k_pack_transposed` gathers a `kv_tile`-row slice of K through a stack scratch sized
`64 * BLK_D` and asserts `kv_tile <= 64`, which was enough while the tile was fixed at 64.
Larger KV tiles are worth measuring because the PV GEMM re-reads and rewrites the whole
`Q_TILE x DV` accumulator (`VKQ32`, 512 KB at `Q_TILE = 512`, `DV = 256`) on *every* KV
tile, and the softmax rescale sweeps the same buffer whenever the running max grows. Both
costs are per tile, so doubling the tile height halves them.

Only the scratch bound and the assert change; the gather and scatter loops already take
the tile height as an argument and are correct for any value.

Usage: fa_k_pack_bound.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ssm_conv_rvv.cpp"

OLD = """    constexpr int BLK_D = 32;
    float scratch[64 * BLK_D];  // kv_tile <= kv_tile_sz <= 64, enforced by the caller

    GGML_ASSERT(kv_tile <= 64 && kv_tile_sz >= kv_tile);"""

NEW = """    constexpr int BLK_D = 32;
    float scratch[128 * BLK_D];  // kv_tile <= kv_tile_sz <= 128, enforced by the caller

    GGML_ASSERT(kv_tile <= 128 && kv_tile_sz >= kv_tile);"""


def main():
    src = open(SRC).read()
    if "--revert" in sys.argv:
        if src.count(NEW) != 1:
            print("new form count %d" % src.count(NEW))
            return 1
        open(SRC, "w").write(src.replace(NEW, OLD, 1))
        print("k-pack bound restored to 64")
        return 0

    if src.count(NEW) == 1:
        print("already applied")
        return 0
    if src.count(OLD) != 1:
        print("anchor count %d" % src.count(OLD))
        return 1
    open(SRC, "w").write(src.replace(OLD, NEW, 1))
    print("k-pack bound raised to 128")
    return 0


sys.exit(main())
