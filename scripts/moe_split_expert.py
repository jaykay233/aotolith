#!/usr/bin/env python3
"""Split MUL_MAT_ID threads by expert instead of by column block.

Section counters put the m4 MoE path at 257 s of thread time for 33.1 s of wall
time: gemm 51.3%, quant 30.2%, gather 14.8%, scatter 3.7%. The call counts show
no duplicated work in the row direction (37,562,880 row-instances is exactly
4889 tokens x 8 experts x 40 layers x 3 matmuls x 8 threads), so the row loop is
already minimal.

What the current split does get wrong is the shape of each call. With
`nth_es = 1, nth_n = nth`, every thread owns a 64-column slice of all experts, so
each engine call is M4 x N64 x K2048 and the N dimension it can use is 512/8 = 64.
Splitting by expert instead (`nth_es = nth, nth_n = 1`) gives each thread a whole
512-column expert slice: same total weight bytes, same number of rows, but each
call covers the full N, so the B tile loaded per eight rows of work is reused
across all 512 columns instead of 64.

This changes the partition only. Every row of every expert is still computed by
exactly one thread with the same kernel, so the output is bit-identical.

Measured before/after at 4k: see FINDINGS_V47.md section 25.

Usage: moe_split_expert.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

OLD = """        int nth_es = 1;
        int nth_n  = nth;
"""
NEW = """        int nth_es = nth;
        int nth_n  = 1;
"""


def main():
    src = open(SRC).read()

    if "--revert" in sys.argv:
        if NEW not in src:
            print("not applied")
            return 0
        src = src.replace(NEW, OLD, 1)
        open(SRC, "w").write(src)
        print("reverted")
        return 0

    if NEW in src:
        print("already applied")
        return 0
    if src.count(OLD) != 1:
        print("anchor count %d" % src.count(OLD))
        return 1

    src = src.replace(OLD, NEW, 1)
    open(SRC, "w").write(src)
    print("moe split by expert applied")
    return 0


sys.exit(main())
