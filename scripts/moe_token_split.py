#!/usr/bin/env python3
"""Split MoE prefill work by token instead of by output column.

`forward_mul_mat_id`'s prefill path splits the thread pool across output columns:
`nth_es = 1`, `nth_n = nth`, so with 8 threads each `gemm_kernel` call covers
`ne01 / 8 = 64` of the expert's 512 output rows. Every thread then walks every
token assigned to the expert.

The column-block-outer experiment (moe_col_blk_outer.py) made this 33% slower and
in the process measured the fixed cost of a call: halving `ncols` from 64 to 32
and doubling the call count costs 1.33x, so `2(f + 32a) / (f + 64a) = 1.33` gives
`f = 32a`. At `ncols = 64` a call spends 32a of fixed cost against 64a of real
work - a third of the time. The engine has no per-call cost to amortise away by
batching rows either (§25's m4 only reached 1.16x), so the lever is `ncols`.

Splitting by token instead of by column raises `ncols` to the full `ne01 = 512`
for every call (fixed cost 32a / 544a = 6%) while keeping all threads on the same
expert, so its repacked weights stay shared in L2. That sharing is what the
earlier thread-split-by-expert falsification (33.1 -> 44.5 s) destroyed: eight
threads on eight different experts is a 4.7 MB working set.

Each output element is still a single dot product over K with the same operands,
so this is bit-exact; only the assignment of tokens to threads changes.

Usage: moe_token_split.py [--revert]
"""
import sys

IME = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

EDITS = [
    # 1. Column range -> full range when splitting by token.
    ("""                int64_t src0_cur_start = (ith_n * ne01) / nth_n;
                int64_t src0_cur_end   = MIN(((ith_n + 1) * ne01) / nth_n, ne01);
""",
     """                // Split tokens rather than columns when the pool is shared
                // with nobody else: every call then covers all ne01 rows and
                // the per-call fixed cost is amortised 8x better. See
                // moe_token_split.py.
                const bool token_split = (nth_es == 1);

                int64_t src0_cur_start = token_split ? 0 : (ith_n * ne01) / nth_n;
                int64_t src0_cur_end   = token_split ? ne01 : MIN(((ith_n + 1) * ne01) / nth_n, ne01);
"""),

    # 2. Token loop becomes strided.
    ("""                int ir1 = src1_cur_start;
""",
     """                const int64_t ir1_step = token_split ? nth_n : 1;
                int ir1 = src1_cur_start + (token_split ? ith_n : 0);
"""),

    # 3. The TCM chunked path assumes a contiguous token range.
    ("""                if (extra_tcm_buffer_size >= nbw1 && extra_tcm_buffer != nullptr) {""",
     """                if (extra_tcm_buffer_size >= nbw1 && extra_tcm_buffer != nullptr && !token_split) {"""),

    # 4. Plain per-token call.
    ("""                    for (; ir1 < src1_cur_end; ir1++) {
                        mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);
""",
     """                    for (; ir1 < src1_cur_end; ir1 += ir1_step) {
                        mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);
"""),
]

# 5. The m2 kernel batch loop also assumes contiguous tokens. It is nullptr for
#    the Q4_0 _hp path this build uses, but keep it coherent.
M2_OLD = "                    if (moe_gemm_kernel_m2 != nullptr) {"
M2_NEW = "                    if (moe_gemm_kernel_m2 != nullptr && !token_split) {"


def main():
    src = open(IME).read()
    if "--revert" in sys.argv:
        for old, new in EDITS:
            if new not in src:
                print("missing anchor for revert:\n%s" % new[:80])
                return 1
            src = src.replace(new, old, 1)
        src = src.replace(M2_NEW, M2_OLD)
        open(IME, "w").write(src)
        print("reverted")
        return 0

    for old, new in EDITS:
        if new in src:
            print("already applied")
            return 0
        if src.count(old) != 1:
            print("anchor count %d for:\n%s" % (src.count(old), old[:80]))
            return 1
        src = src.replace(old, new, 1)

    n = src.count("""                    if (moe_gemm_kernel_m2 != nullptr) {""")
    src = src.replace("""                    if (moe_gemm_kernel_m2 != nullptr) {""", M2_NEW)

    open(IME, "w").write(src)
    print("moe token-split applied (m2 guards: %d)" % n)
    return 0


sys.exit(main())
