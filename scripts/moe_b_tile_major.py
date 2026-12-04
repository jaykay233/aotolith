#!/usr/bin/env python3
"""Make MUL_MAT_ID B-tile-major so one B tile is reused across every row.

With TCM disabled (mandatory, section 19.1) and INTER_SIZE = 256, the MoE path in
`forward_mul_mat_id` installs no m2 kernel, so every row of every expert runs its
own `gemm_kernel(..., count_m = 1, ...)` call. The row loop is outer and the B
n-tiles are inner, so each row streams the entire expert slice: at 4k there are
~61 rows per expert, so those weights are read 61 times.

A single B n-tile is `NB_COLS * row_stride_b` bytes. For Q4_0 with INTER_SIZE 256
and NB_COLS 32 that is 32 x 1152 = 36 KB, which fits in the 64 KB L1. Swapping the
loops keeps one tile hot across all the rows that use it, so each 36 KB tile is
fetched once per expert instead of once per row.

The per-tile byte stride is `NB_COLS * row_stride_b`. That follows from the layout
already used for addressing: `src0_cur` starts at `src0_cur_start * row_stride_b`,
so `row_stride_b` is bytes per column, and the m1 kernel's own tile stride
(`k_blks * b_superblk_stride`) is the same quantity for NB_COLS columns.

No arithmetic changes: same quantized A rows, same kernel, same per-row calls, so
the output is bit-identical. Only the order of the calls changes.

The m2 loop above this one is left alone. It is skipped when the m2 kernel is
null, and when it does run it consumes pairs up to `src1_cur_end - 1`, which is
exactly where this loop starts.

Usage: moe_b_tile_major.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

OLD = """                    for (; ir1 < src1_cur_end; ir1++) {
                        mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);

                        const int id = row_mapping.i1;  // selected expert index

                        const int64_t i11 = id % ne11;
                        const int64_t i12 = row_mapping.i2;  // row index in src1

                        const int64_t i1 = id;               // selected expert index
                        const int64_t i2 = i12;              // row

                        auto * src1_col = quant_a_buffer + (i11 * nbw1 + i12 * nbw2);

                        gemm_kernel(b_blk_len, src1_col, src0_cur, b_col_zp,
                                    (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + src0_cur_start, 1,
                                    src0_cur_end - src0_cur_start, b_k_blks, ne01);
                    }
"""

NEW = """                    // B-tile-major: fetch one NB_COLS-wide B tile, use it for every
                    // row of this expert, then move on. Row-major re-read the whole
                    // expert slice once per row, which at 4k is ~61 times.
                    const int64_t n_cols_cur = src0_cur_end - src0_cur_start;
                    for (int64_t ni_t = 0; ni_t < n_cols_cur; ni_t += NB_COLS) {
                        const int64_t   nb_real_t = std::min<int64_t>(NB_COLS, n_cols_cur - ni_t);
                        const uint8_t * b_tile    = src0_cur + ni_t * row_stride_b;
                        const uint8_t * b_tile_zp = block_type_has_zp<BLOC_TYPE>() ? b_tile : nullptr;

                        for (int64_t ir2 = ir1; ir2 < src1_cur_end; ir2++) {
                            mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir2);

                            const int id = row_mapping.i1;  // selected expert index

                            const int64_t i11 = id % ne11;
                            const int64_t i12 = row_mapping.i2;  // row index in src1

                            const int64_t i1 = id;               // selected expert index
                            const int64_t i2 = i12;              // row

                            auto * src1_col = quant_a_buffer + (i11 * nbw1 + i12 * nbw2);

                            gemm_kernel(b_blk_len, src1_col, b_tile, b_tile_zp,
                                        (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) +
                                            src0_cur_start + ni_t,
                                        1, nb_real_t, b_k_blks, ne01);
                        }
                    }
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
    print("moe B tile major applied")
    return 0


sys.exit(main())
