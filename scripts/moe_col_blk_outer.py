#!/usr/bin/env python3
"""Interchange the MoE prefill loops so the B panel is read once per column block.

`forward_mul_mat_id` processes one token per `gemm_kernel` call in the prefill
path (`ime.cpp`, the non-TCM `else` branch):

    for (token ...) {
        gemm_kernel(k, a_token, src0_cur, ..., 1, ncols, ...);
    }

`src0_cur` is the thread's column range: `ne01 / nth` = 64 output rows at 8
threads, i.e. 2 blocks of the engine's `NB_COLS = 32`. Each call reads that whole
range from L2 again, so for one expert the same 73.7 KB panel is walked once per
assigned token - 266 times at 10k with 8 experts per token over 256 experts.

`moe_gemm_kernel_m2` would batch this, but it is only installed for
`INTER_SIZE != 256`; the Q4_0 `_hp` path that this build uses takes the
per-token `gemm_kernel` branch. §25's m4 attempt batched four *rows* instead and
paid for it with a shared 4-row quantisation scale, which broke bit-exactness.

This does the cheap thing first: swap the two loops so a 32-row column block (36.9
KB) is loaded once and then applied to every assigned token before moving on.
Same dot products, same destination addresses, same order within each output
element - so it is bit-exact by construction. The only thing that changes is how
often a panel is pulled back in from L2/L1.

Usage: moe_col_blk_outer.py [--revert]
"""
import sys

IME = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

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

NEW = """                    // Column block outermost so the 32-row B panel stays hot
                    // across every token assigned to this expert; see
                    // moe_col_blk_outer.py. Same dot products, same addresses.
                    for (int64_t cblk = src0_cur_start; cblk < src0_cur_end; cblk += NB_COLS) {
                        const int64_t ncols_blk = MIN((int64_t) NB_COLS, src0_cur_end - cblk);
                        const size_t  cblk_off  = (size_t) (cblk - src0_cur_start);

                        const uint8_t * b_blk = src0_cur + cblk_off * row_stride_b;
                        const uint8_t * b_blk_zp = block_type_has_zp<BLOC_TYPE>() ? b_blk : nullptr;

                        for (int64_t ir2 = src1_cur_start; ir2 < src1_cur_end; ir2++) {
                            mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir2);

                            const int id = row_mapping.i1;  // selected expert index

                            const int64_t i11 = id % ne11;
                            const int64_t i12 = row_mapping.i2;  // row index in src1

                            const int64_t i1 = id;               // selected expert index
                            const int64_t i2 = i12;              // row

                            auto * src1_col = quant_a_buffer + (i11 * nbw1 + i12 * nbw2);

                            gemm_kernel(b_blk_len, src1_col, b_blk, b_blk_zp,
                                        (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + cblk, 1,
                                        ncols_blk, b_k_blks, ne01);
                        }
                    }
"""


def main():
    src = open(IME).read()
    if "--revert" in sys.argv:
        if NEW in src:
            src = src.replace(NEW, OLD, 1)
            open(IME, "w").write(src)
            print("reverted")
        else:
            print("not applied")
        return 0

    if NEW in src:
        print("already applied")
        return 0
    if src.count(OLD) != 1:
        print("anchor count %d" % src.count(OLD))
        return 1
    src = src.replace(OLD, NEW, 1)
    open(IME, "w").write(src)
    print("moe column-block-outer applied")
    return 0


sys.exit(main())
