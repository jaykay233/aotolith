#!/usr/bin/env python3
"""Quantise the routed activation once instead of once per expert slot.

`forward_mul_mat_id` quantises the A operand on every call:

    for ii in [0, ne12 * ne11):
        i12 = ii / ne11;  i11 = ii % ne11;
        quantize_a_row_i8(..., src1->data + i12 * nb12 + i11 * nb11,
                          ..., quant_a_buffer + i12 * nbw2 + i11 * nbw1);

`ne11` is `n_expert_used` (8) and `ne12` is the token count, so at 10k this is
68,088 rows of 2048 f32 widened to i8: 8 KB read plus 2 KB written per row, about
700 MB per call, six calls per layer, which is on the order of 18 s of the 68 s
`MUL_MAT_ID` total.

When llama.cpp fills `src1` by broadcasting the token activations across the expert
slots it sets the stride of that dimension to zero, so `i11 * nb11` is zero for every
slot and all `ne11` quantisations of a token are byte-identical. The redundancy is
pure waste.

The guard is `ne11 > 1 && nb11 == 0`, evaluated at runtime: when the slices are
genuinely distinct the old path runs unchanged, so this cannot alter any output.
When the guard holds, slot 0 is quantised and every read uses slot 0, which is the
same bytes the per-slot buffers would have held.

Usage: mmid_a_broadcast.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

OLD_Q = """        if (ne11 == 1) {
            for (int64_t ii = ith; ii < ne12 * a_k_blks; ii += nth) {
                int64_t i12       = ii / a_k_blks;
                int64_t ak_blk_id = ii % a_k_blks;
                quantize_a_row_i8(a_blk_len, (float *) ((char *) src1->data + i12 * nb12) + ak_blk_id * a_blk_len,
                                  a_blk_len, quant_a_buffer + i12 * nbw2 + ak_blk_id * block_stride_a);
            }
        } else {
            for (int64_t ii = ith; ii < ne12 * ne11; ii += nth) {
                int64_t i12 = ii / ne11;
                int64_t i11 = ii % ne11;
                quantize_a_row_i8(a_blk_len, (float *) ((char *) src1->data + i12 * nb12 + i11 * nb11), ne10,
                                  quant_a_buffer + i12 * nbw2 + i11 * nbw1);
            }
        }
"""

NEW_Q = """        // MMID_A_BROADCAST_BEGIN (see mmid_a_broadcast.py)
        // With a zero stride on the expert-slot dimension, every slot holds the same
        // bytes, so one quantisation serves all of them: the read offset of the slot
        // dimension stays `i11 * nbw1` exactly when the slices are distinct.
        const bool a_broadcast = (ne11 > 1 && nb11 == 0);

        if (a_broadcast && getenv("MMID_A_DEBUG") != nullptr) {
            static bool reported = false;
            if (!reported) {
                reported = true;
                fprintf(stderr, "MMID_A_BROADCAST ne11=%d nb11=%zu ne12=%zu nbw1=%zu\\n", (int) ne11,
                        (size_t) nb11, (size_t) ne12, nbw1);
            }
        }

        if (ne11 == 1) {
            for (int64_t ii = ith; ii < ne12 * a_k_blks; ii += nth) {
                int64_t i12       = ii / a_k_blks;
                int64_t ak_blk_id = ii % a_k_blks;
                quantize_a_row_i8(a_blk_len, (float *) ((char *) src1->data + i12 * nb12) + ak_blk_id * a_blk_len,
                                  a_blk_len, quant_a_buffer + i12 * nbw2 + ak_blk_id * block_stride_a);
            }
        } else if (a_broadcast) {
            for (int64_t i12 = ith; i12 < ne12; i12 += nth) {
                quantize_a_row_i8(a_blk_len, (float *) ((char *) src1->data + i12 * nb12), ne10,
                                  quant_a_buffer + i12 * nbw2);
            }
        } else {
            for (int64_t ii = ith; ii < ne12 * ne11; ii += nth) {
                int64_t i12 = ii / ne11;
                int64_t i11 = ii % ne11;
                quantize_a_row_i8(a_blk_len, (float *) ((char *) src1->data + i12 * nb12 + i11 * nb11), ne10,
                                  quant_a_buffer + i12 * nbw2 + i11 * nbw1);
            }
        }
        // MMID_A_BROADCAST_END
"""

# The three read sites all spell the same address expression.
OLD_R = "(i11 * nbw1 + i12 * nbw2)"
NEW_R = "(int64_t) ((a_broadcast ? 0 : i11 * nbw1) + i12 * nbw2)"


def main():
    src = open(SRC).read()
    if "--revert" in sys.argv:
        if "MMID_A_BROADCAST_BEGIN" not in src:
            print("not applied")
            return 0
        src = src.replace(NEW_Q, OLD_Q, 1)
        src = src.replace(NEW_R, OLD_R)
        open(SRC, "w").write(src)
        print("mmid a-broadcast removed")
        return 0

    if "MMID_A_BROADCAST_BEGIN" in src:
        print("already applied")
        return 0
    if src.count(OLD_Q) != 1:
        print("quant anchor count %d" % src.count(OLD_Q))
        return 1
    n = src.count(OLD_R)
    print("read sites: %d" % n)
    if n != 4:
        print("unexpected read-site count, aborting")
        return 1
    src = src.replace(OLD_Q, NEW_Q, 1)
    src = src.replace(OLD_R, NEW_R)
    open(SRC, "w").write(src)
    print("mmid a-broadcast applied")
    return 0


sys.exit(main())
