#!/usr/bin/env python3
"""Fast path for the dim-1 pad that dominates a speculative decode round.

`ggml_compute_forward_pad_f32` is a scalar four-deep loop that parallelises over
`i1` only, and the delta-net state pad (`delta-net-base.cpp`, `ggml_pad(s_3d, 0,
K-1, 0, 0)`) has exactly one source row and K destination rows. So that pad runs
on one thread, one element per iteration with a bounds branch, and measures 9.6 ms
per call -- 41% of the whole speculative round (FINDINGS_V47 §18).

Padding on dim 1 alone is a row copy for the rows that come from the source and a
zero row for the rest, so a memcpy/memset per row with the rows spread over the
thread pool does the same work. Nothing is recomputed, so the output is identical
bit for bit, and the delta-net state pad is the case that gets fast.

Usage: patch_pad_fastpath.py [--revert]
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

ANCHOR = """    const int32_t rp3 = ggml_get_op_params_i32(dst, 7);

    // TODO: optimize
"""

FAST = """    const int32_t rp3 = ggml_get_op_params_i32(dst, 7);

    // Dim-1 padding only, with contiguous rows in both tensors: every
    // destination row is either a copy of one source row or a zero row. The
    // generic loop below splits over i1, so a pad that widens i1 from 1 to K
    // runs on one thread; this covers that shape with a row copy instead.
    // Copy and zero only, so the result is unchanged bit for bit.
    if constexpr (!circular_t) {
        if (lp0 == 0 && rp0 == 0 && lp2 == 0 && rp2 == 0 && lp3 == 0 && rp3 == 0 &&
            src0->nb[0] == (size_t) sizeof(float) && dst->nb[0] == (size_t) sizeof(float) &&
            src0->nb[1] == (size_t) ne00 * sizeof(float) &&
            dst->nb[1] == (size_t) ne0 * sizeof(float)) {
            const int64_t row_bytes = ne0 * (int64_t) sizeof(float);
            const int64_t nrows     = ne1 * ne2 * ne3;
            for (int64_t r = ith; r < nrows; r += nth) {
                char *        drow = (char *) dst_ptr + r * row_bytes;
                const int64_t i1   = r % ne1;
                if (i1 >= lp1 && i1 < ne1 - rp1) {
                    const int64_t i3   = r / (ne1 * ne2);
                    const int64_t i2   = (r / ne1) % ne2;
                    const char *  srow = (const char *) src0->data +
                                        i3 * nb03 + i2 * nb02 + (i1 - lp1) * nb01;
                    std::memcpy(drow, srow, row_bytes);
                } else {
                    std::memset(drow, 0, row_bytes);
                }
            }
            return;
        }
    }

    // TODO: optimize
"""

INCLUDE_ANCHOR = "#include <cmath>\n"
INCLUDE_LINE = "#include <cstring>\n"


def main():
    src = open(OPS).read()

    if "--revert" in sys.argv:
        if FAST not in src:
            print("no fast path")
            return 0
        src = src.replace(FAST, ANCHOR, 1)
        open(OPS, "w").write(src)
        print("fast path removed")
        return 0

    if FAST in src:
        print("already applied")
        return 0
    if src.count(ANCHOR) != 1:
        print("anchor count %d" % src.count(ANCHOR))
        return 1
    if "#include <cstring>" not in src:
        if src.count(INCLUDE_ANCHOR) != 1:
            print("include anchor count %d" % src.count(INCLUDE_ANCHOR))
            return 1
        src = src.replace(INCLUDE_ANCHOR, INCLUDE_ANCHOR + INCLUDE_LINE, 1)

    src = src.replace(ANCHOR, FAST, 1)
    open(OPS, "w").write(src)
    print("fast path added")
    return 0


sys.exit(main())
