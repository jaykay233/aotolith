#!/usr/bin/env python3
"""Block the conv-state concat transpose, which is 14.3% of 10k prefill.

The 10k profile shows `CONCAT` at 53.76 s over 60 calls. That is not the ops.cpp
concat: for F32 the spacemit backend takes `CONCAT` in `ime.cpp` and dispatches to
`spacemit_kernels::rvv::forward_concat<int32_t>` in `spacemit/rvv_kernels.cpp`, so
`ggml_compute_forward_concat_f32` and its row-copy fast path never run for this
model. (Probing ops.cpp measured nothing, which is how this was found.)

The shape is a transpose. `build_conv_state` in `models/delta-net-base.cpp` does

    conv_states = reshape(conv_state, conv_kernel-1, conv_channels, n_seqs);
    qkv_mixed   = transpose(qkv_mixed);            // [n_tokens, conv_channels]
    conv_input  = concat(conv_states, qkv_mixed, 0);

so `dst` is token-major - element (t, c) at `t*nb0 + c*nb1` with `nb0 = 4` - while
`src1` arrives transposed, element (t, c) at `t*nb10 + c*nb11` with `nb10 = channels*4`
and `nb11 = 4`. The two contiguous axes are opposite, so the generic loop reads and
writes four bytes out of a fresh cache line in both directions:

    dst contiguous axis = tokens    (fixed channel, stride nb0 = 4)
    src1 contiguous axis = channels (fixed token, stride nb11 = 4)

34.9M elements x 2 lines x 64 B x 60 calls is ~268 GB of line traffic for ~17 GB of
payload, which is the 53.76 s.

The fix is the blocked transpose already used twice in this tree (`SSM_CONV`, the
attention K pack): gather `BC` channels per token into an 8 KB L1 scratch with
contiguous reads, then write `BT` tokens per channel with contiguous stores. The
values copied are identical and land at identical addresses, so this is bit-exact.

Usage: concat_transpose_block.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp"

ANCHOR = """    int64_t o[4] = { 0, 0, 0, 0 };
    o[dim]       = src0->ne[dim];
    const float * x;

    for (int64_t i = ir0; i < ir1; ++i) {"""

FAST = """    // CONCAT_TRANSPOSE_BLOCK_BEGIN (see concat_transpose_block.py)
    // The conv-state concat is a transpose: `dst` is token-major (nb0 = 4) and `src1`
    // arrives transposed (nb11 = 4, nb10 = channels stride), so the generic loop below
    // touches a fresh cache line for every 4 bytes in both directions. Block it through
    // an L1 scratch so each side reads and writes whole lines. Values and destination
    // addresses are unchanged, so the output is bit-identical.
    if (nb0 == sizeof(float) && nb00 == sizeof(float) && nb11 == sizeof(float) &&
        nb10 != sizeof(float) && ne02 == 1 && ne03 == 1 && ne2 == 1 && ne3 == 1 && ne01 == ne1) {
        const int64_t P = ne00;  // prefix columns taken from src0
        const int64_t NT = ne10; // tokens carried by src1
        const int64_t C = ne1;   // channels

        // Prefix: `P` columns per channel, tiny (conv_kernel - 1).
        for (int64_t c = ith; c < C; c += nth) {
            for (int64_t t = 0; t < P; ++t) {
                *(float *) ((char *) dst->data + t * nb0 + c * nb1) =
                    *(const float *) ((const char *) src0->data + t * nb00 + c * nb01);
            }
        }

        constexpr int64_t BT = 64;  // tokens per tile
        constexpr int64_t BC = 32;  // channels per tile
        float scratch[BT * BC];

        const int64_t ntb = (NT + BT - 1) / BT;
        const int64_t ncb = (C + BC - 1) / BC;

        for (int64_t tile = ith; tile < ntb * ncb; tile += nth) {
            const int64_t tb = tile % ntb;
            const int64_t cb = tile / ntb;

            const int64_t t0 = tb * BT;
            const int64_t t1 = MIN(t0 + BT, NT);
            const int64_t c0 = cb * BC;
            const int64_t c1 = MIN(c0 + BC, C);
            const int64_t nc = c1 - c0;

            // Gather: contiguous channels per token out of src1.
            for (int64_t t = t0; t < t1; ++t) {
                memcpy(scratch + (t - t0) * BC,
                       (const char *) src1->data + t * nb10 + c0 * nb11,
                       (size_t) nc * sizeof(float));
            }

            // Scatter: contiguous tokens per channel into dst, reading L1.
            for (int64_t c = c0; c < c1; ++c) {
                char *        d = (char *) dst->data + c * nb1 + (P + t0) * nb0;
                const float * s = scratch + (c - c0);
                for (int64_t t = t0; t < t1; ++t) {
                    *(float *) (d + (t - t0) * nb0) = s[(t - t0) * BC];
                }
            }
        }
        return;
    }
    // CONCAT_TRANSPOSE_BLOCK_END

    int64_t o[4] = { 0, 0, 0, 0 };
    o[dim]       = src0->ne[dim];
    const float * x;

    for (int64_t i = ir0; i < ir1; ++i) {"""


def main():
    src = open(SRC).read()
    if "--revert" in sys.argv:
        if FAST not in src:
            print("fast path not present")
            return 0
        src = src.replace(FAST, ANCHOR, 1)
        open(SRC, "w").write(src)
        print("concat transpose block removed")
        return 0

    if "CONCAT_TRANSPOSE_BLOCK_BEGIN" in src:
        print("already applied")
        return 0
    if src.count(ANCHOR) != 1:
        print("anchor count %d" % src.count(ANCHOR))
        return 1
    src = src.replace(ANCHOR, FAST, 1)
    open(SRC, "w").write(src)
    print("concat transpose block applied")
    return 0


sys.exit(main())
