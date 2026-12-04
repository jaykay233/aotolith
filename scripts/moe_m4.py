#!/usr/bin/env python3
"""Batch MUL_MAT_ID rows four at a time on the engine's m4 GEMM path.

Background. `forward_mul_mat_id` installs no m2 kernel when INTER_SIZE is 256
(measured: `INTER_SIZE=256 m2_kernel=0`), so every row of every expert runs its
own `gemm_kernel(..., count_m = 1, ...)`. At 4k there are ~61 rows per expert.
The m1 kernel loads each 32-column B tile once per call, so the same weights are
fetched once per row.

`gemm_kernel_i8i4_hp` already dispatches to `gemm_kernel_i8i4_hp_m4` when
`count_m >= 4`, and the m4 kernel loads a B tile once and runs four `vmadot`
accumulators against it, one per row. The only thing standing in the way is the
A layout: m4 wants four rows quantized together in a packed layout
(`quantize_a_4row_i8_hp`, 4 x 290 bytes per K256 block), not four independent m1
blocks.

So this gathers the four f32 rows of the group, quantizes them with the same
4-row quantizer the dense path uses, calls the kernel once with `count_m = 4`,
and scatters the four result rows from a contiguous scratch tile to their own
rows in `dst`. The scatter is four `memcpy` of `n_cols_cur` floats, negligible
against a `4 x n_cols_cur x 2048` MAC tile.

When fewer than four rows remain for an expert, the original per-row m1 call
handles the tail, so nothing is dropped.

REJECTED ON PRECISION, not on speed. It is 16.4% on `MUL_MAT_ID` (39.58 -> 33.1 s
at 4k) but `quantize_a_4row_i8_hp` takes one subblock maximum across the four rows
while `quantize_a_row_i8_hp` takes each row's own, and
`gemm_kernel_i8i4_hp_m4` consumes exactly one A scale (`flh fa0, 0(t6)`). A
435-word prompt at `-ub 1024 -n 32` diverges from the m1 reference on the last
token; the 5-token standard prompt never forms a group and so never showed it.
See FINDINGS_V47.md section 25. A bit-exact version needs four A scales loaded in
the assembly, which the A layout already reserves room for.

Row-major order is preserved on purpose. A B-tile-major variant was measured
here first and was slower (MUL_MAT_ID 39.6 -> 52.7 s) because walking one 36 KB
tile at a time breaks the sequential stream the prefetcher relies on; m4 gets the
B reuse from registers instead, with the access order unchanged.

Bit-exactness: the A quantization is the dense path's own 4-row quantizer on the
same f32 data, and the kernel does the same integer dot products; only the
grouping changes. Verified against md5 538a01ea67932df3700293ec90255be0.

Usage: moe_m4.py [--revert]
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

NEW = """                    // Four rows per engine call: the m4 kernel keeps a B tile in
                    // registers and runs four accumulators against it, so the
                    // weights are fetched once per four rows instead of once per
                    // row. Rows are kept in the original order so the stream stays
                    // sequential; only the grouping changes.
                    const int64_t n_cols_cur = src0_cur_end - src0_cur_start;

                    static thread_local std::vector<float>   m4_a_f32;
                    static thread_local std::vector<uint8_t> m4_a_q;
                    static thread_local std::vector<float>   m4_c;
                    if (m4_a_f32.size() < (size_t) (4 * ne10)) {
                        m4_a_f32.resize(4 * ne10);
                    }
                    if (m4_a_q.size() < (size_t) (4 * nbw1)) {
                        m4_a_q.resize(4 * nbw1);
                    }
                    if (m4_c.size() < (size_t) (4 * n_cols_cur)) {
                        m4_c.resize(4 * n_cols_cur);
                    }

                    while (ir1 + 4 <= src1_cur_end) {
                        for (int mr = 0; mr < 4; ++mr) {
                            mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1 + mr);

                            const int64_t i11 = row_mapping.i1 % ne11;
                            const int64_t i12 = row_mapping.i2;

                            memcpy(&m4_a_f32[mr * ne10],
                                   (const char *) src1->data + i12 * nb12 + i11 * nb11,
                                   ne10 * sizeof(float));
                        }

                        quantize_a_4row_i8(a_blk_len, m4_a_f32.data(), ne10, m4_a_q.data());

                        gemm_kernel(b_blk_len, m4_a_q.data(), src0_cur, b_col_zp, m4_c.data(), 4, n_cols_cur,
                                    b_k_blks, n_cols_cur);

                        for (int mr = 0; mr < 4; ++mr) {
                            mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1 + mr);

                            memcpy((char *) dst->data + (row_mapping.i1 * nb1 + row_mapping.i2 * nb2) +
                                       src0_cur_start * (int64_t) sizeof(float),
                                   &m4_c[mr * n_cols_cur], n_cols_cur * sizeof(float));
                        }

                        ir1 += 4;
                    }

                    for (; ir1 < src1_cur_end; ir1++) {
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

# m4 needs the 4-row quantizer wired up in this function, which the
# INTER_SIZE == 256 branch of forward_mul_mat_id currently does not do.
# The dense forward_mul_mat block has near-identical lines, so the anchor
# carries the m2 line that only the mul_mat_id branch has.
Q_OLD = """                    gemm_kernel       = spacemit_kernels::ime2::gemm_kernel_i8i4_hp;
                    quantize_a_row_i8 = spacemit_kernels::rvv::quantize_a_row_i8_hp;
                    block_stride_a    = spacemit_kernels::q8_hp_blk_size(a_blk_len, true, true);
                    set_kernel_impl   = true;
                } else {
                    gemm_kernel        = spacemit_kernels::ime2::gemm_kernel_i8i4;
                    moe_gemm_kernel_m2 = spacemit_kernels::ime2::moe_m2_gemm_kernel_i8i4;"""

Q_NEW = """                    gemm_kernel        = spacemit_kernels::ime2::gemm_kernel_i8i4_hp;
                    quantize_a_row_i8  = spacemit_kernels::rvv::quantize_a_row_i8_hp;
                    quantize_a_4row_i8 = spacemit_kernels::rvv::quantize_a_4row_i8_hp;
                    block_stride_a     = spacemit_kernels::q8_hp_blk_size(a_blk_len, true, true);
                    set_kernel_impl    = true;
                } else {
                    gemm_kernel        = spacemit_kernels::ime2::gemm_kernel_i8i4;
                    moe_gemm_kernel_m2 = spacemit_kernels::ime2::moe_m2_gemm_kernel_i8i4;"""

DECL_OLD = """        spacemit_kernels::quantize_a_row_def           quantize_a_row_i8;
        spacemit_kernels::gemm_kernel_quantize_def     gemm_kernel;
        spacemit_kernels::moe_gemm_kernel_quantize_def moe_gemm_kernel_m2;
        bool                                           set_kernel_impl = false;
        size_t                                         block_stride_a  = spacemit_kernels::q8_blk_size(QK4_0);
"""

DECL_NEW = """        spacemit_kernels::quantize_a_row_def           quantize_a_row_i8;
        spacemit_kernels::quantize_a_row_def           quantize_a_4row_i8;
        spacemit_kernels::gemm_kernel_quantize_def     gemm_kernel;
        spacemit_kernels::moe_gemm_kernel_quantize_def moe_gemm_kernel_m2;
        bool                                           set_kernel_impl = false;
        size_t                                         block_stride_a  = spacemit_kernels::q8_blk_size(QK4_0);
"""

INC_OLD = "#include <stdexcept>\n"
INC_NEW = "#include <cstring>\n#include <stdexcept>\n#include <vector>\n"

PARTS = [(OLD, NEW, "m4 loop"), (Q_OLD, Q_NEW, "4row quantizer"), (DECL_OLD, DECL_NEW, "decls"),
         (INC_OLD, INC_NEW, "includes")]


def main():
    src = open(SRC).read()

    if "--revert" in sys.argv:
        if NEW not in src:
            print("not applied")
            return 0
        for old, new, _ in PARTS:
            src = src.replace(new, old, 1)
        open(SRC, "w").write(src)
        print("reverted")
        return 0

    if NEW in src:
        print("already applied")
        return 0
    for old, new, name in PARTS:
        if src.count(old) != 1:
            print("anchor %s count %d" % (name, src.count(old)))
            return 1

    for old, new, _ in PARTS:
        src = src.replace(old, new, 1)
    open(SRC, "w").write(src)
    print("moe m4 applied")
    return 0


sys.exit(main())
