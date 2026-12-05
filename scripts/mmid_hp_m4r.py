"""Bit-exact four-row MoE GEMM by giving each row its own scales.

Section 45 established that `gemm_kernel_i8i4_hp_m4` reads one sub-block scale and one
scale average for all four of its rows, so it is a shared quantisation and cannot batch
MoE rows without moving the anchors. The four-row payload layout has slots for four
scales; the kernel just never loads them.

`gemm_kernel_i8i4_hp_mrow_ref` does load them, but only index 0. This adds the variant
that indexes by row, and takes one single-row A pointer per row, so no repacking is
needed at all: four rows of a single-row hp pack go in as they are.

It is scalar C++ and will be much slower than the m1 assembly, so it is not a speed
change. Its purpose is to be a bit-exact oracle: it settles whether per-row scales
inside a four-row group reproduce m1, which is the open question blocking the 4x cut in
B traffic from section 44.1. If the anchors hold, porting the loop to `vmadotsu.hp` is
a pure performance exercise against a known-good reference.

`MMID_HP_M4R=1` enables it in the `MUL_MAT_ID` fallback.

Usage: mmid_hp_m4r.py [--revert]
"""
import sys

IMH = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime_kernels.h"
IMK = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime2_kernels.cpp"
IME = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

HDR_ANCHOR = """size_t gemm_kernel_i8i4_hp(size_t          blk_len,
                           const uint8_t * quant_a_ptr,
                           const uint8_t * quant_b_data,
                           const uint8_t * quant_b_zp,
                           float *         c_ptr,
                           size_t          count_m,
                           size_t          count_n,
                           size_t          k_blks,
                           size_t          ldc);"""

HDR_ADD = HDR_ANCHOR + """

// MMID_HP_M4R_BEGIN (see mmid_hp_m4r.py)
// Four rows of one expert, each carrying its own fp16 sub-block scales, sums and scale
// average. A pointers are the single-row hp packs (290 B per K256 block) unchanged.
void gemm_kernel_i8i4_hp_m4_perrow(size_t           blk_len,
                                   const uint8_t ** quant_a_ptr,
                                   const uint8_t *  quant_b_data,
                                   float **         c_ptr,
                                   size_t           count_n,
                                   size_t           k_blks,
                                   size_t           ldc);
// MMID_HP_M4R_END"""

IMK_ANCHOR = "}  // namespace ime2\n}  // namespace spacemit_kernels\n"

IMK_FUNC = """
// MMID_HP_M4R_BEGIN (see mmid_hp_m4r.py)
// Mirrors gemm_kernel_i8i4_hp_mrow_ref<1, 32> arithmetic exactly, with the one scale and
// one scale average it takes from index 0 replaced by per-row loads. The per-row values
// come from separate single-row packs, so the caller passes four pointers.
void gemm_kernel_i8i4_hp_m4_perrow(size_t           blk_len,
                                   const uint8_t ** quant_a_ptr,
                                   const uint8_t *  quant_b_data,
                                   float **         c_ptr,
                                   size_t           count_n,
                                   size_t           k_blks,
                                   size_t           ldc) {
    constexpr size_t MB_ROWS = 4;
    constexpr size_t NB_COLS = 32;
    constexpr size_t k_subblks_per_superblk = 8;

    struct block_q4_0x32_layout {
        _Float16 d[NB_COLS];
        uint8_t  qs[16 * NB_COLS];
    };

    GGML_ASSERT(blk_len == 256);

    const size_t b_superblk_stride = sizeof(block_q4_0x32_layout) * k_subblks_per_superblk;
    const size_t b_tile_stride     = k_blks * b_superblk_stride;

    const size_t a_blk_stride  = q8_hp_blk_size(blk_len, true, true);  // 290
    const size_t a_sb_stride   = q8_hp_blk_size(32, false, false);     // 34
    const size_t a_sum_off     = a_sb_stride * k_subblks_per_superblk; // 272
    const size_t a_avg_off     = a_blk_stride - sizeof(_Float16);      // 288

    float output[MB_ROWS * NB_COLS];

    for (size_t ni = 0; ni < count_n; ni += NB_COLS) {
        const size_t nb_real = std::min<size_t>(NB_COLS, count_n - ni);
        const uint8_t * b_tile_base = quant_b_data + (ni / NB_COLS) * b_tile_stride;

        for (size_t mi = 0; mi < MB_ROWS; mi++) {
            for (size_t ci = 0; ci < NB_COLS; ci++) {
                output[ci + mi * NB_COLS] = 0.0f;
            }
        }

        for (size_t ki = 0; ki < k_blks; ki++) {
            _Float16 output_f16[MB_ROWS * NB_COLS];
            for (size_t i = 0; i < MB_ROWS * NB_COLS; i++) {
                output_f16[i] = (_Float16) 0.0f;
            }

            const block_q4_0x32_layout * b_blocks =
                reinterpret_cast<const block_q4_0x32_layout *>(b_tile_base + ki * b_superblk_stride);

            const uint8_t * a_row[MB_ROWS];
            _Float16        scale_factor[MB_ROWS];
            _Float16        a_scale[MB_ROWS][k_subblks_per_superblk];
            _Float16        a_sum[MB_ROWS][k_subblks_per_superblk];

            for (size_t mi = 0; mi < MB_ROWS; mi++) {
                a_row[mi] = quant_a_ptr[mi] + ki * a_blk_stride;
                scale_factor[mi] = *reinterpret_cast<const _Float16 *>(a_row[mi] + a_avg_off);
                for (size_t ksi = 0; ksi < k_subblks_per_superblk; ++ksi) {
                    a_scale[mi][ksi] = *reinterpret_cast<const _Float16 *>(a_row[mi] + a_sb_stride * ksi);
                    a_sum[mi][ksi]   = *reinterpret_cast<const _Float16 *>(a_row[mi] + a_sum_off + ksi * 2);
                }
            }

            for (size_t ksi = 0; ksi < k_subblks_per_superblk; ++ksi) {
                const block_q4_0x32_layout & b_block = b_blocks[ksi];

                for (size_t mi = 0; mi < MB_ROWS; ++mi) {
                    const int8_t * a_subblk = (const int8_t *) (a_row[mi] + a_sb_stride * ksi + 2);

                    for (size_t ci = 0; ci < NB_COLS; ++ci) {
                        const uint8_t * b_qs    = b_block.qs + ci * 16;
                        _Float16        b_scale = b_block.d[ci] * a_scale[mi][ksi];

                        int16_t acc = 0;
                        for (size_t bi = 0; bi < 16; ++bi) {
                            uint8_t b  = b_qs[bi];
                            int8_t  b0 = static_cast<int8_t>(b & 0x0F);
                            int8_t  b1 = static_cast<int8_t>((b & 0xF0) >> 4);

                            acc += static_cast<int16_t>(a_subblk[2 * bi]) * static_cast<int16_t>(b0) +
                                   static_cast<int16_t>(a_subblk[2 * bi + 1]) * static_cast<int16_t>(b1);
                        }

                        output_f16[ci + mi * NB_COLS] += static_cast<_Float16>(acc) * b_scale;
                    }
                }
            }

            for (size_t ksi = 0; ksi < k_subblks_per_superblk; ++ksi) {
                const block_q4_0x32_layout & b_block = b_blocks[ksi];

                for (size_t mi = 0; mi < MB_ROWS; ++mi) {
                    const _Float16 sum_r = a_sum[mi][ksi];
                    for (size_t ci = 0; ci < NB_COLS; ++ci) {
                        const _Float16 b_scale   = b_block.d[ci] * a_scale[mi][ksi];
                        output[ci + mi * NB_COLS] += (sum_r * b_scale) * scale_factor[mi];
                    }
                }
            }

            for (size_t mi = 0; mi < MB_ROWS; ++mi) {
                const float sf = static_cast<float>(scale_factor[mi]);
                for (size_t ci = 0; ci < NB_COLS; ++ci) {
                    output[ci + mi * NB_COLS] += static_cast<float>(output_f16[ci + mi * NB_COLS]) * sf;
                }
            }
        }

        for (size_t mi = 0; mi < MB_ROWS; ++mi) {
            for (size_t ci = 0; ci < nb_real; ++ci) {
                c_ptr[mi][ci] = output[mi * NB_COLS + ci];
            }
            c_ptr[mi] += NB_COLS;
        }
    }
}
// MMID_HP_M4R_END
"""

OLD_DEF = "        int ith = params->ith;\n        int nth = params->nth;\n\n        // row groups\n        const int n_ids = ids->ne[0];  // n_expert_used"
NEW_DEF = """        int ith = params->ith;
        int nth = params->nth;

        // MMID_HP_M4R_ENV_BEGIN (see mmid_hp_m4r.py)
        static const bool mmid_hp_m4r = [] {
            const char * s = getenv("MMID_HP_M4R");
            return s != nullptr && atoi(s) != 0;
        }();
        // MMID_HP_M4R_ENV_END

        // row groups
        const int n_ids = ids->ne[0];  // n_expert_used"""

OLD_LOOP = """                    for (; ir1 < src1_cur_end; ir1++) {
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
                    }"""

NEW_LOOP = """                    // MMID_HP_M4R_ROWS_BEGIN (see mmid_hp_m4r.py)
                    const int64_t count_n = src0_cur_end - src0_cur_start;
                    if (mmid_hp_m4r && count_n >= 32) {
                        for (; ir1 + 3 < src1_cur_end; ir1 += 4) {
                            const uint8_t * rp[4];
                            float *         dp[4];
                            for (int g = 0; g < 4; ++g) {
                                mmid_row_mapping rm = MMID_MATRIX_ROW(cur_a, ir1 + g);
                                const int64_t    gi11 = rm.i1 % ne11;
                                rp[g] = quant_a_buffer + (gi11 * nbw1 + rm.i2 * nbw2);
                                dp[g] = (float *) ((char *) dst->data + (rm.i1 * nb1 + rm.i2 * nb2)) +
                                        src0_cur_start;
                            }
                            spacemit_kernels::gemm_kernel_i8i4_hp_m4_perrow(b_blk_len, rp, src0_cur, dp, count_n,
                                                                            b_k_blks, ne01);
                        }
                    }
                    // MMID_HP_M4R_ROWS_END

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
                    }"""


def main():
    imh = open(IMH).read()
    imk = open(IMK).read()
    ime = open(IME).read()

    if "--revert" in sys.argv:
        if "MMID_HP_M4R_BEGIN" in imh:
            imh = imh.replace(HDR_ADD, HDR_ANCHOR, 1)
            open(IMH, "w").write(imh)
        if "MMID_HP_M4R_BEGIN" in imk:
            i = imk.index("\n// MMID_HP_M4R_BEGIN")
            j = imk.index("// MMID_HP_M4R_END\n") + len("// MMID_HP_M4R_END\n")
            imk = imk[:i] + imk[j:]
            open(IMK, "w").write(imk)
        ime = ime.replace(NEW_LOOP, OLD_LOOP, 1).replace(NEW_DEF, OLD_DEF, 1)
        open(IME, "w").write(ime)
        print("m4 perrow removed")
        return 0

    for name, txt, anchor in (("hdr", imh, HDR_ANCHOR), ("loop", ime, OLD_LOOP), ("def", ime, OLD_DEF)):
        if txt.count(anchor) != 1:
            print("anchor %s count %d" % (name, txt.count(anchor)))
            return 1

    imh = imh.replace(HDR_ANCHOR, HDR_ADD, 1)
    ime = ime.replace(OLD_DEF, NEW_DEF, 1).replace(OLD_LOOP, NEW_LOOP, 1)
    ime = ime.replace("spacemit_kernels::gemm_kernel_i8i4_hp_m4_perrow",
                      "spacemit_kernels::ime2::gemm_kernel_i8i4_hp_m4_perrow", 1)

    # append the kernel at the end of the anonymous namespace that holds the other refs
    idx = imk.rindex(IMK_ANCHOR)
    imk = imk[:idx] + IMK_FUNC + "\n" + imk[idx:]

    if "#include <cstdlib>" not in ime:
        ime = ime.replace("#include <cstdio>  // for GGML_ASSERT\n",
                          "#include <cstdio>  // for GGML_ASSERT\n#include <cstdlib>\n", 1)

    for path, txt in ((IMH, imh), (IMK, imk), (IME, ime)):
        open(path, "w").write(txt)
    print("m4 perrow applied")
    return 0


sys.exit(main())
