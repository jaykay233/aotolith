#!/usr/bin/env python3
"""Batch four MoE rows through the four-row hp GEMM by repacking A, not requantising.

`forward_mul_mat_id` reaches the per-row fallback with `count_m = 1` hard-coded (section
44), so MoE prefill streams each expert's B matrix once per token. The four-row kernel
`gemm_kernel_i8i4_hp_m4` exists and is live - section 45's probe counts 2.5M calls with
`count_m` of 4..16 from `MUL_MAT`, and the model's output is bit-exact, so the kernel's
numerics are sound.

The two A layouts hold the same bytes in different orders:

    single row, 290 B per K256 block
        8 x [fp16 scale (2 B)][int8 x 32 (32 B)]   = 272
        fp16 a_sum[8]                             = 16   at 272
        fp16 scale_avg                            = 2    at 288

    four rows, 1160 B per K256 block
        8 x { fp16 scale[4] (8 B), int8 x 32 x 4 (128 B) }  = 1088
        fp16 a_sum[4][8]                                  = 64   at 1088
        fp16 scale_avg[4]                                 = 8    at 1152

4 x 290 == 1160, and every field is the same bytes, so packing four rows is a permutation
of 32-byte chunks plus scalar fp16 moves. No arithmetic runs, which means the A side is
bit-exact by construction and the only numerical question is the kernel's own k
accumulation order - already exercised by `MUL_MAT`.

Two pieces:

  1. `hp_m4_pack_rows` - the shuffle, in rvv_kernels.cpp.
  2. the row group in `forward_mul_mat_id` - four rows of one expert at a time, packed,
     sent through `gemm_kernel` with `count_m = 4` (which dispatches to hp_m4), the
     result staged in a 4 x count_n L1 buffer and copied to the four (expert, token)
     destinations, which are not evenly spaced and so cannot use the kernel's `ldc`.

Guards: `MMID_HP_M4=1` enables the path; `count_n % 32 == 0` and `count_n >= 32` are
required by hp_m4, which silently skips a partial N32 tile. Rows left over in the group
and any unaligned N range fall back to the existing per-row call.

Usage: mmid_hp_m4.py [--revert]
"""
import sys

RVH = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/rvv_kernels.h"
RVK = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp"
IME = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

HDR_ANCHOR = "void quantize_a_row_i8_hp(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);"
HDR_ADD = """void quantize_a_row_i8_hp(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);

// MMID_HP_M4_BEGIN (see mmid_hp_m4.py)
// Rearranges four single-row hp A packs into the sub-block-interleaved layout that
// gemm_kernel_i8i4_hp_m4 expects. Pure data movement: no value is recomputed.
void hp_m4_pack_rows(const uint8_t * r0, const uint8_t * r1, const uint8_t * r2, const uint8_t * r3,
                     size_t a_k_blks, uint8_t * out);
// MMID_HP_M4_END"""

RVK_ANCHOR = "void quantize_a_row_i8_hp(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {"
RVK_ADD = """// MMID_HP_M4_BEGIN (see mmid_hp_m4.py)
// Single-row hp block: 8 x 34 B sub-blocks (fp16 scale + int8[32]), then fp16 a_sum[8],
// then fp16 scale_avg. Four-row block: 8 x (fp16 scale[4] + int8[32] x 4), then
// fp16 a_sum[4][8], then fp16 scale_avg[4]. Same bytes, different order.
void hp_m4_pack_rows(const uint8_t * r0, const uint8_t * r1, const uint8_t * r2, const uint8_t * r3,
                     size_t a_k_blks, uint8_t * out) {
    constexpr size_t K_SUBBLK       = 8;
    constexpr size_t IN_BLK         = 290;   // q8_hp_blk_size(256, true, true)
    constexpr size_t IN_SUBBLK      = 34;    // 2 B scale + 32 B payload
    constexpr size_t IN_SUM_OFF     = 272;   // after 8 x 34
    constexpr size_t IN_AVG_OFF     = 288;   // after 8 x fp16 sums
    constexpr size_t OUT_BLK        = 1160;  // 8 x 136 + 72
    constexpr size_t OUT_SUBBLK     = 136;   // 8 B scales + 128 B payloads
    constexpr size_t OUT_SUM_OFF    = 1088;
    constexpr size_t OUT_AVG_OFF    = 1152;

    const uint8_t * src[4] = { r0, r1, r2, r3 };

    for (size_t bk = 0; bk < a_k_blks; ++bk) {
        uint8_t * o = out + bk * OUT_BLK;

        for (size_t kk = 0; kk < K_SUBBLK; ++kk) {
            uint8_t * os = o + kk * OUT_SUBBLK;
            for (size_t r = 0; r < 4; ++r) {
                const uint8_t * is = src[r] + bk * IN_BLK + kk * IN_SUBBLK;
                memcpy(os + r * 2, is, 2);              // fp16 sub-block scale
                memcpy(os + 8 + r * 32, is + 2, 32);    // int8[32] payload
            }
        }

        for (size_t r = 0; r < 4; ++r) {
            const uint8_t * is = src[r] + bk * IN_BLK;
            memcpy(o + OUT_SUM_OFF + r * 16, is + IN_SUM_OFF, 16);  // fp16 a_sum[8]
            memcpy(o + OUT_AVG_OFF + r * 2,  is + IN_AVG_OFF, 2);   // fp16 scale_avg
        }
    }
}
// MMID_HP_M4_END

void quantize_a_row_i8_hp(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {"""

# The per-row fallback loop: add a four-row group ahead of it.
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

NEW_LOOP = """                    // MMID_HP_M4_ROWS_BEGIN (see mmid_hp_m4.py)
                    // Four rows of this expert per GEMM. The kernel writes a 4-row tile at
                    // a constant stride, but the destinations are (expert, token) pairs and
                    // are not evenly spaced, so the tile lands in `stage` and is copied out.
                    const int64_t count_n = src0_cur_end - src0_cur_start;
                    if (mmid_hp_m4 && count_n >= 32 && count_n % 32 == 0) {
                        static thread_local std::vector<uint8_t> a4;
                        static thread_local std::vector<float>  stage;
                        a4.resize((size_t) a_k_blks * 1160);
                        stage.resize((size_t) 4 * (size_t) count_n);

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

                            hp_m4_pack_rows(rp[0], rp[1], rp[2], rp[3], a_k_blks, a4.data());

                            gemm_kernel(b_blk_len, a4.data(), src0_cur, b_col_zp, stage.data(), 4, count_n,
                                        b_k_blks, count_n);

                            for (int g = 0; g < 4; ++g) {
                                memcpy(dp[g], stage.data() + (size_t) g * (size_t) count_n,
                                       (size_t) count_n * sizeof(float));
                            }
                        }
                    }
                    // MMID_HP_M4_ROWS_END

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

OLD_DEF = "        int ith = params->ith;\n        int nth = params->nth;\n\n        // row groups\n        const int n_ids = ids->ne[0];  // n_expert_used"
NEW_DEF = """        int ith = params->ith;
        int nth = params->nth;

        // MMID_HP_M4_ENV_BEGIN (see mmid_hp_m4.py)
        static const bool mmid_hp_m4 = [] {
            const char * s = getenv("MMID_HP_M4");
            return s != nullptr && atoi(s) != 0;
        }();
        // MMID_HP_M4_ENV_END

        // row groups
        const int n_ids = ids->ne[0];  // n_expert_used"""


def main():
    rvh = open(RVH).read()
    rvk = open(RVK).read()
    ime = open(IME).read()

    if "--revert" in sys.argv:
        if "MMID_HP_M4_BEGIN" in rvh:
            i = rvh.index("\n\n// MMID_HP_M4_BEGIN")
            j = rvh.index("// MMID_HP_M4_END") + len("// MMID_HP_M4_END")
            rvh = rvh[:i] + rvh[j:]
            open(RVH, "w").write(rvh)
        if "MMID_HP_M4_BEGIN" in rvk:
            i = rvk.index("// MMID_HP_M4_BEGIN")
            j = rvk.index("// MMID_HP_M4_END\n\n") + len("// MMID_HP_M4_END\n\n")
            rvk = rvk[:i] + rvk[j:]
            open(RVK, "w").write(rvk)
        ime = ime.replace(NEW_LOOP, OLD_LOOP, 1).replace(NEW_DEF, OLD_DEF, 1)
        ime = ime.replace("#include <thread>\n#include <vector>\n", "#include <thread>\n", 1)
        ime = ime.replace("#include <cstdio>  // for GGML_ASSERT\n#include <cstdlib>\n",
                          "#include <cstdio>  // for GGML_ASSERT\n", 1)
        open(IME, "w").write(ime)
        print("mmid hp m4 removed")
        return 0

    if "MMID_HP_M4_BEGIN" in ime or "MMID_HP_M4_ROWS_BEGIN" in ime:
        print("already applied")
        return 0
    for name, txt, anchor in (("rvh", rvh, HDR_ANCHOR), ("rvk", rvk, RVK_ANCHOR),
                              ("loop", ime, OLD_LOOP), ("def", ime, OLD_DEF)):
        if txt.count(anchor) != 1:
            print("anchor %s count %d" % (name, txt.count(anchor)))
            return 1

    rvh = rvh.replace(HDR_ANCHOR, HDR_ADD, 1)
    rvk = rvk.replace(RVK_ANCHOR, RVK_ADD, 1)
    ime = ime.replace(OLD_DEF, NEW_DEF, 1)
    ime = ime.replace(OLD_LOOP, NEW_LOOP, 1)
    if "#include <vector>" not in ime:
        ime = ime.replace("#include <thread>\n", "#include <thread>\n#include <vector>\n", 1)
    if "#include <cstdlib>" not in ime:
        ime = ime.replace("#include <cstdio>  // for GGML_ASSERT\n",
                          "#include <cstdio>  // for GGML_ASSERT\n#include <cstdlib>\n", 1)
    for path, txt in ((RVH, rvh), (RVK, rvk), (IME, ime)):
        open(path, "w").write(txt)
    print("mmid hp m4 applied")
    return 0


sys.exit(main())
