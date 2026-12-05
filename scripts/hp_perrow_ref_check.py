"""Prove a per-row-scale hp multi-row reference reproduces four m1 calls.

Section 69 established that this model's MoE GEMM has no multi-row kernel for the
hp format, and section 60.5.2 that the existing four-row code shares one scale
across the group. Re-reading the layout shows the data is already per row:

    const size_t a_subblk_stride = q8_hp_blk_size(32, false, false) * MB_ROWS;
    const _Float16 * a_scale_row = (const _Float16 *)(a_data + a_subblk_stride * ksi);
    const _Float16   a_scale     = a_scale_row[0];        // <- only slot 0 read

`a_scale_row` points at an array of MB_ROWS halfwords, one per row, and
`a_scale_avg_row` likewise. `a_sum_row[mi * 8 + ksi]` is already indexed per row.
So the group-shared behaviour lives in three `[0]` reads, not in the layout.

This adds a copy of the reference that indexes those three by `mi` and checks it
against four independent single-row calls. If it reproduces them bit for bit, the
arithmetic of a per-row hp multi-row kernel is settled and only the asm needs
rewriting - the reference is then the specification for it.

Three results are printed:
  ref     four single-row packs + four m1 calls      (the definition)
  perrow  one per-row pack + perrow ref, count_m = 4 (the proposal)
  asm     one per-row pack + hp_m4, count_m = 4      (what exists today)

Usage: hp_perrow_ref_check.py [--revert]
"""
import re
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime2_kernels.cpp"

MARK_BEGIN = "// HP_PERROW_REF_BEGIN"
MARK_END = "// HP_PERROW_REF_END"

CHECK = r'''// HP_PERROW_REF_BEGIN (see hp_perrow_ref_check.py, FINDINGS 70)
void hp_perrow_ref_check() {
    static std::atomic<int> claimed{0};
    if (claimed.fetch_add(1) != 0) {
        return;
    }
    constexpr size_t K      = 256;
    constexpr size_t nk     = 2;   // K256 superblocks
    constexpr size_t ntiles = 2;   // N32 tiles, so count_n = 64

    const size_t count_n = ntiles * 32;

    // Four rows of deliberately different magnitude. If a kernel applies row 0's
    // scale to all four, rows 1..3 come out off by the amplitude ratio.
    std::vector<float> src(4 * nk * K);
    for (size_t r = 0; r < 4; ++r) {
        for (size_t i = 0; i < nk * K; ++i) {
            src[r * nk * K + i] = std::sin((float) (i * 0.31 + r * 1.7)) * (0.25f + 2.0f * (float) r);
        }
    }

    // B: ntiles x nk superblocks, each 8 x (64B fp16 scales + 512B q4 payload),
    // in the tile-then-k order the kernel indexes.
    std::vector<uint8_t> b(ntiles * nk * 8 * 576, 0);
    for (size_t ni = 0; ni < ntiles; ++ni) {
        for (size_t ki = 0; ki < nk; ++ki) {
            const size_t tile_off = (ni * nk + ki) * 8 * 576;
            for (size_t sb = 0; sb < 8; ++sb) {
                const size_t sb_off = tile_off + sb * 576;
                for (size_t c = 0; c < 32; ++c) {
                    _Float16 s = (_Float16) (0.01f * (float) (1 + ((ni * 5 + c) % 7)));
                    memcpy(b.data() + sb_off + c * 2, &s, sizeof(s));
                }
                for (size_t i = 0; i < 512; ++i) {
                    b[sb_off + 64 + i] = (uint8_t) ((ni * 3 + ki * 11 + sb * 7 + i * 3) & 0xFF);
                }
            }
        }
    }

    // Definition: four single-row packs, four single-row calls.
    std::vector<float>   ref(4 * count_n, 0.0f);
    std::vector<uint8_t> a1(nk * 290, 0);
    for (size_t r = 0; r < 4; ++r) {
        spacemit_kernels::rvv::quantize_a_row_i8_hp(K, src.data() + r * nk * K, nk * K, a1.data());
        gemm_kernel_i8i4_hp_m1(K, a1.data(), b.data(), nullptr, ref.data() + r * count_n, 1, count_n, nk, count_n);
    }

    // One per-row pack, shared by both four-row arms.
    std::vector<uint8_t> a4(nk * 1160, 0);
    spacemit_kernels::rvv::quantize_a_4row_i8_hp_perrow(K, src.data(), nk * K, a4.data());

    std::vector<float> got_ref(4 * count_n, 0.0f);
    gemm_kernel_i8i4_hp_mrow_perrow_ref<4, 32>(K, a4.data(), b.data(), nullptr, got_ref.data(),
                                               4, count_n, nk, count_n);

    std::vector<float> got_asm(4 * count_n, 0.0f);
    gemm_kernel_i8i4_hp_m4(K, a4.data(), b.data(), nullptr, got_asm.data(), 4, count_n, nk, count_n);

    // The unmodified reference on the same interleaved pack. If its row 0 equals
    // the per-row ref's row 0, the transformation is faithful and any difference
    // is between the packers; if they differ, the copy is at fault.
    std::vector<float> got_orig4(4 * count_n, 0.0f);
    gemm_kernel_i8i4_hp_mrow_ref<4, 32>(K, a4.data(), b.data(), nullptr, got_orig4.data(),
                                       4, count_n, nk, count_n);

    // Is the tree's reference a bit-exact oracle for m1 at all? Single row, one
    // pack, reference against the production single-row kernel. If these differ,
    // the residual on the four-row arms is the reference's own rounding and not a
    // packing or scale error - which decides whether it can serve as the spec.
    std::vector<uint8_t> a1row(nk * 290, 0);
    spacemit_kernels::rvv::quantize_a_row_i8_hp(K, src.data(), nk * K, a1row.data());
    std::vector<float> got_m1(count_n, 0.0f);
    gemm_kernel_i8i4_hp_m1(K, a1row.data(), b.data(), nullptr, got_m1.data(), 1, count_n, nk, count_n);
    std::vector<float> got_ref1(count_n, 0.0f);
    gemm_kernel_i8i4_hp_mrow_ref<1, 32>(K, a1row.data(), b.data(), nullptr, got_ref1.data(),
                                        1, count_n, nk, count_n);

    {
        size_t bad1 = 0;
        double mx1 = 0.0;
        for (size_t i = 0; i < count_n; ++i) {
            if (memcmp(&got_m1[i], &got_ref1[i], sizeof(float)) != 0) {
                bad1++;
                const double d = std::fabs((double) got_m1[i] - (double) got_ref1[i]);
                const double sg = std::fabs((double) got_m1[i]) > 1e-9 ? std::fabs((double) got_m1[i]) : 1e-9;
                if (d / sg > mx1) {
                    mx1 = d / sg;
                }
            }
        }
        fprintf(stderr, "[hp-perrow] ref1 vs m1 (single row, same pack): bad=%zu of %zu  maxrel=%.3g  %s\n",
                bad1, count_n, mx1, bad1 ? "REF-IS-NOT-ORACLE" : "BIT-EXACT");
    }

    auto report = [&](const char * tag, const std::vector<float> & got) {
        size_t bad[4] = { 0, 0, 0, 0 };
        double maxrel[4] = { 0.0, 0.0, 0.0, 0.0 };
        for (size_t r = 0; r < 4; ++r) {
            for (size_t i = 0; i < count_n; ++i) {
                const float x = ref[r * count_n + i];
                const float y = got[r * count_n + i];
                if (memcmp(&x, &y, sizeof(float)) != 0) {
                    bad[r]++;
                    const double d = std::fabs((double) x - (double) y);
                    const double s = std::fabs((double) x) > 1e-9 ? std::fabs((double) x) : 1e-9;
                    if (d / s > maxrel[r]) {
                        maxrel[r] = d / s;
                    }
                }
            }
        }
        const bool ok = (bad[0] | bad[1] | bad[2] | bad[3]) == 0;
        fprintf(stderr, "[hp-perrow] %-7s bad=[%zu %zu %zu %zu] of %zu  maxrel=[%.3g %.3g %.3g %.3g]  %s\n",
                tag, bad[0], bad[1], bad[2], bad[3], count_n,
                maxrel[0], maxrel[1], maxrel[2], maxrel[3], ok ? "BIT-EXACT" : "DIFFERS");
        fflush(stderr);
    };

    report("perrow", got_ref);
    report("asm", got_asm);
    report("orig4", got_orig4);

    for (size_t r = 0; r < 2; ++r) {
        fprintf(stderr, "[hp-perrow] row%zu ref=%.6g %.6g %.6g  perrow=%.6g %.6g %.6g  asm=%.6g %.6g %.6g  orig4=%.6g %.6g %.6g\n",
                r,
                ref[r*count_n+0], ref[r*count_n+1], ref[r*count_n+2],
                got_ref[r*count_n+0], got_ref[r*count_n+1], got_ref[r*count_n+2],
                got_asm[r*count_n+0], got_asm[r*count_n+1], got_asm[r*count_n+2],
                got_orig4[r*count_n+0], got_orig4[r*count_n+1], got_orig4[r*count_n+2]);
    }
    fflush(stderr);
    exit(0);
}
// HP_PERROW_REF_END
'''

HOOK_OLD = """    if (getenv("SPACEMIT_HP_4ROW_CHECK") != nullptr) {"""
HOOK_NEW = """    if (getenv("SPACEMIT_HP_PERROW_REF") != nullptr) {
        hp_perrow_ref_check();
        exit(0);
    }
    if (getenv("SPACEMIT_HP_4ROW_CHECK") != nullptr) {"""

DECL_OLD = """template <size_t MB_ROWS, size_t NB_COLS>
void moe_gemm_kernel_i8i4_mrow_ref(size_t           blk_len,"""
DECL_NEW = """// HP_PERROW_REF_BEGIN
// Copy of gemm_kernel_i8i4_hp_mrow_ref with the three row-0 scale reads indexed
// by the row. The layout already stores MB_ROWS scales per subblock, so this is
// the only difference; see FINDINGS 70.
template <size_t MB_ROWS, size_t NB_COLS>
void gemm_kernel_i8i4_hp_mrow_perrow_ref(size_t          blk_len,
                                         const uint8_t * quant_a_ptr,
                                         const uint8_t * quant_b_data,
                                         const uint8_t * quant_b_zp,
                                         float *         c_ptr,
                                         size_t          count_m,
                                         size_t          count_n,
                                         size_t          k_blks,
                                         size_t          ldc) {
    constexpr size_t k_subblks_per_superblk = 8;

    struct block_q4_0x32_layout {
        _Float16 d[NB_COLS];
        uint8_t  qs[16 * NB_COLS];
    };

    GGML_ASSERT(blk_len == 256);

    const size_t b_superblk_stride = sizeof(block_q4_0x32_layout) * k_subblks_per_superblk +
                                     (quant_b_zp ? NB_COLS * k_subblks_per_superblk * sizeof(uint8_t) : 0);
    const size_t b_tile_stride = k_blks * b_superblk_stride;

    const size_t a_nrow_block_stride = q8_hp_blk_size(blk_len, true, true) * MB_ROWS;
    const size_t a_subblk_stride     = q8_hp_blk_size(32, false, false) * MB_ROWS;

    float output[MB_ROWS * NB_COLS] = { 0 };
    for (size_t ni = 0; ni < count_n; ni += NB_COLS, c_ptr += NB_COLS) {
        size_t          nb_real     = std::min<size_t>(NB_COLS, count_n - ni);
        const uint8_t * b_tile_base = quant_b_data + (ni / NB_COLS) * b_tile_stride;
        int8_t *        a_data      = (int8_t *) quant_a_ptr;

        for (size_t mi = 0; mi < MB_ROWS; mi++) {
            for (size_t ci = 0; ci < NB_COLS; ci++) {
                output[ci + mi * NB_COLS] = 0.0f;
            }
        }

        for (size_t ki = 0; ki < k_blks; ki++, a_data += a_nrow_block_stride) {
            _Float16 output_f16[MB_ROWS * NB_COLS] = { 0 };

            const uint8_t *              b_superblk_ptr = b_tile_base + ki * b_superblk_stride;
            const block_q4_0x32_layout * b_blocks = reinterpret_cast<const block_q4_0x32_layout *>(b_superblk_ptr);
            const uint8_t *              b_zps =
                quant_b_zp ? b_superblk_ptr + sizeof(block_q4_0x32_layout) * k_subblks_per_superblk : nullptr;

            _Float16 * a_sum_row       = (_Float16 *) (a_data + a_subblk_stride * k_subblks_per_superblk);
            _Float16 * a_scale_avg_row = (_Float16 *) (a_data + a_nrow_block_stride - sizeof(_Float16) * MB_ROWS);

            for (size_t ksi = 0; ksi < k_subblks_per_superblk; ++ksi) {
                const _Float16 * a_scale_row = reinterpret_cast<const _Float16 *>(a_data + a_subblk_stride * ksi);
                int8_t *         a_subblk    = a_data + a_subblk_stride * ksi + MB_ROWS * sizeof(_Float16);
                const block_q4_0x32_layout & b_block = b_blocks[ksi];

                for (size_t mi = 0; mi < MB_ROWS; mi++) {
                    for (size_t ci = 0; ci < NB_COLS; ci++) {
                        const uint8_t * b_qs    = b_block.qs + ci * 16;
                        _Float16        b_scale = b_block.d[ci] * a_scale_row[mi];

                        int16_t acc = 0;
                        for (size_t bi = 0; bi < 16; bi++) {
                            uint8_t b  = b_qs[bi];
                            int8_t  b0 = static_cast<int8_t>(b & 0x0F);
                            int8_t  b1 = static_cast<int8_t>((b & 0xF0) >> 4);

                            acc += static_cast<int16_t>(a_subblk[mi * 32 + 2 * bi]) * static_cast<int16_t>(b0) +
                                   static_cast<int16_t>(a_subblk[mi * 32 + 2 * bi + 1]) * static_cast<int16_t>(b1);
                        }

                        const _Float16 scaled_acc = static_cast<_Float16>(acc) * b_scale;
                        output_f16[ci + mi * NB_COLS] += scaled_acc;
                    }
                }
            }

            for (size_t ksi = 0; ksi < k_subblks_per_superblk; ++ksi) {
                const _Float16 * a_scale_row = reinterpret_cast<const _Float16 *>(a_data + a_subblk_stride * ksi);
                const block_q4_0x32_layout & b_block  = b_blocks[ksi];
                const uint8_t *              b_zp_row = b_zps ? b_zps + ksi * NB_COLS : nullptr;

                for (size_t mi = 0; mi < MB_ROWS; mi++) {
                    const _Float16 a_sum = a_sum_row[mi * k_subblks_per_superblk + ksi];
                    for (size_t ci = 0; ci < NB_COLS; ci++) {
                        _Float16 b_scale   = b_block.d[ci] * a_scale_row[mi];
                        _Float16 a_sum_bzp = a_sum;
                        if (b_zp_row) {
                            a_sum_bzp = a_sum * static_cast<_Float16>(0.125f) * static_cast<_Float16>(b_zp_row[ci]);
                        }

                        const _Float16 scaled_acc = a_sum_bzp * b_scale;
                        output[ci + mi * NB_COLS] += scaled_acc * a_scale_avg_row[mi];
                    }
                }
            }

            for (size_t mi = 0; mi < MB_ROWS; mi++) {
                for (size_t ci = 0; ci < NB_COLS; ci++) {
                    auto val = static_cast<float>(output_f16[ci + mi * NB_COLS]) * static_cast<float>(a_scale_avg_row[mi]);
                    output[ci + mi * NB_COLS] += val;
                }
            }
        }

        for (size_t mi = 0; mi < MB_ROWS; mi++) {
            for (size_t ci = 0; ci < nb_real; ci++) {
                c_ptr[mi * ldc + ci] = output[mi * NB_COLS + ci];
            }
        }
    }
}
// HP_PERROW_REF_END

template <size_t MB_ROWS, size_t NB_COLS>
void moe_gemm_kernel_i8i4_mrow_ref(size_t           blk_len,"""

INC_OLD = "#include <stdexcept>"
INC_NEW = "#include <stdexcept>\n#include <vector>\n#include <atomic>"


def apply():
    s = open(SRC).read()
    if MARK_BEGIN in s:
        print("already applied")
        return
    assert s.count(INC_OLD) == 1
    s = s.replace(INC_OLD, INC_NEW)
    assert s.count(DECL_OLD) == 1
    s = s.replace(DECL_OLD, DECL_NEW)
    assert s.count(HOOK_OLD) == 1, "hp 4row hook not found"
    s = s.replace(HOOK_OLD, HOOK_NEW)
    i = s.find("size_t gemm_kernel_i8i4_hp(size_t          blk_len,")
    assert i > 0, "hp entry not found"
    s = s[:i] + CHECK + "\n" + s[i:]
    open(SRC, "w").write(s)
    print("applied")


def revert():
    s = open(SRC).read()
    if MARK_BEGIN not in s:
        print("not applied")
        return
    s = s.replace(DECL_NEW, DECL_OLD)
    i = s.find(MARK_BEGIN + " (see hp_perrow_ref_check.py")
    j = s.find(MARK_END)
    s = s[:i] + s[j + len(MARK_END) + 1:]
    s = s.replace(HOOK_NEW, HOOK_OLD)
    s = s.replace(INC_NEW, INC_OLD)
    open(SRC, "w").write(s)
    print("reverted")


if __name__ == "__main__":
    revert() if "--revert" in sys.argv else apply()
