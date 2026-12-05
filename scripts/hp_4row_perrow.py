"""Add a per-row-scale four-row A packer for the MoE path (FINDINGS 59.4).

`quantize_a_4row_i8_hp` takes max(|a0..a3|) per K32 subblock for one shared
scale and writes a single averaged superblock scale into one of four tail slots.
That is why wiring the existing hp_m4 to MoE moves both reference anchors
(45.4). The four-row *layout* already reserves a per-row slot at both places --
8B = 4 x fp16 row scales per subblock (ime2_kernels.cpp:3409) and 4 x fp16 in
the trailer (:3413) -- so only the packer is sharing what it does not have to.

The new packer gives each row exactly what `quantize_a_row_i8_hp` gives it
alone: its own subblock max, its own scale_avg, its own scale_factor. Feeding
hp_m4 from this reproduces four m1 calls bit for bit, because the per-row
arithmetic is the same code on the same values and only the register schedule
changes. The dense path keeps the shared-scale packer, so the anchored dense
numerics are untouched.

Layouts, for reference, both 1160 B per K256 superblock:

    m1 row block 290 = 8 x (2B scale + 32B payload) + 16B asum + 2B scale_avg
    m4 nrow block 1160 = 8 x (8B scales + 128B payload) + 72B trailer

so m4 is exactly four m1 rows with the scale field hoisted to the front.

Self-check: SPACEMIT_HP_4ROW_CHECK=1 packs the same synthetic four rows both
ways and compares every scale, every a_sum and every payload byte, then exits.
It runs from the kernel entry rather than a static initialiser for the reason
hp_bench.py documents: the SpacemiT dot instructions are only legal on cores the
backend schedules onto, and a static initialiser runs elsewhere.

Usage: hp_4row_perrow.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp"
HDR = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/rvv_kernels.h"

FUNC_ANCHOR = "void quantize_a_4row_i8k("

NEW_FUNC = r'''// HP_4ROW_PERROR_BEGIN (see hp_4row_perrow.py, FINDINGS 59.4)
//
// Per-row-scale four-row A packer for the MoE path.
//
// Identical in structure to quantize_a_4row_i8_hp except that each of the four
// rows gets its own K32 subblock scale and its own superblock scale, which is
// exactly what quantize_a_row_i8_hp computes for that row on its own. A
// four-row kernel fed from this buffer therefore reproduces four single-row
// calls bit for bit: the per-row arithmetic is the same code on the same
// values, and only the register schedule differs.
//
// The dense path keeps the shared-scale packer, so the anchored dense numerics
// are not touched by this function existing.
void quantize_a_4row_i8_hp_perrow(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr) {
    constexpr size_t k_subblk_len = 32;
    GGML_ASSERT(blk_len == 256);

    constexpr size_t subblk_count                = 256 / k_subblk_len;
    int64_t          a_blk_stride                = q8_hp_blk_size(blk_len, true, true);
    int64_t          a_nrow_block_stride         = a_blk_stride * 4;
    int64_t          a_subblk_stride             = q8_hp_blk_size(k_subblk_len, false, false) * 4;
    size_t           vlenb                       = __riscv_vlenb();
    float            scale_temp[4][subblk_count] = { { 0.0f } };

    // The backend binds this cluster only; the 32-byte-vector path would write a
    // layout the kernel does not read, so refuse instead of producing garbage.
    GGML_ASSERT(vlenb == 128);

    for (size_t k = 0; k < count_k; k += blk_len, quant_a_ptr += a_nrow_block_stride) {
        _Float16 * a_sum_ptr = reinterpret_cast<_Float16 *>(quant_a_ptr + a_subblk_stride * subblk_count);
        _Float16 * scale_avg_ptr =
            reinterpret_cast<_Float16 *>(quant_a_ptr + a_nrow_block_stride - sizeof(_Float16) * 4);
        float scale_avg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (size_t kk = 0; kk < subblk_count; ++kk) {
            for (size_t r = 0; r < 4; ++r) {
                const float * a_src_ptr = a_ptr + r * count_k + k + kk * k_subblk_len;

                size_t       vl      = __riscv_vsetvl_e32m1(k_subblk_len);
                vfloat32m1_t v_a     = __riscv_vle32_v_f32m1(a_src_ptr, vl);
                vfloat32m1_t v_a_abs = __riscv_vfabs_v_f32m1(v_a, vl);

                vfloat32m1_t tmp       = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                vfloat32m1_t v_a_max   = __riscv_vfredmax_vs_f32m1_f32m1(v_a_abs, tmp, vl);
                float        max_abs_a = __riscv_vfmv_f_s_f32m1_f32(v_a_max);

                scale_temp[r][kk] = max_abs_a / ((1 << 7) - 1);
                scale_avg[r] += scale_temp[r][kk];
            }
        }

        float scale_factor[4];
        for (size_t r = 0; r < 4; ++r) {
            scale_avg[r] /= subblk_count;
            scale_factor[r]  = scale_avg[r] ? 1.0f / scale_avg[r] : 0.0f;
            scale_avg_ptr[r] = static_cast<_Float16>(scale_avg[r]);
        }

        for (size_t kk = 0; kk < subblk_count; ++kk) {
            uint8_t *  a_subblk_base = quant_a_ptr + kk * a_subblk_stride;
            _Float16 * scale_a_ptr   = reinterpret_cast<_Float16 *>(a_subblk_base);
            int8_t *   quant_a_blk   = reinterpret_cast<int8_t *>(a_subblk_base + sizeof(_Float16) * 4);

            for (size_t r = 0; r < 4; ++r) {
                const float * a_src_ptr = a_ptr + r * count_k + k + kk * k_subblk_len;

                size_t       vl          = __riscv_vsetvl_e32m1(k_subblk_len);
                vfloat32m1_t v_a         = __riscv_vle32_v_f32m1(a_src_ptr, vl);
                float        rep_scale_a = scale_temp[r][kk] ? 1.0f / scale_temp[r][kk] : 0.0f;
                scale_a_ptr[r]           = static_cast<_Float16>(scale_temp[r][kk] * scale_factor[r]);

                vfloat32m1_t v_a_scale    = __riscv_vfmul_vf_f32m1(v_a, rep_scale_a, vl);
                vint16mf2_t  v_a_quant    = __riscv_vfncvt_x_f_w_i16mf2(v_a_scale, vl);
                vint8mf4_t   v_a_quant_i8 = __riscv_vncvt_x_x_w_i8mf4(v_a_quant, vl);

                vint16m1_t tmp_sum = __riscv_vmv_v_x_i16m1(0, vl);
                vint16m1_t v_a_sum = __riscv_vwredsum_vs_i8mf4_i16m1(v_a_quant_i8, tmp_sum, vl);
                int16_t    a_sum   = __riscv_vmv_x_s_i16m1_i16(v_a_sum);
                a_sum_ptr[r * subblk_count + kk] =
                    static_cast<_Float16>(-a_sum) * static_cast<_Float16>(8.0f);

                __riscv_vse8_v_i8mf4(quant_a_blk + r * k_subblk_len, v_a_quant_i8, vl);
            }
        }
    }
}

// Byte-for-byte equivalence check: pack four synthetic rows with the per-row
// four-row packer and with four separate single-row packs, then compare every
// scale, every a_sum and every payload byte.
void quantize_a_4row_i8_hp_perrow_check() {
    constexpr size_t K        = 256;
    constexpr size_t nk       = 3;   // three K256 superblocks
    constexpr size_t k_subblk = 32;
    constexpr size_t nsub     = K / k_subblk;

    std::vector<float> src(4 * nk * K);
    for (size_t i = 0; i < src.size(); ++i) {
        // Deterministic, bounded, and deliberately different per row so the
        // per-row max differs between rows - a flat input would let a shared
        // max pass.
        src[i] = std::sin((float) i * 0.37f) * (1.0f + 0.25f * (float) ((i / (nk * K)) % 4));
    }

    std::vector<uint8_t> ref(4 * nk * 290, 0);
    for (size_t r = 0; r < 4; ++r) {
        quantize_a_row_i8_hp(K, src.data() + r * nk * K, nk * K, ref.data() + r * nk * 290);
    }

    std::vector<uint8_t> got(4 * nk * 290, 0);
    quantize_a_4row_i8_hp_perrow(K, src.data(), nk * K, got.data());

    size_t bad_scale = 0, bad_sum = 0, bad_payload = 0, bad_avg = 0;
    for (size_t b = 0; b < nk; ++b) {
        for (size_t r = 0; r < 4; ++r) {
            const uint8_t * r_row = ref.data() + (r * nk + b) * 290;
            const uint8_t * g_row = got.data() + b * 1160;

            for (size_t kk = 0; kk < nsub; ++kk) {
                if (memcmp(r_row + kk * 34, g_row + kk * 136 + r * 2, 2) != 0) {
                    bad_scale++;
                }
                if (memcmp(r_row + kk * 34 + 2, g_row + kk * 136 + 8 + r * 32, 32) != 0) {
                    bad_payload++;
                }
                if (memcmp(r_row + nsub * 34 + kk * 2, g_row + nsub * 136 + r * 16 + kk * 2, 2) != 0) {
                    bad_sum++;
                }
            }
            if (memcmp(r_row + 290 - 2, g_row + 1160 - 8 + r * 2, 2) != 0) {
                bad_avg++;
            }
        }
    }

    fprintf(stderr,
            "[hp-4row] perrow check: scales_bad=%zu payload_bad=%zu asum_bad=%zu avg_bad=%zu (%s)\n",
            bad_scale, bad_payload, bad_sum, bad_avg,
            (bad_scale | bad_payload | bad_sum | bad_avg) ? "FAIL" : "OK");
    fflush(stderr);
}
// HP_4ROW_PERROR_END
'''

HDR_ANCHOR = "void quantize_a_4row_i8_hp(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);"

HDR_NEW = HDR_ANCHOR + """
void quantize_a_4row_i8_hp_perrow(size_t blk_len, const float * a_ptr, size_t count_k, uint8_t * quant_a_ptr);
void quantize_a_4row_i8_hp_perrow_check();"""


DISPATCH_FILE = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime2_kernels.cpp"
# The `if (count_m >= 4)` dispatch repeats in six kernels, so locate the hook by
# the hp function's own signature rather than the shared dispatch line.
DISPATCH_FUNC = "size_t gemm_kernel_i8i4_hp("
DISPATCH_LINE = "    if (count_m >= 4) {"
HOOK = """    if (getenv("SPACEMIT_HP_4ROW_CHECK") != nullptr) {
        quantize_a_4row_i8_hp_perrow_check();
        exit(0);
    }
"""


def _install_hook(d):
    f = d.find(DISPATCH_FUNC)
    assert f >= 0, "hp entry not found"
    p = d.find(DISPATCH_LINE, f)
    assert p > f, "dispatch line not found after hp entry"
    return d[:p] + HOOK + d[p:]


def apply():
    s = open(SRC).read()
    if "HP_4ROW_PERROR_BEGIN" in s:
        print("already applied")
        return
    assert s.count(FUNC_ANCHOR) == 1, s.count(FUNC_ANCHOR)
    s = s.replace(FUNC_ANCHOR, NEW_FUNC + "\n" + FUNC_ANCHOR)
    open(SRC, "w").write(s)

    h = open(HDR).read()
    assert h.count(HDR_ANCHOR) == 1
    h = h.replace(HDR_ANCHOR, HDR_NEW)
    open(HDR, "w").write(h)

    # Run the check from the kernel entry, not a static initialiser: the
    # SpacemiT dot instructions are only legal on the cores this backend binds.
    d = open(DISPATCH_FILE).read()
    if "SPACEMIT_HP_4ROW_CHECK" not in d:
        d = _install_hook(d)
        open(DISPATCH_FILE, "w").write(d)
    print("applied")


def revert():
    s = open(SRC).read()
    i = s.find("// HP_4ROW_PERROR_BEGIN")
    j = s.find("// HP_4ROW_PERROR_END")
    if i < 0:
        print("not applied")
        return
    s = s[:i] + s[j + len("// HP_4ROW_PERROR_END\n"):]
    open(SRC, "w").write(s)

    h = open(HDR).read()
    h = h.replace(HDR_NEW, HDR_ANCHOR)
    open(HDR, "w").write(h)

    d = open(DISPATCH_FILE).read()
    d = d.replace(HOOK, "")
    open(DISPATCH_FILE, "w").write(d)
    print("reverted")


if __name__ == "__main__":
    if "--revert" in sys.argv:
        revert()
    else:
        apply()
