"""Does hp_m4 honour per-row scales, or only row 0's?

`hp_bench.py` notes that hp_m4 "reads only row 0's scales, so the packed numbers
are meaningless". That was inferred from the asm: `flh fa0, 0(t6)` and
`flh fa1, 64(t2)` read offset 0 only, and `fmul.h fa2, fa0, 16.0` derives the
second row group's scale from the first.

Whether that makes the kernel unusable for MoE is a measurement, not an
inference. `hp_4row_perrow.py` packs four rows with each row's own scale,
byte-identical to four single-row packs (verified). So: pack four rows that way,
run hp_m4 with count_m=4, and compare against four separate hp_m1 calls on the
same rows. If the outputs agree bit for bit, the kernel already applies four
scales correctly and only the call site needs changing. If they do not, the
inner loop has to be restructured, which is a different and larger job.

The check lives in ime2_kernels.cpp because that is the only translation unit
that sees both the kernel and the RVV packers.

Usage: hp_4row_gemm_check.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime2_kernels.cpp"

MARK_BEGIN = "// HP_4ROW_GEMM_BEGIN"
MARK_END = "// HP_4ROW_GEMM_END"

CHECK = r'''// HP_4ROW_GEMM_BEGIN (see hp_4row_gemm_check.py, FINDINGS 60.5)
//
// Compares four-row (count_m = 4) against four single-row (count_m = 1) calls
// on identical data, with A packed by the per-row-scale packer.
//
// A is packed twice: four independent single-row blocks for the m1 reference,
// and the four-row interleaved block for m4. The packer equality check proves
// those two encodings carry the same per-row numbers, so any output difference
// here is the kernel, not the packing.
void hp_4row_gemm_check() {
    constexpr size_t K      = 256;
    constexpr size_t nk     = 2;   // K256 superblocks
    constexpr size_t ntiles = 2;   // N32 tiles, so count_n = 64

    const size_t count_n = ntiles * 32;

    // Four rows with deliberately different magnitudes, so a kernel sharing
    // row 0's scale across the four would produce visibly wrong rows 1..3.
    std::vector<float> src(4 * nk * K);
    for (size_t r = 0; r < 4; ++r) {
        for (size_t i = 0; i < nk * K; ++i) {
            src[r * nk * K + i] = std::sin((float) (i * 0.31 + r * 1.7)) * (0.25f + 2.0f * (float) r);
        }
    }

    // B: ntiles x nk superblocks, each 8 x (64B fp16 scales + 512B q4 payload),
    // in the tile-then-k order the kernel indexes: (ni * k_blks + ki) * 8 * 576.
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

    // Reference: four single-row packs, four m1 calls.
    std::vector<float>   ref(4 * count_n, 0.0f);
    std::vector<uint8_t> a1(nk * 290, 0);
    for (size_t r = 0; r < 4; ++r) {
        spacemit_kernels::rvv::quantize_a_row_i8_hp(K, src.data() + r * nk * K, nk * K, a1.data());
        gemm_kernel_i8i4_hp(K, a1.data(), b.data(), nullptr, ref.data() + r * count_n, 1, count_n, nk, count_n);
    }

    // Four-row: per-row pack, one m4 call writing four rows at ldc = count_n.
    std::vector<uint8_t> a4(nk * 1160, 0);
    spacemit_kernels::rvv::quantize_a_4row_i8_hp_perrow(K, src.data(), nk * K, a4.data());
    std::vector<float> got(4 * count_n, 0.0f);
    gemm_kernel_i8i4_hp(K, a4.data(), b.data(), nullptr, got.data(), 4, count_n, nk, count_n);

    size_t bad_rows[4] = { 0, 0, 0, 0 };
    double max_rel[4]  = { 0.0, 0.0, 0.0, 0.0 };
    for (size_t r = 0; r < 4; ++r) {
        for (size_t i = 0; i < count_n; ++i) {
            const float x = ref[r * count_n + i];
            const float y = got[r * count_n + i];
            if (memcmp(&x, &y, sizeof(float)) != 0) {
                bad_rows[r]++;
                const double d = std::fabs((double) x - (double) y);
                const double s = std::fabs((double) x) > 1e-9 ? std::fabs((double) x) : 1e-9;
                if (d / s > max_rel[r]) {
                    max_rel[r] = d / s;
                }
            }
        }
    }

    fprintf(stderr, "[hp-4row] gemm check: bad=[%zu %zu %zu %zu] of %zu  maxrel=[%.3g %.3g %.3g %.3g] (%s)\n",
            bad_rows[0], bad_rows[1], bad_rows[2], bad_rows[3], count_n,
            max_rel[0], max_rel[1], max_rel[2], max_rel[3],
            (bad_rows[0] | bad_rows[1] | bad_rows[2] | bad_rows[3]) ? "M4-DIFFERS" : "OK");
    fflush(stderr);
}
// HP_4ROW_GEMM_END
'''

HOOK_OLD = """    if (getenv("SPACEMIT_HP_4ROW_CHECK") != nullptr) {"""
HOOK_NEW = """    if (getenv("SPACEMIT_HP_4ROW_GEMM") != nullptr) {
        hp_4row_gemm_check();
        exit(0);
    }
    if (getenv("SPACEMIT_HP_4ROW_CHECK") != nullptr) {"""

INC_OLD = "#include <stdexcept>"
INC_NEW = "#include <stdexcept>\n#include <vector>"


def apply():
    s = open(SRC).read()
    if MARK_BEGIN in s:
        print("already applied")
        return
    assert s.count(INC_OLD) == 1
    s = s.replace(INC_OLD, INC_NEW)
    i = s.find(HOOK_OLD)
    assert i > 0, "perrow hook not found; run hp_4row_perrow.py first"
    # Insert before the enclosing function definition, not inside its body.
    j = s.rfind("size_t gemm_kernel_i8i4_hp(", 0, i)
    assert 0 < j < i, "hp entry not found"
    s = s[:j] + CHECK + "\n" + s[j:]
    open(SRC, "w").write(s)
    print("applied")


def revert():
    s = open(SRC).read()
    i = s.find(MARK_BEGIN)
    j = s.find(MARK_END)
    if i < 0:
        print("not applied")
        return
    s = s[:i] + s[j + len(MARK_END) + 1:]
    s = s.replace(HOOK_NEW, HOOK_OLD)
    s = s.replace(INC_NEW, INC_OLD)
    open(SRC, "w").write(s)
    print("reverted")


if __name__ == "__main__":
    revert() if "--revert" in sys.argv else apply()
