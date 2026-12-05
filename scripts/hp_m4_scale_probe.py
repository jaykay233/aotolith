"""Try per-row scales in the hp_m4 dot-product path, oracle = 4x hp_m1.

Section 70 established two things: the A layout stores one subblock scale per row
at the base of each K32 subblock (`t6`, four contiguous halfwords, payload starts
at `t6+8`), and the four-row asm currently manufactures row 1's scale as
`row0 * 16` instead of reading it.

The correction pass (`a_sum`) is already per row - `flh ft1, 0(t2)` /
`16(t2)` / `32(t2)` / `48(t2)` - so the only group-shared scale left is the pair
feeding the `vmadotsu.hp` scale operand:

    flh      fa0, 0(t6)
    fmul.h   fa2, fa0, %[HP16]
    vfmul.vf v16, v12, fa0
    vfmul.vf v17, v12, fa2
    vpack.vv v0, v17, v16, 3

The mapping from slots of `v0` to rows is what this measures. Variants differ
only in how `fa2` is produced, so any change in rows 1..3 at fixed row 0 is the
effect of that slot.

    base     row0*16        (what ships today)
    read1    2(t6)          row 1's own scale
    swap     row0*16 stays, but vpack operands swap so slot order flips

Each variant is built and run against the same oracle, so the numbers are
directly comparable. Row 0 must stay bit-exact in every variant; if it moves,
the edit disturbed the lane order rather than the scale.

Usage: hp_m4_scale_probe.py <variant> [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime2_kernels.cpp"

MARK_BEGIN = "// HP_M4_SCALE_PROBE_BEGIN"
MARK_END = "// HP_M4_SCALE_PROBE_END"

# The pass-1 scale construction, exactly as it appears in hp_m4.
BASE = '''                "flh            fa0,   0(t6)              \\n\\t"'''
BASE_FULL = '''                "flh            fa0,   0(t6)              \\n\\t"  // ascale_fp16'''
MUL_BASE = '''                "fmul.h         fa2, fa0, %[HP16]         \\n\\t"'''

VARIANTS = {
    # row 1's own subblock scale instead of row0 * 16
    "read1": (
        '''                "fmul.h         fa2, fa0, %[HP16]         \\n\\t"''',
        '''                "flh            fa2,   2(t6)              \\n\\t"''',
    ),
}

PROBE = r'''// HP_M4_SCALE_PROBE_BEGIN (see hp_m4_scale_probe.py)
void hp_m4_scale_probe() {
    static std::atomic<int> claimed{0};
    if (claimed.fetch_add(1) != 0) {
        return;
    }
    constexpr size_t K      = 256;
    constexpr size_t nk     = 2;
    constexpr size_t count_n = 64;

    std::vector<float> src(4 * nk * K);
    for (size_t r = 0; r < 4; ++r) {
        for (size_t i = 0; i < nk * K; ++i) {
            src[r * nk * K + i] = std::sin((float) (i * 0.31 + r * 1.7)) * (0.25f + 2.0f * (float) r);
        }
    }

    std::vector<uint8_t> b(nk * 2 * 8 * 576, 0);
    for (size_t ni = 0; ni < 2; ++ni) {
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

    // Oracle: four single-row packs, four single-row kernels.
    std::vector<float>   ref(4 * count_n, 0.0f);
    std::vector<uint8_t> a1(nk * 290, 0);
    for (size_t r = 0; r < 4; ++r) {
        spacemit_kernels::rvv::quantize_a_row_i8_hp(K, src.data() + r * nk * K, nk * K, a1.data());
        gemm_kernel_i8i4_hp_m1(K, a1.data(), b.data(), nullptr, ref.data() + r * count_n, 1, count_n, nk, count_n);
    }

    std::vector<uint8_t> a4(nk * 1160, 0);
    spacemit_kernels::rvv::quantize_a_4row_i8_hp_perrow(K, src.data(), nk * K, a4.data());
    std::vector<float> got(4 * count_n, 0.0f);
    gemm_kernel_i8i4_hp_m4(K, a4.data(), b.data(), nullptr, got.data(), 4, count_n, nk, count_n);

    for (size_t r = 0; r < 4; ++r) {
        size_t bad = 0;
        double mx  = 0.0;
        for (size_t i = 0; i < count_n; ++i) {
            const float x = ref[r * count_n + i];
            const float y = got[r * count_n + i];
            if (memcmp(&x, &y, sizeof(float)) != 0) {
                bad++;
                const double d = std::fabs((double) x - (double) y);
                const double s = std::fabs((double) x) > 1e-9 ? std::fabs((double) x) : 1e-9;
                if (d / s > mx) {
                    mx = d / s;
                }
            }
        }
        fprintf(stderr, "[scale-probe] %s row%zu bad=%zu of %zu  maxrel=%.3g  ref=%.6g got=%.6g\n",
                HP_M4_SCALE_PROBE_TAG, r, bad, count_n, mx, ref[r * count_n], got[r * count_n]);
    }
    fflush(stderr);
    exit(0);
}
// HP_M4_SCALE_PROBE_END
'''

HOOK_OLD = """    if (getenv("SPACEMIT_HP_4ROW_CHECK") != nullptr) {"""
HOOK_NEW = """    if (getenv("SPACEMIT_HP_M4_SCALE_PROBE") != nullptr) {
        hp_m4_scale_probe();
        exit(0);
    }
    if (getenv("SPACEMIT_HP_4ROW_CHECK") != nullptr) {"""


def find_m4_bounds(s):
    i = s.find("void gemm_kernel_i8i4_hp_m4(size_t")
    assert i > 0, "hp_m4 not found"
    j = s.find("\n}\n", i)
    assert j > i
    return i, j


def apply(variant):
    s = open(SRC).read()
    if MARK_BEGIN in s or "HP_M4_SCALE_PROBE" in s:
        print("already applied; revert first")
        return 1
    if variant not in VARIANTS:
        print("unknown variant:", variant, "known:", ", ".join(VARIANTS))
        return 1

    old, new = VARIANTS[variant]
    # hp_m4 carries two paths, with-zp and no-zp, and both build the scale pair
    # the same way. Both have to move together or the A/B compares a mixed kernel.
    i, j = find_m4_bounds(s)
    body = s[i:j]
    n = body.count(old)
    if n == 0:
        print("scale construction not found in hp_m4")
        return 1
    body = body.replace(old, new)
    print("  patched %d site(s) inside hp_m4" % n)
    s = s[:i] + body + s[j:]

    # Tag the report with the variant name only where the oracle is unaffected.
    probe = PROBE.replace("HP_M4_SCALE_PROBE_TAG", '"%s"' % variant)

    assert s.count(HOOK_OLD) == 1, "hp 4row hook not found"
    s = s.replace(HOOK_OLD, HOOK_NEW)
    k = s.find("size_t gemm_kernel_i8i4_hp(size_t          blk_len,")
    assert k > 0, "hp entry not found"
    s = s[:k] + probe + "\n" + s[k:]

    s = s.replace("#include <stdexcept>", "#include <stdexcept>\n#include <vector>\n#include <atomic>", 1)
    open(SRC, "w").write(s)
    print("applied variant:", variant)
    return 0


def revert():
    # Undo BOTH halves of the edit: the inserted probe body and the asm
    # substitution in hp_m4. Slicing between the markers alone leaves the
    # substitution in place, which silently changes four rows of every four-row
    # GEMM - that produced a full session of garbage output once already
    # (FINDINGS 72). So restore from the markers *and* put the original line back,
    # then assert the file has no probe residue at all.
    s = open(SRC).read()
    if MARK_BEGIN not in s and "HP_M4_SCALE_PROBE" not in s and "flh            fa2,   2(t6)" not in s:
        print("not applied")
        return
    if MARK_BEGIN in s:
        i = s.find(MARK_BEGIN)
        j = s.find(MARK_END)
        s = s[:i] + s[j + len(MARK_END) + 1:]
    s = s.replace(HOOK_NEW, HOOK_OLD)
    s = s.replace("#include <stdexcept>\n#include <vector>\n#include <atomic>", "#include <stdexcept>", 1)
    for variant in VARIANTS.values():
        s = s.replace(variant[1], variant[0])
    open(SRC, "w").write(s)
    residue = [t for t in (MARK_BEGIN, "HP_M4_SCALE_PROBE", "flh            fa2,   2(t6)")
               if t in s]
    assert not residue, "probe residue survived revert: %r" % (residue,)
    print("reverted")


if __name__ == "__main__":
    if "--revert" in sys.argv:
        revert()
    else:
        args = [a for a in sys.argv[1:] if not a.startswith("-")]
        sys.exit(apply(args[0] if args else "read1"))
