#!/usr/bin/env python3
"""Count which of the two hp GEMM entry points run, and with what row count.

`gemm_kernel_i8i4_hp` picks `_m4` when `count_m >= 4` and `_m1` otherwise. Whether either
batched path is ever taken decides what the four-row layout has to look like, and the two
possibilities have opposite consequences for the plan in section 44.2:

  - if hp_m4 runs and the model's output still matches the reference, the kernel is
    bit-exact as written and a four-row packer can reuse it unchanged;
  - if hp_m4 never runs, it is unvalidated code, its "shared scale" appearance cannot be
    trusted, and batching needs its own numerics work first.

The probe counts a histogram of `count_m` in both functions and prints it at exit.
`MMID_M1M4_DEBUG=1`. Usage: hp_m1_m4_probe.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime2_kernels.cpp"

DECL_ANCHOR = """size_t gemm_kernel_i8i4_hp(size_t          blk_len,
                           const uint8_t * quant_a_ptr,"""

DECL = """// HP_M1M4_PROBE_BEGIN (see hp_m1_m4_probe.py)
namespace {

const bool g_hp_probe_on = [] {
    const char * s = getenv("MMID_M1M4_DEBUG");
    return s != nullptr && atoi(s) != 0;
}();

struct hp_probe_slot {
    const char * who = "";
    size_t       m   = 0;
    uint64_t     n   = 0;
};

struct hp_probe_state {
    hp_probe_slot slots[16] = {};
    int           n         = 0;

    void note(const char * who, size_t m) {
        for (int i = 0; i < n; ++i) {
            if (slots[i].m == m && slots[i].who == who) {
                slots[i].n += 1;
                return;
            }
        }
        if (n < 16) {
            slots[n].who = who;
            slots[n].m   = m;
            slots[n].n   = 1;
            n += 1;
        }
    }

    ~hp_probe_state() {
        if (!g_hp_probe_on) {
            return;
        }
        for (int i = 0; i < n; ++i) {
            fprintf(stderr, "HP_GEMM who=%s count_m=%zu calls=%llu\\n", slots[i].who, slots[i].m,
                    (unsigned long long) slots[i].n);
        }
    }
};

hp_probe_state g_hp_probe_state;

}  // namespace
// HP_M1M4_PROBE_END

size_t gemm_kernel_i8i4_hp(size_t          blk_len,
                           const uint8_t * quant_a_ptr,"""

OLD_DISPATCH = """    if (count_m >= 4) {
#if 0
        gemm_kernel_i8i4_hp_mrow_ref<4, 32>(blk_len, quant_a_ptr, quant_b_data, quant_b_zp, c_ptr, count_m, count_n,
                                            k_blks, ldc);
#else
        gemm_kernel_i8i4_hp_m4(blk_len, quant_a_ptr, quant_b_data, quant_b_zp, c_ptr, count_m, count_n, k_blks, ldc);
#endif
        return 4;
    } else {"""

NEW_DISPATCH = """    if (g_hp_probe_on) {
        g_hp_probe_state.note("hp", count_m);
    }
    if (count_m >= 4) {
#if 0
        gemm_kernel_i8i4_hp_mrow_ref<4, 32>(blk_len, quant_a_ptr, quant_b_data, quant_b_zp, c_ptr, count_m, count_n,
                                            k_blks, ldc);
#else
        gemm_kernel_i8i4_hp_m4(blk_len, quant_a_ptr, quant_b_data, quant_b_zp, c_ptr, count_m, count_n, k_blks, ldc);
#endif
        return 4;
    } else {"""


def main():
    src = open(SRC).read()
    if "--revert" in sys.argv:
        src = src.replace(NEW_DISPATCH, OLD_DISPATCH, 1)
        if "HP_M1M4_PROBE_BEGIN" in src:
            i = src.index("// HP_M1M4_PROBE_BEGIN")
            e = "// HP_M1M4_PROBE_END\n\n"
            j = src.index(e) + len(e)
            src = src[:i] + src[j:]
        open(SRC, "w").write(src)
        print("probe removed")
        return 0

    if "HP_M1M4_PROBE_BEGIN" in src:
        print("already applied")
        return 0
    if src.count(DECL_ANCHOR) != 1 or src.count(OLD_DISPATCH) != 1:
        print("anchors %d / %d" % (src.count(DECL_ANCHOR), src.count(OLD_DISPATCH)))
        return 1
    src = src.replace(DECL_ANCHOR, DECL, 1)
    src = src.replace(OLD_DISPATCH, NEW_DISPATCH, 1)
    if "#include <cstdlib>" not in src:
        src = src.replace("#include <cstdint>\n", "#include <cstdint>\n#include <cstdlib>\n", 1)
    open(SRC, "w").write(src)
    print("probe applied")
    return 0


sys.exit(main())
