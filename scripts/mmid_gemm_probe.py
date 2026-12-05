#!/usr/bin/env python3
"""Report which GEMM entry points MUL_MAT_ID actually reaches, and with how many rows.

`gemm_kernel_i8i4_hp` dispatches to `gemm_kernel_i8i4_hp_m4` whenever `count_m >= 4` and
to the single-row `_m1` otherwise, returning the row count it consumed. Whether MoE
prefill ever gets there is decided at runtime by three things that differ from MUL_MAT:

  - the traits instance: expert weights are `ne[0] = 2048`, divisible by 256, so Q4_0
    resolves to `q4_0_32x256_q8_0` with `INTER_SIZE = 256`;
  - `moe_gemm_kernel_m2` is only assigned in the `INTER_SIZE != 256` branch, so the
    two-row MoE kernel is unset for this model;
  - the row-group loop passes `count_m = 1` explicitly in its scalar fallback.

The last point is the one that matters: if every call is single-row, the m4 engine path
that MUL_MAT uses is idle for MoE and the 125.6 GMAC/s is a single-row rate.

Prints one line per distinct (path, count_m) at process exit. `MMID_GEMM_DEBUG=1`.
Usage: mmid_gemm_probe.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

DECL_ANCHOR = "class tensor_traits_base : public ggml::cpu::tensor_traits {"

DECL = """// MMID_GEMM_PROBE_DECL_BEGIN (see mmid_gemm_probe.py)
namespace {

const bool g_mmid_gemm_on = [] {
    const char * s = getenv("MMID_GEMM_DEBUG");
    return s != nullptr && atoi(s) != 0;
}();

struct mmid_gemm_slot {
    const char * path    = "";
    int          count_m = 0;
    uint64_t     calls   = 0;
};

struct mmid_gemm_state {
    mmid_gemm_slot slots[16] = {};
    int            n         = 0;

    void note(const char * path, int count_m) {
        for (int i = 0; i < n; ++i) {
            if (slots[i].count_m == count_m && slots[i].path == path) {
                slots[i].calls += 1;
                return;
            }
        }
        if (n < 16) {
            slots[n].path    = path;
            slots[n].count_m = count_m;
            slots[n].calls   = 1;
            n += 1;
        }
    }

    ~mmid_gemm_state() {
        if (!g_mmid_gemm_on) {
            return;
        }
        for (int i = 0; i < n; ++i) {
            fprintf(stderr, "MMID_GEMM path=%s count_m=%d calls=%llu\\n", slots[i].path, slots[i].count_m,
                    (unsigned long long) slots[i].calls);
        }
    }
};

mmid_gemm_state g_mmid_gemm_state;

}  // namespace
// MMID_GEMM_PROBE_DECL_END

class tensor_traits_base : public ggml::cpu::tensor_traits {"""

# The scalar per-row call in the MoE row-group loop.
OLD_CALL = """                            gemm_kernel(
                                b_blk_len, quant_a_tile_buffer, src0_cur, b_col_zp,
                                (float *) ((char *) dst->data + (row_mapping_0.i1 * nb1 + row_mapping_0.i2 * nb2)) +
                                    src0_cur_start,
                                1, src0_cur_end - src0_cur_start, b_k_blks, ne01);"""

NEW_CALL = """                            if (g_mmid_gemm_on) {
                                g_mmid_gemm_state.note("mmid_row", 1);
                            }
                            gemm_kernel(
                                b_blk_len, quant_a_tile_buffer, src0_cur, b_col_zp,
                                (float *) ((char *) dst->data + (row_mapping_0.i1 * nb1 + row_mapping_0.i2 * nb2)) +
                                    src0_cur_start,
                                1, src0_cur_end - src0_cur_start, b_k_blks, ne01);"""

OLD_M2CHECK = """                        if (moe_gemm_kernel_m2 != nullptr) {
                            for (; iir1 < (ir1 + quant_a_tile_size - 1); iir1 += 2, quant_a_tile_buffer += 2 * nbw1) {"""

NEW_M2CHECK = """                        if (g_mmid_gemm_on) {
                            static bool reported = false;
                            if (!reported) {
                                reported = true;
                                fprintf(stderr, "MMID_GEMM moe_m2_set=%d\\n", moe_gemm_kernel_m2 != nullptr ? 1 : 0);
                            }
                        }
                        if (moe_gemm_kernel_m2 != nullptr) {
                            for (; iir1 < (ir1 + quant_a_tile_size - 1); iir1 += 2, quant_a_tile_buffer += 2 * nbw1) {"""


def main():
    src = open(SRC).read()
    if "--revert" in sys.argv:
        src = src.replace(NEW_CALL, OLD_CALL, 1)
        src = src.replace(NEW_M2CHECK, OLD_M2CHECK, 1)
        if "MMID_GEMM_PROBE_DECL_BEGIN" in src:
            i = src.index("// MMID_GEMM_PROBE_DECL_BEGIN")
            e = "// MMID_GEMM_PROBE_DECL_END\n\n"
            j = src.index(e) + len(e)
            src = src[:i] + src[j:]
        src = src.replace('#include "traits.h"\n\n#include <cstdlib>\n', '#include "traits.h"\n', 1)
        open(SRC, "w").write(src)
        print("gemm probe removed")
        return 0

    if "MMID_GEMM_PROBE_DECL_BEGIN" in src:
        print("already applied")
        return 0
    for name, a in (("decl", DECL_ANCHOR), ("call", OLD_CALL), ("m2", OLD_M2CHECK)):
        if src.count(a) != 1:
            print("anchor %s count %d" % (name, src.count(a)))
            return 1
    src = src.replace(DECL_ANCHOR, DECL, 1)
    src = src.replace(OLD_CALL, NEW_CALL, 1)
    src = src.replace(OLD_M2CHECK, NEW_M2CHECK, 1)
    if "#include <cstdlib>" not in src:
        src = src.replace('#include "traits.h"\n', '#include "traits.h"\n\n#include <cstdlib>\n', 1)
    open(SRC, "w").write(src)
    print("gemm probe applied")
    return 0


sys.exit(main())
