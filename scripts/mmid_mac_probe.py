#!/usr/bin/env python3
"""Count the MACs `MUL_MAT_ID` actually performs, grouped by weight shape.

The op profile reports 240 `MUL_MAT_ID` calls at 10k, which is six per layer. Two
decompositions both produce six and they disagree by 1.8x on total MACs:

  (a) two routed MoE blocks per layer, 3 GEMMs each
  (b) one routed MoE block plus one shared expert per layer, 3 GEMMs each

The model has `expert_shared_feed_forward_length = 512`, so (b) is plausible, and the
routed and shared terms differ by the number of ids (`8` against `1`). Rather than infer
which, accumulate the product the kernel is actually asked for:

    MACs = total (token, expert) pairs * ne00 * ne01

`total (token, expert) pairs` is exactly `valid_act_count[0]`, which the op already
computes for the row grouping, so this counts what the GEMM loop is handed.

Gated by `MMID_MAC_DEBUG=1` and printed once at process exit, so it adds nothing to a
normal run. Usage: mmid_mac_probe.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

ANCHOR = """            valid_ep_count[0]  = valid_ep_count_t;
            valid_act_count[0] = valid_act_count_t;
        }
"""

PROBE = """            valid_ep_count[0]  = valid_ep_count_t;
            valid_act_count[0] = valid_act_count_t;

            // MMID_MAC_PROBE_BEGIN (see mmid_mac_probe.py)
            if (g_mmid_mac_on) {
                g_mmid_mac_note(valid_act_count_t, ne00, ne01, n_ids);
            }
            // MMID_MAC_PROBE_END
        }
"""

DECL_ANCHOR = "class tensor_traits_base : public ggml::cpu::tensor_traits {"

DECL = """// MMID_MAC_PROBE_DECL_BEGIN (see mmid_mac_probe.py)
// File-scope so the counters and the destructor are shared by every
// tensor_traits instantiation rather than duplicated per specialisation.
namespace {

const bool g_mmid_mac_on = [] {
    const char * s = getenv("MMID_MAC_DEBUG");
    return s != nullptr && atoi(s) != 0;
}();

struct mmid_mac_slot {
    uint64_t macs  = 0;
    uint64_t calls = 0;
    uint64_t ne00  = 0;
    uint64_t ne01  = 0;
    uint64_t n_ids = 0;
};

struct mmid_mac_state {
    mmid_mac_slot slots[8] = {};
    int           n        = 0;

    void note(uint64_t macs, uint64_t a, uint64_t b, uint64_t ids) {
        for (int i = 0; i < n; ++i) {
            if (slots[i].ne00 == a && slots[i].ne01 == b && slots[i].n_ids == ids) {
                slots[i].macs  += macs;
                slots[i].calls += 1;
                return;
            }
        }
        if (n < 8) {
            slots[n].macs  = macs;
            slots[n].calls = 1;
            slots[n].ne00  = a;
            slots[n].ne01  = b;
            slots[n].n_ids = ids;
            n += 1;
        }
    }

    ~mmid_mac_state() {
        if (!g_mmid_mac_on || n == 0) {
            return;
        }
        uint64_t total = 0;
        for (int i = 0; i < n; ++i) {
            total += slots[i].macs;
        }
        for (int i = 0; i < n; ++i) {
            const mmid_mac_slot & s = slots[i];
            fprintf(stderr,
                    "MMID_MAC ne00=%llu ne01=%llu n_ids=%llu calls=%llu macs=%.3f GMAC share=%.1f%%\\n",
                    (unsigned long long) s.ne00, (unsigned long long) s.ne01,
                    (unsigned long long) s.n_ids, (unsigned long long) s.calls,
                    s.macs / 1e9, total ? 100.0 * (double) s.macs / (double) total : 0.0);
        }
        fprintf(stderr, "MMID_MAC total=%.3f GMAC\\n", total / 1e9);
    }
};

mmid_mac_state g_mmid_mac_state;

void g_mmid_mac_note(int64_t pairs, int64_t ne00, int64_t ne01, int64_t n_ids) {
    g_mmid_mac_state.note((uint64_t) pairs * (uint64_t) ne00 * (uint64_t) ne01, (uint64_t) ne00,
                          (uint64_t) ne01, (uint64_t) n_ids);
}

}  // namespace
// MMID_MAC_PROBE_DECL_END

class tensor_traits_base : public ggml::cpu::tensor_traits {"""


def main():
    src = open(SRC).read()
    if "--revert" in sys.argv:
        src = src.replace(PROBE, ANCHOR, 1)
        if "MMID_MAC_PROBE_DECL_BEGIN" in src:
            i = src.index("// MMID_MAC_PROBE_DECL_BEGIN")
            e = "// MMID_MAC_PROBE_DECL_END\n\n"
            j = src.index(e) + len(e)
            src = src[:i] + src[j:]
        open(SRC, "w").write(src)
        print("mac probe removed")
        return 0

    if "MMID_MAC_PROBE_DECL_BEGIN" in src:
        print("already applied")
        return 0
    if src.count(ANCHOR) != 1 or src.count(DECL_ANCHOR) != 1:
        print("anchors %d / %d" % (src.count(ANCHOR), src.count(DECL_ANCHOR)))
        return 1
    src = src.replace(DECL_ANCHOR, DECL, 1)
    src = src.replace(ANCHOR, PROBE, 1)
    if "#include <cstdlib>" not in src:
        src = src.replace('#include "traits.h"\n', '#include "traits.h"\n\n#include <cstdlib>\n', 1)
    open(SRC, "w").write(src)
    print("mac probe applied")
    return 0


sys.exit(main())
