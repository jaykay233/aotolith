"""Make the MoE slot-bank RAM cap configurable instead of a hardcoded 32/layer.

The cap at llama-model.cpp:1252 is what limits the decode window to 32 slots per
layer, i.e. a four-token horizon against 8 experts per layer. Whether a longer
horizon pays is a real question, because the slot bank is not free cache: section
65 showed it moves traffic from the page cache (5.0 GB/s) to the device (0.86
GB/s), so a bigger bank buys fewer misses but a smaller page cache.

Hardcoding a new number would mean a rebuild per data point, so the cap reads
LLAMA_MOE_SLOT_BANK_CAP with 32 as the default. Behaviour without the variable is
unchanged, so every existing result still reproduces.

Usage: moe_bank_cap.py [--revert]
"""
import sys

P = "/home/bianbu/workspace/llama.cpp-omni/src/llama-model.cpp"

OLD = """        constexpr int32_t kMoeSlotBankRamBaseline = 32;"""
NEW = """        // MOE_BANK_CAP_BEGIN
        // Cap in slots per layer. Default 32 preserves the original behaviour;
        // LLAMA_MOE_SLOT_BANK_CAP lifts it for experiments. Section 65 showed the
        // bank is not free cache, it relocates traffic from the page cache to the
        // device, so the right cap is a measurement rather than a constant.
        int32_t kMoeSlotBankRamBaseline = 32;
        if (const char * cap_env = std::getenv("LLAMA_MOE_SLOT_BANK_CAP")) {
            const int32_t cap_val = (int32_t) std::atoi(cap_env);
            if (cap_val >= 32) {
                kMoeSlotBankRamBaseline = cap_val;
            }
        }
        // MOE_BANK_CAP_END"""


def apply():
    s = open(P).read()
    if "MOE_BANK_CAP_BEGIN" in s:
        print("already applied")
        return
    assert s.count(OLD) == 1
    open(P, "w").write(s.replace(OLD, NEW))
    print("applied")


def revert():
    s = open(P).read()
    if "MOE_BANK_CAP_BEGIN" not in s:
        print("not applied")
        return
    assert s.count(NEW) == 1
    open(P, "w").write(s.replace(NEW, OLD))
    print("reverted")


if __name__ == "__main__":
    revert() if "--revert" in sys.argv else apply()
