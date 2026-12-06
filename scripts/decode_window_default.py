"""Make the decode expert window default to 64 once the bank can hold it.

Section 74 measured, at steady state, on the same boot and the same bit-exact
output:

    window 32   303.79 ms/token   3.29 tok/s   (miss 29466)
    window 64   172.63 ms/token   5.79 tok/s   (miss  7380)
    window 96   180.41 ms/token   5.54 tok/s   (miss  6465)

So 64 is the peak: 96 misses less but pays more in slot management than it saves on
the device. That leaves 64 useless unless someone exports three environment
variables, so this makes it the default.

Three changes:

1. `llama_model::moe_decode_window()` - unset now means "try 64", clamped to what
   the slot bank can actually hold, and left off when the bank cannot reach the old
   bank=32 baseline. A window that does not fit fails per layer at run time, so
   "off" is the safe fallback rather than a partial window.
2. `kMoeSlotBankRamBaseline` 32 -> 64. The RAM guard has to permit the resident
   set this now asks for: 40 layers * 64 slots * 1.69 MiB = 4.3 GiB.
3. The init log says what was actually resolved instead of only echoing the knob.

Explicit values are untouched: "0" is still off, "auto" is still bank/layers, and a
number is still that number.

Usage: decode_window_default.py [--revert]
"""
import sys

MODEL = "/home/bianbu/workspace/llama.cpp-omni/src/llama-model.cpp"
SLOT = "/home/bianbu/workspace/llama.cpp-omni/src/llama-moe-slot.cpp"

MARK = "MOE_WINDOW_DEFAULT_BEGIN"
MARK_END = "MOE_WINDOW_DEFAULT_END"

CAP_OLD = """        int32_t kMoeSlotBankRamBaseline = 32;"""
CAP_NEW = """        // 64, not 32: decode steady state at window 64 is 172.6 ms/token against
        // 303.8 at 32 (FINDINGS_V47 74), and 40 * 64 * 1.69 MiB = 4.3 GiB is what
        // that resident set costs. The guard exists to stop an accidental
        // multi-gigabyte allocation, not to forbid a measured one.
        int32_t kMoeSlotBankRamBaseline = 64;"""

WIN_OLD = """    const char * s = std::getenv("LLAMA_MOE_DECODE_WINDOW");
    if (!s || !*s) {
        return 0;                       // 未设置 = 关闭
    }
    const int32_t n_moe = pimpl->moe_experts->layer_count();
    if (n_moe <= 0) {
        return 0;
    }

    int32_t want;
    if (strcmp(s, "auto") == 0) {
        want = params.moe_slot_bank / n_moe;
    } else {"""

WIN_NEW = """    // MOE_WINDOW_DEFAULT_BEGIN
    const int32_t n_moe = pimpl->moe_experts->layer_count();
    if (n_moe <= 0) {
        return 0;
    }

    const char * s = std::getenv("LLAMA_MOE_DECODE_WINDOW");
    if (!s) {
        // 未设置时默认尝试 64。FINDINGS_V47 74：稳态 decode 在窗口 32 是
        // 303.8 ms/token，64 是 172.6，96 回退到 180.4（miss 更少但 pmgmt 更贵），
        // 所以 64 是峰值。
        //
        // 但只在这个 bank 真的装得下时才开：窗口装不下会让每层分配失败，
        // 那比不开更糟；装不到旧基线 32 的 bank 也保持关闭，避免把一个没测过的
        // 小窗口设成新默认。
        const int32_t fit  = params.moe_slot_bank / n_moe;
        const int32_t want = std::min<int32_t>(64, fit);
        if (want < 32) {
            return 0;
        }
        LLAMA_LOG_INFO("%s: MoE decode window defaults to %d (bank %d / %d layers, 64 measured best)\\n",
                __func__, (int) want, (int) params.moe_slot_bank, (int) n_moe);
        return want;
    }
    if (!*s) {
        return 0;                       // 显式空串 = 关闭
    }
    // MOE_WINDOW_DEFAULT_END

    int32_t want;
    if (strcmp(s, "auto") == 0) {
        want = params.moe_slot_bank / n_moe;
    } else {"""


def apply():
    s = open(MODEL).read()
    if MARK in s:
        print("already applied")
        return 0
    assert s.count(WIN_OLD) == 1, "decode window block not unique (%d)" % s.count(WIN_OLD)
    assert s.count(CAP_OLD) == 1, "bank cap line not unique (%d)" % s.count(CAP_OLD)
    s = s.replace(CAP_OLD, CAP_NEW, 1)
    s = s.replace(WIN_OLD, WIN_NEW, 1)
    open(MODEL, "w").write(s)
    print("applied: window defaults to 64 when the bank fits, RAM cap 32 -> 64")
    return 0


def revert():
    s = open(MODEL).read()
    if MARK not in s:
        print("not applied")
        return 0
    s = s.replace(WIN_NEW, WIN_OLD, 1)
    s = s.replace(CAP_NEW, CAP_OLD, 1)
    open(MODEL, "w").write(s)
    residue = [t for t in (MARK, "measured best", "64, not 32") if t in s]
    assert not residue, "residue survived revert: %r" % (residue,)
    print("reverted, no residue")
    return 0


sys.exit(revert() if "--revert" in sys.argv else apply())
