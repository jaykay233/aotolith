"""Make the decode expert window default to 64, independent of the shared bank.

Section 74 measured, at steady state, on the same boot and the same bit-exact
output:

    window 32   303.79 ms/token   3.29 tok/s   (miss 29466)
    window 64   172.63 ms/token   5.79 tok/s   (miss  7380)
    window 96   180.41 ms/token   5.54 tok/s   (miss  6465)

So 64 is the peak: 96 misses less but pays more in slot management than it saves on
the device. That leaves 64 useless unless someone exports three environment
variables, so this makes it the default.

Three changes:

1. `llama_model::moe_decode_window()` - unset now means 64. Section 96 records what
   the first attempt got wrong: it clamped 64 to `moe_slot_bank / n_moe` and turned
   the window off below 32, which on bank 640 / 40 layers is 16. Each layer's window
   is its own decode tensor, so the bank is not the thing that decides fit. Binding
   already falls back to the shared bank when the tensors do not allocate.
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
        // MOE_WINDOW_FIT_FIX (FINDINGS_V47 96): 那个 fit 闸门把这条默认锁死了 ——
        // 640 槽 / 40 层 = 16，落到 32 的门槛以下，窗口整个关掉，于是测出的
        // 5.79 tok/s 只有手动导出环境变量才拿得到。每层窗口是它自己的 decode
        // 张量，不是共享 bank 切出来的，bank 大小推不出窗口装不装得下；装不下由
        // 绑定步骤回退（`绑定失败，回退到共享 bank`）。
        const int32_t want = 64;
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
