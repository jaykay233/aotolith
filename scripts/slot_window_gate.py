"""Let the slot manager use the model-side decode window instead of re-reading the env.

`resolve_decode_window()` began with

    const char * s = std::getenv("LLAMA_MOE_DECODE_WINDOW");
    if (!s || !*s) { moe_log("decode-cache: off"); return; }

so with the variable unset it returns before it ever asks the model, and the
model-side default added in the same change could not take effect. The function
even carried a comment saying the payload width has to come from
`model.moe_decode_window()` "as the single source", twelve lines below a gate that
prevented exactly that.

Dropping the gate makes the model the only source. It already resolved the variable
during load, including "unset means try 64 if the bank fits", and it also built the
per-layer tensor layout from that value, so consulting anything else here is a
disagreement waiting to happen.

Usage: slot_window_gate.py [--revert]
"""
import sys

SLOT = "/home/bianbu/workspace/llama.cpp-omni/src/llama-moe-slot.cpp"

MARK = "SLOT_WINDOW_GATE_BEGIN"
MARK_END = "SLOT_WINDOW_GATE_END"

OLD = """    void resolve_decode_window() {
        const char * s = std::getenv("LLAMA_MOE_DECODE_WINDOW");
        if (!s || !*s) {
            moe_log("decode-cache: off（设 LLAMA_MOE_DECODE_WINDOW 开启，留空=按 bank 自动取最大）");
            return;
        }
        if (!shared_bank) {
            moe_log("decode-cache: off（仅共享 bank 模式支持按层窗口）");
            return;
        }
        // 窗口宽度以**模型侧**为唯一来源（`moe_decode_window()`）。
        // 模型加载时按它建了张量布局，运行时若自己另算一遍就会对不上 ——
        // 而且旧的上限（bank / 层数）属于共享张量方案，现在不再成立：
        // 每层有自己的张量，c 只受 RAM 和 ne[2] <= 1024 约束。
        const int32_t want = model.moe_decode_window();
        if (want < 1) {
            moe_log("decode-cache: off（模型侧未开启窗口）");
            return;
        }
        decode_window = want;"""

NEW = """    void resolve_decode_window() {
        // MOE_WINDOW_GATE_MARKER
        // 宽度只认模型侧。模型加载时已按 `moe_decode_window()` 建好张量布局，
        // 环境变量在那一侧解析过（含「未设置时按 bank 尝试 64」的默认）。
        // 这里若再看一次环境变量，「未设置 = 用模型默认」就永远走不到 ——
        // 那正是窗口 64 已经测出来之后仍然打印 off 的原因（FINDINGS_V47 74）。
        if (!shared_bank) {
            moe_log("decode-cache: off（仅共享 bank 模式支持按层窗口）");
            return;
        }
        const int32_t want = model.moe_decode_window();
        if (want < 1) {
            moe_log("decode-cache: off（模型侧未开启窗口；未设置时按 bank 尝试 64，装不下则关闭）");
            return;
        }
        decode_window = want;"""

MARKER = "        // MOE_WINDOW_GATE_MARKER\n"


def apply():
    s = open(SLOT).read()
    if MARKER in s:
        print("already applied")
        return 0
    assert s.count(OLD) == 1, "resolve_decode_window head not unique (%d)" % s.count(OLD)
    s = s.replace(OLD, NEW, 1)
    open(SLOT, "w").write(s)
    print("applied: slot manager no longer gates on the env var")
    return 0


def revert():
    s = open(SLOT).read()
    if MARKER not in s:
        print("not applied")
        return 0
    s = s.replace(NEW, OLD, 1)
    open(SLOT, "w").write(s)
    residue = [t for t in (MARKER, "MOE_WINDOW_GATE") if t in s]
    assert not residue, "residue survived revert: %r" % (residue,)
    print("reverted, no residue")
    return 0


sys.exit(revert() if "--revert" in sys.argv else apply())
