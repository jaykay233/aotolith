#!/usr/bin/env python3
"""Split the single-threaded `process()` cost into its sections.

`MAP_CUSTOM1` is 28.3 s of the 205.6 s 4k prefill (13.7%), all of it on one thread
while the other seven cores wait. The slot manager reports `pmgmt` 14.0 s and the
reader reports `pread_wall` 14.3 s, which do not obviously compose into 28.3 s, so
where the CPU actually goes is unclear.

This times the sections of `process()` and prints one line per (chunk, layer):
id read, id scan, install, and the total. Diagnostic only, behind an env var.

Usage: moe_process_sections.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/src/llama-moe-slot.cpp"

# Insert the timing helpers right before process(), then bracket the sections.
DECL_ANCHOR = """void llama_moe_slot_runtime::process("""

DECL = """// Section timers for diagnosing where MAP_CUSTOM1's single-threaded time goes.
namespace moe_proc_diag {
static const bool on = std::getenv("LLAMA_MOE_PROC_DIAG") != nullptr;
static bool     on_now() { return on; }
static inline int64_t now() { return llama_moe_slot_runtime::impl::now_ns(); }
static int64_t t_read = 0, t_scan = 0, t_install = 0, t_total = 0;
static int64_t n_call = 0, n_ids = 0;
struct report {
    ~report() {
        if (!on || n_call == 0) {
            return;
        }
        fprintf(stderr,
                "[proc-diag] calls=%lld ids/call=%.0f  read=%.0fms scan=%.0fms install=%.0fms sum=%.0fms total=%.0fms\\n",
                (long long) n_call, (double) n_ids / (double) n_call, (double) t_read / 1e6, (double) t_scan / 1e6,
                (double) t_install / 1e6, (double) (t_read + t_scan + t_install) / 1e6, (double) t_total / 1e6);
    }
};
static report rep;
}  // namespace moe_proc_diag

"""

TOTAL_BEGIN_ANCHOR = "    pimpl->ensure_unparked();\n    if (!uses_layer(layer) ||"
TOTAL_BEGIN = "    pimpl->ensure_unparked();\n    const int64_t moe_diag_t0 = moe_proc_diag::on_now();\n    if (!uses_layer(layer) ||"

READAROUND_ANCHOR = """        const int64_t t0 = now_ns();
        pimpl->read_i32_ids(expert_ids, experts);
        pimpl->readids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }"""
READAROUND = """        const int64_t t0 = now_ns();
        pimpl->read_i32_ids(expert_ids, experts);
        pimpl->readids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
        if (moe_proc_diag::on_now()) {
            moe_proc_diag::t_read += now_ns() - t0;
            moe_proc_diag::n_ids += (int64_t) experts.size();
        }
    }"""
READAROUND = READAROUND.replace("if (moe_proc_diag::on_now()) {\n            moe_proc_diag::t_read += now_ns() - t0;",
                                "if (moe_proc_diag::on_now()) {\n            moe_proc_diag::t_read += now_ns() - t0;")


def main():
    src = open(SRC).read()

    if "--revert" in sys.argv:
        if DECL in src:
            src = src.replace(DECL, "", 1)
        src = src.replace(TOTAL_BEGIN, TOTAL_BEGIN_ANCHOR, 1)
        if READAROUND in src:
            src = src.replace(READAROUND, READAROUND_ANCHOR, 1)
        open(SRC, "w").write(src)
        print("reverted")
        return 0

    if DECL in src:
        print("already applied")
        return 0
    for name, anchor in (("decl", DECL_ANCHOR), ("total", TOTAL_BEGIN_ANCHOR), ("read", READAROUND_ANCHOR)):
        n = src.count(anchor)
        if n != 1:
            print("%s anchor count %d" % (name, n))
            return 1

    src = src.replace(DECL_ANCHOR, DECL + "void llama_moe_slot_runtime::process(", 1)
    src = src.replace(TOTAL_BEGIN_ANCHOR, TOTAL_BEGIN, 1)
    src = src.replace(READAROUND_ANCHOR, READAROUND, 1)
    open(SRC, "w").write(src)
    print("process section timers applied")
    return 0


sys.exit(main())
