"""Print the three process() sub-timers that were collected but never shown.

`readids_ns`, `install_ns` and `writeids_ns` are maintained in llama-moe-slot.cpp
specifically to locate the "accounting 3.5 -> 19.5 ms" anomaly the comment there
describes, are copied into the counters struct, and are then never printed. So
the only figure available for the install path is `pmgmt`, and the decode profile
shows MAP_CUSTOM1 at 57.5% of the run while pmgmt accounts for under half of
that. Adding three fields to the existing flush line splits it.

They are reported as deltas in the same way pmgmt is, so a run with `span=1`
gives per-step values directly.

Usage: moe_subtimers.py [--revert]
"""
import sys

P = "/home/bianbu/workspace/llama.cpp-omni/src/llama-moe-slot.cpp"

MARK = "// MOE_SUBTIMERS_BEGIN"

LATCH_OLD = """        const uint64_t pf_pub_now  = lookahead.n_pred_published.load(std::memory_order_relaxed);"""
LATCH_NEW = """        const uint64_t pf_pub_now  = lookahead.n_pred_published.load(std::memory_order_relaxed);
        // MOE_SUBTIMERS_BEGIN
        const int64_t readids_now  = readids_ns.load(std::memory_order_relaxed);
        const int64_t install_now  = install_ns.load(std::memory_order_relaxed);
        const int64_t writeids_now = writeids_ns.load(std::memory_order_relaxed);
        const int64_t readids_delta  = readids_now  - last_readids;
        const int64_t install_delta  = install_now  - last_install;
        const int64_t writeids_delta = writeids_now - last_writeids;
        last_readids  = readids_now;
        last_install  = install_now;
        last_writeids = writeids_now;
        // MOE_SUBTIMERS_END"""

FMT_OLD = '''"readall=%.0fMiB calls=%llu realio=%.0fMiB/s span=%llu pmgmt=%.1fms "'''
FMT_NEW = '''"readall=%.0fMiB calls=%llu realio=%.0fMiB/s span=%llu pmgmt=%.1fms "
                "rids=%.1fms inst=%.1fms wids=%.1fms "'''

ARG_OLD = """            ms_of(proc_delta),
            (unsigned long long) arm_skip_delta,"""
ARG_NEW = """            ms_of(proc_delta),
            ms_of(readids_delta),
            ms_of(install_delta),
            ms_of(writeids_delta),
            (unsigned long long) arm_skip_delta,"""

LAST_OLD = """    int64_t last_process_ns = 0;"""
LAST_NEW = """    int64_t last_process_ns = 0;
    // MOE_SUBTIMERS_BEGIN
    int64_t last_readids  = 0;
    int64_t last_install  = 0;
    int64_t last_writeids = 0;
    // MOE_SUBTIMERS_END"""


def apply():
    s = open(P).read()
    if MARK in s:
        print("already applied")
        return
    for old, new in ((LAST_OLD, LAST_NEW), (LATCH_OLD, LATCH_NEW), (FMT_OLD, FMT_NEW), (ARG_OLD, ARG_NEW)):
        assert s.count(old) == 1, old[:60]
        s = s.replace(old, new)
    open(P, "w").write(s)
    print("applied")


def revert():
    s = open(P).read()
    if MARK not in s:
        print("not applied")
        return
    for new, old in ((LAST_NEW, LAST_OLD), (LATCH_NEW, LATCH_OLD), (FMT_NEW, FMT_OLD), (ARG_NEW, ARG_OLD)):
        assert s.count(new) == 1, new[:60]
        s = s.replace(new, old)
    open(P, "w").write(s)
    print("reverted")


if __name__ == "__main__":
    revert() if "--revert" in sys.argv else apply()
