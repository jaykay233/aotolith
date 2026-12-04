#!/usr/bin/env python3
"""Read the MoE experts of a layer in expert order instead of scan order.

Section 26 found the fourth largest op is the slot manager: 28.3 s of the 205.6 s
4k prefill, 99.94% of it inside `install` (the disk read), on one thread while
seven cores wait. The read moves 14 178 MiB in 13.4 s - 1058 MiB/s against a
3.3 GB/s device.

Two things stand between this read and sequential throughput.

1. `pending` is built in scan order. The loop walks `pos` over the (rank, row)
   grid, so consecutive entries are consecutive *ranks of one row*, not
   consecutive expert ids. The file is expert-major (`base + expert * stride`),
   so a sorted list turns the read into ascending addresses. `accumulate_runs`
   already computes what a sorted list would give, and it reports
   `avg_run = 1.00, max_run = 2, syscall = 99.6% of experts` - one pread per
   expert. That counter was measuring the wrong list.

2. The reader threads take work with a strided `next.fetch_add(0, 1, 2, ...)`,
   so even a sorted list would have thread 0 on experts 0, 6, 12 and thread 1 on
   1, 7, 13: six interleaved streams instead of six sequential ones.

This sorts `pending` by expert id and hands each thread a contiguous block. Both
change only the order in which bytes are fetched. Slots are assigned before
`pending` is built and `slots[pos]` is already written, so every expert still
lands in exactly the slot it had - the output is unchanged.

Usage: moe_sorted_read.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/src/llama-moe-slot.cpp"

SORT_OLD = """    const llama_moe_slot_runtime::impl::install_timing timing =
        pimpl->install_pending(state, pending, window_mode);"""

SORT_NEW = """    // Read in expert order. The file is expert-major, so ascending expert ids are
    // ascending addresses; slots are already fixed above, so this reorders the I/O
    // and nothing else. See accumulate_runs(), which measures the resulting runs.
    std::sort(pending.begin(), pending.end(),
              [](const llama_moe_slot_runtime::impl::pending_install & a,
                 const llama_moe_slot_runtime::impl::pending_install & b) { return a.expert < b.expert; });

    const llama_moe_slot_runtime::impl::install_timing timing =
        pimpl->install_pending(state, pending, window_mode);"""

THREAD_OLD = """        if (t.n_th == 1) {
            for (int i = 0; i < n; ++i) {
                read_one(i);
            }
        } else {
            std::atomic<int> next{0};
            std::vector<std::thread> threads;
            threads.reserve((size_t) t.n_th);
            for (int th = 0; th < t.n_th; ++th) {
                threads.emplace_back([&]() {
                    for (;;) {
                        const int i = next.fetch_add(1, std::memory_order_relaxed);
                        if (i >= n) {
                            break;
                        }
                        read_one(i);
                    }
                });
            }
            for (auto & th : threads) {
                th.join();
            }
        }"""

THREAD_NEW = """        // Contiguous block per thread, not a strided pick. `pending` is sorted by
        // expert id, and the file is expert-major, so a block is a sequential
        // address range: each thread walks forward instead of hopping by n_th
        // experts every read.
        if (t.n_th == 1) {
            for (int i = 0; i < n; ++i) {
                read_one(i);
            }
        } else {
            std::vector<std::thread> threads;
            threads.reserve((size_t) t.n_th);
            for (int th = 0; th < t.n_th; ++th) {
                const int lo = (int) ((int64_t) n * th / t.n_th);
                const int hi = (int) ((int64_t) n * (th + 1) / t.n_th);
                threads.emplace_back([&, lo, hi]() {
                    for (int i = lo; i < hi; ++i) {
                        read_one(i);
                    }
                });
            }
            for (auto & th : threads) {
                th.join();
            }
        }"""


def main():
    src = open(SRC).read()

    if "--revert" in sys.argv:
        if SORT_NEW in src:
            src = src.replace(SORT_NEW, SORT_OLD, 1)
        if THREAD_NEW in src:
            src = src.replace(THREAD_NEW, THREAD_OLD, 1)
        open(SRC, "w").write(src)
        print("reverted")
        return 0

    if SORT_NEW in src:
        print("already applied")
        return 0
    for name, anchor in (("sort", SORT_OLD), ("thread", THREAD_OLD)):
        n = src.count(anchor)
        if n != 1:
            print("%s anchor count %d" % (name, n))
            return 1

    src = src.replace(SORT_OLD, SORT_NEW, 1)
    src = src.replace(THREAD_OLD, THREAD_NEW, 1)
    open(SRC, "w").write(src)
    print("sorted read applied")
    return 0


sys.exit(main())
