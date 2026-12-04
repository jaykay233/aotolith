#!/usr/bin/env python3
"""Ask the kernel to pull the next MoE layer in while this one computes.

Sections 26 and 27 established that the expert read is not wasteful and not
syscall-bound: it moves about 1058 MiB/s, and a direct measurement of the device
gives 1.1 GB/s for one stream and 1.037 GB/s for six - so the loader is already at
the device ceiling and parallel streams do not add up. Sorting the reads by expert
id cut syscalls to 16.2% of the previous count and changed prefill by nothing
(205.9 s against 205.6 s), which confirms the read is bandwidth-bound.

What is left is that the read does not overlap compute at all: `install` is
99.94% of the slot manager's 28.3 s, and that whole time runs on one thread while
seven cores idle.

This asks the kernel to read the next MoE layer's file into the page cache, so the
bytes arrive while the current layer's matmuls run. It is `posix_fadvise` with
`POSIX_FADV_WILLNEED` and length 0 (whole file): a hint with no effect on data,
ordering, slots or arithmetic. If the hint is wrong or ignored, the next layer's
read simply behaves as before.

Prefetch is skipped when the file is opened with F_NOCACHE, since that discards
the page cache the hint would fill.

Usage: moe_fadvise_prefetch.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/src/llama-moe-slot.cpp"

HELPER_ANCHOR = """    int fd_for(const std::string & path) {"""

HELPER = """    /// Hint that the next layer's expert file will be needed. See the header of
    /// moe_fadvise_prefetch.py: this only fills the page cache during compute.
    void prefetch_next_layer(int layer, bool window_mode) {
        if (window_mode) {
            return;
        }
        const char * on = std::getenv("LLAMA_MOE_FADVISE");
        if (on == nullptr || *on == '\\0' || *on == '0') {
            return;
        }
#ifdef F_NOCACHE
        if (experts_nocache_desired()) {
            return;
        }
#endif
        // Next enabled layer, wrapping so the last layer primes the first.
        int next = -1;
        const int n = (int) layers.size();
        for (int d = 1; d <= n; ++d) {
            const int cand = (layer + d) % n;
            if (layers[(size_t) cand].enabled) {
                next = cand;
                break;
            }
        }
        if (next < 0) {
            return;
        }
        auto & st = layers[(size_t) next];
        const std::string & path = st.pack_ok ? st.pack_path : st.dec_pack_path;
        if (path.empty()) {
            return;
        }
        const int fd = fd_for(path);
        if (fd < 0) {
            return;
        }
#if defined(_WIN32)
        // No portable equivalent; the hint is optional.
#else
        posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
#endif
    }

    int fd_for(const std::string & path) {"""

CALL_ANCHOR = """        pimpl->write_i32_ids(slot_ids, slots);
        pimpl->writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }
}"""

CALL = """        pimpl->write_i32_ids(slot_ids, slots);
        pimpl->writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }

    // This layer's weights are in place; start pulling the next layer's in while
    // the matmuls above run. Pure page-cache hint, no effect on the result.
    pimpl->prefetch_next_layer(layer, window_mode);
}"""


def main():
    src = open(SRC).read()

    if "--revert" in sys.argv:
        if HELPER in src:
            src = src.replace(HELPER, HELPER_ANCHOR, 1)
        if CALL in src:
            src = src.replace(CALL, CALL_ANCHOR, 1)
        open(SRC, "w").write(src)
        print("reverted")
        return 0

    if HELPER in src:
        print("already applied")
        return 0
    for name, anchor in (("helper", HELPER_ANCHOR), ("call", CALL_ANCHOR)):
        n = src.count(anchor)
        if n != 1:
            print("%s anchor count %d" % (name, n))
            return 1

    src = src.replace(HELPER_ANCHOR, HELPER, 1)
    src = src.replace(CALL_ANCHOR, CALL, 1)
    open(SRC, "w").write(src)
    print("fadvise prefetch applied")
    return 0


sys.exit(main())
