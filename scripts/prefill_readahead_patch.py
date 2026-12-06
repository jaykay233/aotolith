#!/usr/bin/env python3
"""Insert an opt-in prefill next-layer expert readahead into llama-moe-slot.cpp.

Prefill has no router prediction to exploit (a full ubatch routes to nearly every expert),
so the useful lever is not guessing experts but starting the read one layer early while
the current layer's GEMM runs. FINDINGS 88 measured 17.6 s of prefill I/O that is exposed.

Gated by LLAMA_MOE_PREFILL_READAHEAD=1; default off, so byte-identical behaviour when unset.
"""
import sys

PATH = "/home/bianbu/workspace/llama.cpp-omni/src/llama-moe-slot.cpp"

ANCHOR = """    const llama_moe_slot_runtime::impl::install_timing timing =
        pimpl->install_pending(state, pending, window_mode);
    pimpl->install_ns.fetch_add(timing.wall_ns, std::memory_order_relaxed);
"""

ADD = """
    // Prefill 下一层预读（LLAMA_MOE_PREFILL_READAHEAD=1）。
    //
    // prefill 的 lookahead 预测器没有用武之地：一个 8k ubatch 几乎把一层的 256 个专家全点到，
    // "预测"退化成"全部"。真正能做的是**早一层开始读** —— 本层 GEMM 跑 7 s，而下一层的
    // 432 MiB 在同一块盘上只要 0.46 s。交给内核异步做，不新建线程、不占用 slot、不碰数值。
    {
        static const bool prefill_ra = [] {
            const char * e = std::getenv("LLAMA_MOE_PREFILL_READAHEAD");
            return e && *e && std::strcmp(e, "0") != 0;
        }();
#ifndef _WIN32
        if (prefill_ra && layer + 1 < (int) pimpl->layers.size()) {
            auto & nx = pimpl->layers[(size_t) layer + 1];
            if (nx.enabled && nx.pack_ok && nx.pack_bytes > 0 && !nx.pack_path.empty()) {
                const int fd = pimpl->fd_for(nx.pack_path);
                if (fd >= 0) {
                    (void) posix_fadvise(fd, (off_t) nx.pack_base,
                                         (off_t) (nx.pack_bytes * (size_t) pimpl->n_expert),
                                         POSIX_FADV_WILLNEED);
                }
            }
        }
#endif
    }
"""


def main() -> int:
    src = open(PATH, "r").read()
    if "LLAMA_MOE_PREFILL_READAHEAD" in src:
        print("already patched")
        return 0
    if src.count(ANCHOR) != 1:
        print("anchor not unique: %d" % src.count(ANCHOR))
        return 1
    open(PATH, "w").write(src.replace(ANCHOR, ANCHOR + ADD, 1))
    print("patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
