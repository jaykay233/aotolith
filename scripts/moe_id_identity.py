#!/usr/bin/env python3
"""Diagnose whether the three MoE matmuls of a layer hand `process()` the same ids.

Section 25 left one unexplained number: `MAP_CUSTOM1` costs 28.3 s of the 205.6 s
4k prefill, and 14.0 s of that is `pmgmt` - pure CPU inside the slot manager,
running on a single thread while the other seven cores wait. `pmgmt` is 117 ms per
call for a scan of 4096 tokens x 8 experts = 32 768 int32 ids. A layer issues three
of these calls (gate, up, down).

If all three calls read the same id tensor, the same scan runs three times and a
memo could cut it to one. If they differ, there is nothing to reuse and the scan
is irreducible. This prints the input pointer, the row count and a cheap hash of
the id bytes once per call for the first few layers, and nothing else.

Diagnostic only: no behaviour change, safe to leave in behind the env var.

Usage: moe_id_identity.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/src/llama-moe-slot.cpp"

ANCHOR = "    std::lock_guard<std::mutex> lock(state.mutex);\n"

CODE = """    if (std::getenv("LLAMA_MOE_ID_DIAG")) {
        const int32_t * ids_ptr = (const int32_t *) expert_ids->data;
        uint64_t        h       = 1469598103934665603ULL;
        for (int64_t i = 0; i < expert_ids->ne[0] * expert_ids->ne[1]; ++i) {
            h ^= (uint64_t) (uint32_t) ids_ptr[i];
            h *= 1099511628211ULL;
        }
        static int diag_calls = 0;
        if (diag_calls < 12) {
            fprintf(stderr, "[id-diag] call=%d layer=%d rows=%lld ne0=%lld ptr=%p hash=%016llx\\n",
                    diag_calls, layer, (long long) expert_ids->ne[1], (long long) expert_ids->ne[0],
                    (const void *) ids_ptr, (unsigned long long) h);
        }
        diag_calls++;
    }

"""


def main():
    src = open(SRC).read()

    if "--revert" in sys.argv:
        if CODE not in src:
            print("not applied")
            return 0
        src = src.replace(CODE, "", 1)
        open(SRC, "w").write(src)
        print("reverted")
        return 0

    if CODE in src:
        print("already applied")
        return 0
    if src.count(ANCHOR) != 1:
        print("anchor count %d" % src.count(ANCHOR))
        return 1

    src = src.replace(ANCHOR, CODE + ANCHOR, 1)
    open(SRC, "w").write(src)
    print("id diagnostics applied")
    return 0


sys.exit(main())
