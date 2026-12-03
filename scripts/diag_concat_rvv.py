#!/usr/bin/env python3
"""Temporary diagnostic for the forward_concat fast path."""
import sys

RVK = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp"
MARK = "        float *       d  = (float *) dst->data;"

DIAG = r'''        static long long last_key = -1;
        long long key = (long long) ne0 * 1000000 + (long long) ne1 * 100 + (long long) ne10;
        if (getenv("GGML_CONCAT_DIAG") && key != last_key) {
            last_key = key;
            fprintf(stderr,
                "concat-fast ne0=%lld ne1=%lld | s0 ne=(%lld,%lld) nb=(%zu,%zu) | "
                "s1 ne=(%lld,%lld) nb=(%zu,%zu) | dst nb=(%zu,%zu)\n",
                (long long) ne0, (long long) ne1,
                (long long) ne00, (long long) ne01, nb00, nb01,
                (long long) ne10, (long long) ne11, nb10, nb11,
                nb0, nb1);
        }

'''


def main():
    if "--revert" in sys.argv:
        s = open(RVK).read()
        if DIAG not in s:
            print("no diag")
            return 0
        open(RVK, "w").write(s.replace(DIAG, "", 1))
        print("diag removed")
        return 0

    s = open(RVK).read()
    if DIAG in s:
        print("already")
        return 0
    if s.count(MARK) != 1:
        print("mark not found (%d)" % s.count(MARK))
        return 1
    open(RVK, "w").write(s.replace(MARK, DIAG + MARK, 1))
    print("diag added")
    return 0


sys.exit(main())
