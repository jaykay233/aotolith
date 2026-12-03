#!/usr/bin/env python3
"""In-kernel self-check of the concat fast path, done after a barrier.

Comparing the destination while other threads are still writing it measures
nothing, so the check synchronises first and only thread 0 compares. Env gated,
so normal runs are unaffected.
"""
import sys

RVK = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp"
MARK = """        concat_transpose_f32(d, (size_t) ne0, (size_t) ne00,
                             p1, (size_t) ne11,
                             ne10, ne1, ith, nth);
"""

CHECK = r'''        if (getenv("GGML_CONCAT_CHECK")) {
            ggml_barrier(params->threadpool);
            if (ith == 0) {
                static int chk_n = 0;
                if (chk_n < 40) {
                    chk_n++;
                    const int64_t n = ggml_nelements(dst);
                    const int64_t nr2 = ggml_nrows(dst);
                    int64_t bad = 0;
                    int64_t first = -1;
                    for (int64_t r = 0; r < nr2; ++r) {
                        const int64_t r3 = r / (ne02 * ne01);
                        const int64_t r2 = (r - r3 * ne02 * ne01) / ne01;
                        const int64_t r1 = r - r3 * ne02 * ne01 - r2 * ne01;
                        for (int64_t c = 0; c < ne0; ++c) {
                            const float v = (c < ne00)
                                ? *(const float *) ((const char *) src0->data + c * nb00 + r1 * nb01 + r2 * nb02 + r3 * nb03)
                                : *(const float *) ((const char *) src1->data + (c - ne00) * nb10 + r1 * nb11 + r2 * nb12 + r3 * nb13);
                            if (memcmp(&v, &d[c + r * ne0], sizeof(float)) != 0) {
                                if (first < 0) { first = c + r * ne0; }
                                bad++;
                            }
                        }
                    }
                    if (bad) {
                        fprintf(stderr, "concat-check BAD %lld/%lld first=%lld shape ne0=%lld ne1=%lld ne00=%lld ne10=%lld ne11=%lld nb=(%zu,%zu,%zu,%zu) nb0=(%zu,%zu)\n",
                                (long long) bad, (long long) n, (long long) first,
                                (long long) ne0, (long long) ne1, (long long) ne00,
                                (long long) ne10, (long long) ne11,
                                nb00, nb01, nb10, nb11, nb0, nb1);
                    } else if (chk_n <= 3) {
                        fprintf(stderr, "concat-check OK shape ne0=%lld ne1=%lld ne00=%lld ne10=%lld ne11=%lld nb=(%zu,%zu,%zu,%zu)\n",
                                (long long) ne0, (long long) ne1, (long long) ne00,
                                (long long) ne10, (long long) ne11,
                                nb00, nb01, nb10, nb11);
                    }
                }
            }
            ggml_barrier(params->threadpool);
        }

'''


def main():
    if "--revert" in sys.argv:
        s = open(RVK).read()
        if CHECK not in s:
            print("no check")
            return 0
        open(RVK, "w").write(s.replace(CHECK, "", 1))
        print("check removed")
        return 0

    s = open(RVK).read()
    if CHECK in s:
        print("already")
        return 0
    if s.count(MARK) != 1:
        print("mark not found (%d)" % s.count(MARK))
        return 1
    open(RVK, "w").write(s.replace(MARK, MARK + CHECK, 1))
    print("barrier check added")
    return 0


sys.exit(main())
