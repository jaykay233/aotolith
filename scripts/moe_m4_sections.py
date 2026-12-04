#!/usr/bin/env python3
"""Section timers and call counts for the m4 MoE path.

MUL_MAT_ID is 33.1 s at 4k after the m4 change (was 39.6 s), which is 16.3% of
prefill and the largest op with headroom. Batching four rows per engine call was
expected to cut weight re-reads 4x and only delivered 1.2x, so one of these is
true and only a measurement separates them:

    gather   four f32 rows copied into the scratch tile, per group per thread
    quant    quantize_a_4row_i8_hp on those rows
    gemm     the engine call itself
    scatter  four result rows written back

The counters also report how many groups took the m4 path and how many rows fell
to the m1 tail, because a low m4 share would explain a small gain on its own.

Diagnostic only. Run with GGML_MOE_SECT=1.

Usage: moe_m4_sections.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime.cpp"

GLOBALS = """#include <cstdio>
#include <cstdlib>
#include <ctime>

namespace moe_section_cycles {
enum { GATHER, QUANT, GEMM, SCATTER, M4CALLS, M1CALLS, ROWS, NSEC };
static uint64_t g_sec[64][NSEC];

static inline uint64_t rd() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

static inline void add(int ith, int sec, uint64_t c) {
    if (ith >= 0 && ith < 64) {
        g_sec[ith][sec] += c;
    }
}

static void report(int nth) {
    if (!getenv("GGML_MOE_SECT")) {
        return;
    }
    uint64_t t[NSEC] = {0};
    for (int th = 0; th < nth && th < 64; ++th) {
        for (int s = 0; s < NSEC; ++s) {
            t[s] += g_sec[th][s];
        }
    }
    const uint64_t tot = t[GATHER] + t[QUANT] + t[GEMM] + t[SCATTER];
    if (tot == 0) {
        return;
    }
    static const char * names[4] = {"gather", "quant", "gemm", "scatter"};
    fprintf(stderr, "MOE_SECT total=%.3fs m4calls=%llu m1calls=%llu rows=%llu\\n", (double) tot / 1e9,
            (unsigned long long) t[M4CALLS], (unsigned long long) t[M1CALLS],
            (unsigned long long) t[ROWS]);
    for (int s = 0; s < 4; ++s) {
        fprintf(stderr, "MOE_SECT   %-8s %8.3fs %5.1f%%  %8.1f us/call\\n", names[s], (double) t[s] / 1e9,
                100.0 * (double) t[s] / (double) tot,
                (t[M4CALLS] + t[M1CALLS]) ? (double) t[s] / (double) (t[M4CALLS] + t[M1CALLS]) / 1000.0 : 0.0);
    }
}
} // namespace moe_section_cycles

"""

GATHER_OLD = """                    while (ir1 + 4 <= src1_cur_end) {
                        for (int mr = 0; mr < 4; ++mr) {
                            mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1 + mr);

                            const int64_t i11 = row_mapping.i1 % ne11;
                            const int64_t i12 = row_mapping.i2;

                            memcpy(&m4_a_f32[mr * ne10],
                                   (const char *) src1->data + i12 * nb12 + i11 * nb11,
                                   ne10 * sizeof(float));
                        }

                        quantize_a_4row_i8(a_blk_len, m4_a_f32.data(), ne10, m4_a_q.data());

                        gemm_kernel(b_blk_len, m4_a_q.data(), src0_cur, b_col_zp, m4_c.data(), 4, n_cols_cur,
                                    b_k_blks, n_cols_cur);

                        for (int mr = 0; mr < 4; ++mr) {
                            mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1 + mr);

                            memcpy((char *) dst->data + (row_mapping.i1 * nb1 + row_mapping.i2 * nb2) +
                                       src0_cur_start * (int64_t) sizeof(float),
                                   &m4_c[mr * n_cols_cur], n_cols_cur * sizeof(float));
                        }

                        ir1 += 4;
                    }
"""

GATHER_NEW = """                    while (ir1 + 4 <= src1_cur_end) {
                        uint64_t moe_t0 = moe_section_cycles::rd();
                        for (int mr = 0; mr < 4; ++mr) {
                            mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1 + mr);

                            const int64_t i11 = row_mapping.i1 % ne11;
                            const int64_t i12 = row_mapping.i2;

                            memcpy(&m4_a_f32[mr * ne10],
                                   (const char *) src1->data + i12 * nb12 + i11 * nb11,
                                   ne10 * sizeof(float));
                        }
                        uint64_t moe_t1 = moe_section_cycles::rd();
                        moe_section_cycles::add(ith, moe_section_cycles::GATHER, moe_t1 - moe_t0);

                        quantize_a_4row_i8(a_blk_len, m4_a_f32.data(), ne10, m4_a_q.data());
                        uint64_t moe_t2 = moe_section_cycles::rd();
                        moe_section_cycles::add(ith, moe_section_cycles::QUANT, moe_t2 - moe_t1);

                        gemm_kernel(b_blk_len, m4_a_q.data(), src0_cur, b_col_zp, m4_c.data(), 4, n_cols_cur,
                                    b_k_blks, n_cols_cur);
                        uint64_t moe_t3 = moe_section_cycles::rd();
                        moe_section_cycles::add(ith, moe_section_cycles::GEMM, moe_t3 - moe_t2);

                        for (int mr = 0; mr < 4; ++mr) {
                            mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1 + mr);

                            memcpy((char *) dst->data + (row_mapping.i1 * nb1 + row_mapping.i2 * nb2) +
                                       src0_cur_start * (int64_t) sizeof(float),
                                   &m4_c[mr * n_cols_cur], n_cols_cur * sizeof(float));
                        }
                        uint64_t moe_t4 = moe_section_cycles::rd();
                        moe_section_cycles::add(ith, moe_section_cycles::SCATTER, moe_t4 - moe_t3);

                        moe_section_cycles::add(ith, moe_section_cycles::M4CALLS, 1);
                        moe_section_cycles::add(ith, moe_section_cycles::ROWS, 4);

                        ir1 += 4;
                    }
"""

M1_OLD = """                        gemm_kernel(b_blk_len, src1_col, src0_cur, b_col_zp,
                                    (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + src0_cur_start, 1,
                                    src0_cur_end - src0_cur_start, b_k_blks, ne01);
                    }
"""

M1_NEW = """                        gemm_kernel(b_blk_len, src1_col, src0_cur, b_col_zp,
                                    (float *) ((char *) dst->data + (i1 * nb1 + i2 * nb2)) + src0_cur_start, 1,
                                    src0_cur_end - src0_cur_start, b_k_blks, ne01);
                        moe_section_cycles::add(ith, moe_section_cycles::M1CALLS, 1);
                        moe_section_cycles::add(ith, moe_section_cycles::ROWS, 1);
                    }
"""

FN = "#include <vector>\n"

REPORT_OLD = """#undef MMID_MATRIX_ROW
    }

    int repack(ggml_tensor * t, const void * data, size_t data_size) override {
"""

REPORT_NEW = """#undef MMID_MATRIX_ROW
        ggml_barrier(params->threadpool);
        if (ith == 0) {
            moe_section_cycles::report(nth);
        }
    }

    int repack(ggml_tensor * t, const void * data, size_t data_size) override {
"""

PARTS = [("globals", FN, FN, GLOBALS),
         ("gather", GATHER_OLD, GATHER_NEW, None),
         ("m1count", M1_OLD, M1_NEW, None),
         ("report", REPORT_OLD, REPORT_NEW, None)]


def main():
    src = open(SRC).read()

    if "--revert" in sys.argv:
        if GLOBALS not in src:
            print("not applied")
            return 0
        src = src.replace(GLOBALS, "", 1)
        src = src.replace(GATHER_NEW, GATHER_OLD, 1)
        src = src.replace(M1_NEW, M1_OLD, 1)
        src = src.replace(REPORT_NEW, REPORT_OLD, 1)
        open(SRC, "w").write(src)
        print("reverted")
        return 0

    if GLOBALS in src:
        print("already applied")
        return 0
    for name, old, new, _ in PARTS:
        if src.count(old) != 1:
            print("anchor %s count %d" % (name, src.count(old)))
            return 1

    src = src.replace(FN, FN + GLOBALS, 1)
    src = src.replace(GATHER_OLD, GATHER_NEW, 1)
    src = src.replace(M1_OLD, M1_NEW, 1)
    src = src.replace(REPORT_OLD, REPORT_NEW, 1)
    open(SRC, "w").write(src)
    print("moe sections applied")
    return 0


sys.exit(main())
