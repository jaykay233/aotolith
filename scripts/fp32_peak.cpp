// What is the fp32 FMA peak of one A100 core, and of the 8-core cluster?
//
// This settles two open items at once, and it is the measurement that 90.3 and the FA work
// both lack:
//
//   FLASH_ATTN_EXT   4.10 TMAC in 60.1 s  =  68 GMAC/s  =  8.5 per core
//   f32 MUL_MAT 2048x256   178 GMAC in 6.59 s = 27 GMAC/s = 3.4 per core
//   q4_0 MUL_MAT (any shape)                 = 37-45 per core   (57.4: hp_m4 47.0)
//
// The q4_0 number is high because vmadot does 4-bit dot products in the vector unit. FA and
// the f32 GEMM are plain float FMA, so their ceiling is different and has never been
// measured here. If fp32 FMA peaks near 8.5 GMAC/s per core then FA is at the wall and its
// 60 s is closed; if it peaks far higher then FA is leaving a large multiple on the table.
//
// Measures, on whichever cluster the caller is on:
//   1. pure register FMA, 8 independent accumulators, no memory  -> ALU issue peak
//   2. FMA with both operands re-read from L1 each step          -> what a GEMM inner loop gets
//   3. the same at 1 thread, to separate per-core from aggregate
//
// Build: g++ -O2 -march=rv64gcv -o /tmp/fp32_peak fp32_peak.cpp -lpthread
#define _GNU_SOURCE
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sched.h>

#include <riscv_vector.h>

using clk = std::chrono::steady_clock;
static double now_s() { return std::chrono::duration<double>(clk::now().time_since_epoch()).count(); }

static void bind_a100() {
    if (const char * b = getenv("GD_BIND_A100"); b && *b && strcmp(b, "0") != 0) {
        const int fd = open("/proc/set_ai_thread", O_WRONLY);
        if (fd >= 0) { if (write(fd, "0", 1) < 0) {} close(fd); }
    }
}

// 1. Register-only: no loads inside the loop, 8 independent chains so latency does not
//    serialise the issue.
static double fma_reg(size_t iters, size_t * macs_out) {
    const size_t vl = __riscv_vsetvlmax_e32m8();
    vfloat32m8_t a0 = __riscv_vfmv_v_f_f32m8(1.0f, vl);
    vfloat32m8_t a1 = __riscv_vfmv_v_f_f32m8(2.0f, vl);
    vfloat32m8_t a2 = __riscv_vfmv_v_f_f32m8(3.0f, vl);
    vfloat32m8_t a3 = __riscv_vfmv_v_f_f32m8(4.0f, vl);
    vfloat32m8_t a4 = __riscv_vfmv_v_f_f32m8(5.0f, vl);
    vfloat32m8_t a5 = __riscv_vfmv_v_f_f32m8(6.0f, vl);
    vfloat32m8_t a6 = __riscv_vfmv_v_f_f32m8(7.0f, vl);
    vfloat32m8_t a7 = __riscv_vfmv_v_f_f32m8(8.0f, vl);
    const vfloat32m8_t m = __riscv_vfmv_v_f_f32m8(1.000001f, vl);

    const double t0 = now_s();
    for (size_t i = 0; i < iters; ++i) {
        a0 = __riscv_vfmacc_vv_f32m8(a0, m, m, vl);
        a1 = __riscv_vfmacc_vv_f32m8(a1, m, m, vl);
        a2 = __riscv_vfmacc_vv_f32m8(a2, m, m, vl);
        a3 = __riscv_vfmacc_vv_f32m8(a3, m, m, vl);
        a4 = __riscv_vfmacc_vv_f32m8(a4, m, m, vl);
        a5 = __riscv_vfmacc_vv_f32m8(a5, m, m, vl);
        a6 = __riscv_vfmacc_vv_f32m8(a6, m, m, vl);
        a7 = __riscv_vfmacc_vv_f32m8(a7, m, m, vl);
    }
    const double dt = now_s() - t0;
    // keep the accumulators alive
    volatile float sink = 0;
    vfloat32m1_t s = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    s = __riscv_vfredusum_vs_f32m8_f32m1(a0, s, vl);
    s = __riscv_vfredusum_vs_f32m8_f32m1(a1, s, vl);
    s = __riscv_vfredusum_vs_f32m8_f32m1(a2, s, vl);
    s = __riscv_vfredusum_vs_f32m8_f32m1(a3, s, vl);
    s = __riscv_vfredusum_vs_f32m8_f32m1(a4, s, vl);
    s = __riscv_vfredusum_vs_f32m8_f32m1(a5, s, vl);
    s = __riscv_vfredusum_vs_f32m8_f32m1(a6, s, vl);
    s = __riscv_vfredusum_vs_f32m8_f32m1(a7, s, vl);
    sink = __riscv_vfmv_f_s_f32m1_f32(s);
    (void) sink;
    *macs_out = iters * 8 * vl;
    return dt;
}

// 2. Loads outside the inner loop but from L1-resident arrays: this is the shape of a GEMM
//    row sweep after the tiler has staged A and one B slice into L1.
static double fma_l1(size_t iters, const float * a, const float * b, size_t * macs_out) {
    const size_t vl = __riscv_vsetvlmax_e32m8();
    vfloat32m8_t acc0 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
    vfloat32m8_t acc1 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
    vfloat32m8_t acc2 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
    vfloat32m8_t acc3 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
    const vfloat32m8_t va = __riscv_vle32_v_f32m8(a, vl);
    const vfloat32m8_t vb = __riscv_vle32_v_f32m8(b, vl);

    const double t0 = now_s();
    for (size_t i = 0; i < iters; ++i) {
        acc0 = __riscv_vfmacc_vv_f32m8(acc0, va, vb, vl);
        acc1 = __riscv_vfmacc_vv_f32m8(acc1, va, vb, vl);
        acc2 = __riscv_vfmacc_vv_f32m8(acc2, va, vb, vl);
        acc3 = __riscv_vfmacc_vv_f32m8(acc3, va, vb, vl);
    }
    const double dt = now_s() - t0;
    volatile float sink = 0;
    vfloat32m1_t s = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    s = __riscv_vfredusum_vs_f32m8_f32m1(acc0, s, vl);
    s = __riscv_vfredusum_vs_f32m8_f32m1(acc1, s, vl);
    s = __riscv_vfredusum_vs_f32m8_f32m1(acc2, s, vl);
    s = __riscv_vfredusum_vs_f32m8_f32m1(acc3, s, vl);
    sink = __riscv_vfmv_f_s_f32m1_f32(s);
    (void) sink;
    *macs_out = iters * 4 * vl;
    return dt;
}

int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 8;
    bind_a100();
    long vlenb; __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
    const size_t vlmax = __riscv_vsetvlmax_e32m8();
    printf("cpu=%d vlenb=%ld vlmax_e32m8=%zu threads=%d\n", sched_getcpu(), vlenb, vlmax, nth);

    std::vector<float> a(vlmax * 4, 1.0000001f), b(vlmax * 4, 0.9999999f);

    const size_t iters = 40000000;

    // one thread, both kernels
    size_t macs = 0;
    double dt = fma_reg(iters, &macs);
    printf("  1 thread  reg-only FMA   %7.3f s  %6.2f GMAC/s (%.2f GFLOP/s)\n",
           dt, (double) macs / dt / 1e9, 2.0 * (double) macs / dt / 1e9);
    dt = fma_l1(iters, a.data(), b.data(), &macs);
    printf("  1 thread  L1-operand FMA %7.3f s  %6.2f GMAC/s\n", dt, (double) macs / dt / 1e9);

    // all threads, aggregate
    for (int kind = 0; kind < 2; ++kind) {
        std::vector<std::thread> th;
        std::vector<size_t> pm(nth, 0);
        std::vector<double> pt(nth, 0.0);
        for (int t = 0; t < nth; ++t) {
            th.emplace_back([&, t]() {
                if (kind == 0) pt[t] = fma_reg(iters, &pm[t]);
                else           pt[t] = fma_l1(iters, a.data(), b.data(), &pm[t]);
            });
        }
        for (auto & e : th) e.join();
        size_t tot = 0; double wall = 0;
        for (int t = 0; t < nth; ++t) { tot += pm[t]; if (pt[t] > wall) wall = pt[t]; }
        printf("  %d threads %s %7.3f s  %6.2f GMAC/s aggregate\n", nth,
               kind == 0 ? "reg-only FMA " : "L1-operand FMA", wall, (double) tot / wall / 1e9);
    }

    printf("\n  reference points to compare against:\n");
    printf("    FLASH_ATTN_EXT     4.10 TMAC / 60.1 s  = 68.2 GMAC/s aggregate = 8.5 per core\n");
    printf("    f32 MUL_MAT 2048x256  0.178 TMAC / 6.59 s = 27.0 GMAC/s = 3.4 per core\n");
    printf("    q4_0 MUL_MAT (vpdp/IME path)          = 37-45 GMAC/s per core\n");
    return 0;
}
