// Pin down the fp32 FMA ceiling precisely: LMUL and thread sweeps.
//
// The first measurement (fp32_peak.cpp) gave 6.66 GMAC/s for one thread and 26.5 GMAC/s
// for 8 threads, i.e. exactly 4x rather than 8x. That either means the 8 threads do not get
// 8 independent cores, or that the per-core rate halves under full load (SMT or a shared
// unit or clock drop). Everything below depends on that number, so sweep it:
//
//   threads: 1 2 4 8       -> does it scale linearly, and where does it stop?
//   LMUL:    m1 m2 m4 m8   -> is 1024-bit split into narrower ops, and at what cost?
//
// If per-core fp32 FMA is ~6.7 GMAC/s and scales to 8 cores, the aggregate is ~53 GMAC/s,
// and then FA's 68 GMAC/s needs re-explaining. If it saturates at 26.5, then FA at 68 GMAC/s
// must not be doing plain fp32 FMAs at all, and the honest MAC count for FA has to be
// derived from its causal pairs rather than from the full matrix.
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

// Four independent chains is enough to hide FMA latency for a 4-8 cycle pipeline.
#define MAKE_FMA(SUF, LMUL_SUF, VT, MVL)                                              \
static double fma_##SUF(size_t iters, size_t * macs) {                                \
    const size_t vl = __riscv_vsetvlmax_e32##LMUL_SUF();                              \
    VT a0 = __riscv_vfmv_v_f_f32##LMUL_SUF(1.0f, vl);                                 \
    VT a1 = __riscv_vfmv_v_f_f32##LMUL_SUF(2.0f, vl);                                 \
    VT a2 = __riscv_vfmv_v_f_f32##LMUL_SUF(3.0f, vl);                                 \
    VT a3 = __riscv_vfmv_v_f_f32##LMUL_SUF(4.0f, vl);                                 \
    const VT m = __riscv_vfmv_v_f_f32##LMUL_SUF(1.000001f, vl);                       \
    const double t0 = now_s();                                                        \
    for (size_t i = 0; i < iters; ++i) {                                              \
        a0 = __riscv_vfmacc_vv_f32##LMUL_SUF(a0, m, m, vl);                           \
        a1 = __riscv_vfmacc_vv_f32##LMUL_SUF(a1, m, m, vl);                           \
        a2 = __riscv_vfmacc_vv_f32##LMUL_SUF(a2, m, m, vl);                           \
        a3 = __riscv_vfmacc_vv_f32##LMUL_SUF(a3, m, m, vl);                           \
    }                                                                                 \
    const double dt = now_s() - t0;                                                   \
    *macs = iters * 4 * vl;                                                           \
    return dt;                                                                        \
}

MAKE_FMA(m1, m1, vfloat32m1_t, 1)
MAKE_FMA(m2, m2, vfloat32m2_t, 2)
MAKE_FMA(m4, m4, vfloat32m4_t, 4)
MAKE_FMA(m8, m8, vfloat32m8_t, 8)

typedef double (*fn_t)(size_t, size_t *);

int main() {
    bind_a100();
    long vlenb; __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
    printf("cpu=%d vlenb=%ld  vlmax: m1=%zu m2=%zu m4=%zu m8=%zu\n", sched_getcpu(), vlenb,
           __riscv_vsetvlmax_e32m1(), __riscv_vsetvlmax_e32m2(),
           __riscv_vsetvlmax_e32m4(), __riscv_vsetvlmax_e32m8());

    const struct { const char * name; fn_t fn; } arms[] = {
        { "m1", fma_m1 }, { "m2", fma_m2 }, { "m4", fma_m4 }, { "m8", fma_m8 },
    };
    const size_t iters = 20000000;

    printf("\n  1 thread, by LMUL (GMAC/s):\n");
    for (const auto & a : arms) {
        size_t macs = 0;
        const double dt = a.fn(iters, &macs);
        printf("    %-3s  %6.2f\n", a.name, (double) macs / dt / 1e9);
    }

    printf("\n  thread scaling, best LMUL per thread count (GMAC/s aggregate | per core):\n");
    for (int nth : { 1, 2, 4, 8 }) {
        double best = 0; const char * bestn = "";
        for (const auto & a : arms) {
            std::vector<std::thread> th;
            std::vector<size_t> pm(nth, 0);
            std::vector<double> pt(nth, 0.0);
            for (int t = 0; t < nth; ++t) {
                th.emplace_back([&, t]() { pt[t] = a.fn(iters, &pm[t]); });
            }
            for (auto & e : th) e.join();
            size_t tot = 0; double wall = 0;
            for (int t = 0; t < nth; ++t) { tot += pm[t]; if (pt[t] > wall) wall = pt[t]; }
            const double gm = (double) tot / wall / 1e9;
            if (gm > best) { best = gm; bestn = a.name; }
        }
        printf("    %d thread(s)  %6.2f  |  %5.2f   (best %s)\n", nth, best, best / nth, bestn);
    }

    printf("\n  cross-checks:\n");
    printf("    q4_0 MUL_MAT 37-45 GMAC/s/core, against this fp32 peak -> the vmadot int path\n");
    printf("    f32 MUL_MAT 2048x256 = 3.4 GMAC/s/core -> share of fp32 peak = ?\n");
    return 0;
}
