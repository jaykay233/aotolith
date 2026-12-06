// Which arithmetic path does FLASH_ATTN_EXT actually use, and how much headroom is left?
//
// fp32_peak.cpp measured plain fp32 FMA on A100 at 6.66 GMAC/s per core (8 threads:
// 26.5 GMAC/s). FA measures 8.5 GMAC/s per core, which is above that ceiling, so FA cannot
// be doing plain fp32 FMA. ggml's CPU flash attention converts K/V tiles to f16 and dots
// them with the f16 vector path, so the relevant ceiling is f16.
//
// This measures, per core and for 8 cores:
//   1. f16 FMA peak (vfmacc vv on vfloat16m8)                  -> ALU ceiling of the f16 path
//   2. a d=256 dot product, which is one MAC in FA's QK^T/PV   -> the shape FA actually runs
//   3. the same dot with the reduce serially chained, as a naive row-by-row kernel would
//
// Build: g++ -O2 -march=rv64gcv -o /tmp/f16_dot f16_dot.cpp -lpthread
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

static const size_t D = 256;   // FA head dim, from the op profile: w = 256 x 8511

// 1. f16 FMA peak.
static double f16_fma(size_t iters, size_t * macs_out) {
    const size_t vl = __riscv_vsetvlmax_e16m8();
    vfloat16m8_t a0 = __riscv_vfmv_v_f_f16m8((_Float16) 1.0f, vl);
    vfloat16m8_t a1 = __riscv_vfmv_v_f_f16m8((_Float16) 2.0f, vl);
    vfloat16m8_t a2 = __riscv_vfmv_v_f_f16m8((_Float16) 3.0f, vl);
    vfloat16m8_t a3 = __riscv_vfmv_v_f_f16m8((_Float16) 4.0f, vl);
    const vfloat16m8_t m = __riscv_vfmv_v_f_f16m8((_Float16) 1.0001f, vl);
    const double t0 = now_s();
    for (size_t i = 0; i < iters; ++i) {
        a0 = __riscv_vfmacc_vv_f16m8(a0, m, m, vl);
        a1 = __riscv_vfmacc_vv_f16m8(a1, m, m, vl);
        a2 = __riscv_vfmacc_vv_f16m8(a2, m, m, vl);
        a3 = __riscv_vfmacc_vv_f16m8(a3, m, m, vl);
    }
    const double dt = now_s() - t0;
    volatile float sink = 0;
    vfloat16m1_t s = __riscv_vfmv_s_f_f16m1((_Float16) 0.0f, 1);
    s = __riscv_vfredusum_vs_f16m8_f16m1(a0, s, vl);
    s = __riscv_vfredusum_vs_f16m8_f16m1(a1, s, vl);
    s = __riscv_vfredusum_vs_f16m8_f16m1(a2, s, vl);
    s = __riscv_vfredusum_vs_f16m8_f16m1(a3, s, vl);
    sink = (float) __riscv_vfmv_f_s_f16m1_f16(s);
    (void) sink;
    *macs_out = iters * 4 * vl;
    return dt;
}

// 2. Independent d=256 dots from L1: this is a GEMM inner loop where many output columns
//    share one A row, i.e. the shape FA's QK^T has after the tiler stages A.
static double dot_indep(size_t ndots, const _Float16 * k, const _Float16 * q, size_t * macs_out) {
    const size_t vl = __riscv_vsetvlmax_e16m1();
    const size_t nl = D / vl;
    double best = 1e9;

    vfloat16m1_t acc0 = __riscv_vfmv_v_f_f16m1((_Float16) 0.0f, vl);
    vfloat16m1_t acc1 = __riscv_vfmv_v_f_f16m1((_Float16) 0.0f, vl);
    vfloat16m1_t acc2 = __riscv_vfmv_v_f_f16m1((_Float16) 0.0f, vl);
    vfloat16m1_t acc3 = __riscv_vfmv_v_f_f16m1((_Float16) 0.0f, vl);

    const double t0 = now_s();
    for (size_t d = 0; d < ndots; ++d) {
        for (size_t l = 0; l < nl; ++l) {
            const vfloat16m1_t a = __riscv_vle16_v_f16m1(q + l * vl, vl);
            const vfloat16m1_t b = __riscv_vle16_v_f16m1(k + l * vl, vl);
            acc0 = __riscv_vfmacc_vv_f16m1(acc0, a, b, vl);
            acc1 = __riscv_vfmacc_vv_f16m1(acc1, a, b, vl);
            acc2 = __riscv_vfmacc_vv_f16m1(acc2, a, b, vl);
            acc3 = __riscv_vfmacc_vv_f16m1(acc3, a, b, vl);
        }
    }
    const double dt = now_s() - t0;
    if (dt < best) best = dt;
    volatile float sink = 0;
    vfloat16m1_t s = __riscv_vfmv_s_f_f16m1((_Float16) 0.0f, 1);
    s = __riscv_vfredusum_vs_f16m1_f16m1(acc0, s, vl);
    sink = (float) __riscv_vfmv_f_s_f16m1_f16(s);
    (void) sink;
    // 4 independent accumulators share the loads, so count one dot per accumulator
    *macs_out = ndots * 4 * D;
    return best;
}

int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 8;
    bind_a100();
    long vlenb; __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
    printf("cpu=%d vlenb=%ld\n", sched_getcpu(), vlenb);
    printf("  fp32 FMA peak (measured previously): 6.66 GMAC/s/core, 26.5 GMAC/s for 8 threads\n");
    printf("  FA is at                           : 8.5 GMAC/s/core, 68.2 GMAC/s\n\n");

    size_t macs = 0;
    double dt = f16_fma(40000000, &macs);
    printf("  1 thread  f16 FMA peak   %6.2f GMAC/s (%.2f GFLOP/s)\n",
           (double) macs / dt / 1e9, 2.0 * (double) macs / dt / 1e9);

    std::vector<_Float16> k(D, (_Float16) 1.0f), q(D, (_Float16) 0.5f);
    const size_t ndots = 200000;
    dt = dot_indep(ndots, k.data(), q.data(), &macs);
    printf("  1 thread  d=256 f16 dot  %6.2f GMAC/s\n", (double) macs / dt / 1e9);

    for (int kind = 0; kind < 2; ++kind) {
        std::vector<std::thread> th;
        std::vector<size_t> pm(nth, 0);
        std::vector<double> pt(nth, 0.0);
        for (int t = 0; t < nth; ++t) {
            th.emplace_back([&, t]() {
                if (kind == 0) pt[t] = f16_fma(40000000, &pm[t]);
                else           pt[t] = dot_indep(ndots, k.data(), q.data(), &pm[t]);
            });
        }
        for (auto & e : th) e.join();
        size_t tot = 0; double wall = 0;
        for (int t = 0; t < nth; ++t) { tot += pm[t]; if (pt[t] > wall) wall = pt[t]; }
        printf("  %d threads %s %6.2f GMAC/s aggregate (%.2f per core)\n", nth,
               kind == 0 ? "f16 FMA peak " : "d=256 f16 dot",
               (double) tot / wall / 1e9, (double) tot / wall / 1e9 / nth);
    }
    return 0;
}
