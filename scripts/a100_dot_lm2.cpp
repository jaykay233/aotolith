// How fast can a d=256 f32 dot product run on one A100 core, at safe register pressure?
//
// FLASH_ATTN_EXT measures 68.2 GMAC/s aggregate over 8 threads = 8.5 GMAC/s per core, and its
// entire inner structure is a d=256 dot. Two earlier attempts are why this file looks the way
// it does:
//   - a register-only FMA loop was folded by the optimiser (reported 920 GMAC/s per core)
//   - holding a vfloat32m8_t (256 lanes = 1 KB) live across the loop tripped the stack canary,
//     because the spill slot is not aligned for a group that wide
// So this keeps everything at LMUL=2 (64 lanes = 256 B), which is also closer to the register
// budget a real multi-row GEMM tile has, and reads operands from L2.
//
// Variants, all counting ndots*256 MACs:
//   1. one key row per dot          - the horizontal reduction dominates
//   2. two key rows per dot         - one q load shared
//   3. four key rows per dot        - what a GEMM tiler gets to do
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

static const size_t D  = 256;
static const size_t NK = 512;

static volatile float s_sink;

// One row of dot products: q[256] against one k row, as 4 x LMUL=2 fma.
static inline float dot_row(const float * q, const float * k) {
    const size_t vl = __riscv_vsetvlmax_e32m2();
    const size_t nl = D / vl;                  // 4 at vlenb=128
    vfloat32m2_t acc = __riscv_vfmv_v_f_f32m2(0.0f, vl);
    for (size_t l = 0; l < nl; ++l) {
        acc = __riscv_vfmacc_vv_f32m2(acc, __riscv_vle32_v_f32m2(q + l * vl, vl),
                                          __riscv_vle32_v_f32m2(k + l * vl, vl), vl);
    }
    vfloat32m1_t s = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    s = __riscv_vfredusum_vs_f32m2_f32m1(acc, s, vl);
    return __riscv_vfmv_f_s_f32m1_f32(s);
}

static void arm(int rows, const float * q, const float * k, size_t ndots,
                double * dt, size_t * macs) {
    float acc = 0;
    const size_t nblk = ndots / (size_t) rows;
    const double t0 = now_s();
    for (size_t n = 0; n < nblk; ++n) {
        const size_t base = (n * (size_t) rows) % NK;
        for (int r = 0; r < rows; ++r) {
            acc += dot_row(q, k + ((base + (size_t) r) % NK) * D);
        }
    }
    *dt = now_s() - t0;
    s_sink = acc;
    *macs = nblk * (size_t) rows * D;
}

static void run(int rows, int nth, const std::vector<float> & qf, const std::vector<float> & kf,
                const char * name) {
    const size_t ndots = 20000;
    std::vector<std::thread> th;
    std::vector<size_t> pm(nth, 0);
    std::vector<double> pt(nth, 0.0);
    for (int t = 0; t < nth; ++t) {
        th.emplace_back([&, t]() { arm(rows, qf.data(), kf.data(), ndots, &pt[t], &pm[t]); });
    }
    for (auto & e : th) e.join();
    size_t tot = 0;
    double wall = 0;
    for (int t = 0; t < nth; ++t) { tot += pm[t]; if (pt[t] > wall) wall = pt[t]; }
    const double gm = (double) tot / wall / 1e9;
    printf("  %-24s %7.1f ms  %6.2f GMAC/s aggregate  %6.2f per core\n",
           name, wall * 1e3, gm, gm / nth);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const int nth = argc > 1 ? atoi(argv[1]) : 8;
    bind_a100();
    long vlenb; __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
    printf("cpu=%d vlenb=%ld threads=%d  D=%zu NK=%zu (%.0f KB, L2)\n",
           sched_getcpu(), vlenb, nth, D, NK, (double) (NK * D * 4) / 1024.0);
    printf("  FA reference: 8.5 GMAC/s per core, 68.2 aggregate over 8 threads\n\n");

    std::vector<float> qf(D, 0.5f), kf(NK * D);
    for (size_t i = 0; i < NK * D; ++i) kf[i] = 1e-3f * (float) (i % 97);

    {
        float ref = 0.0f;
        for (size_t i = 0; i < D; ++i) ref += qf[i] * kf[i];
        const float got = dot_row(qf.data(), kf.data());
        const double rel = ref != 0.0f ? (double) (got - ref) / (double) ref : 0.0;
        printf("  check: scalar %.8f vs vector %.8f, rel diff %.2e %s\n\n",
               (double) ref, (double) got, rel, (rel < 1e-5) ? "OK" : "MISMATCH");
    }

    run(1, nth, qf, kf, "1 row per dot");
    run(2, nth, qf, kf, "2 rows per dot");
    run(4, nth, qf, kf, "4 rows per dot");
    return 0;
}
