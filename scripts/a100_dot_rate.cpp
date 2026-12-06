// How fast can a d=256 f32 dot product run on one A100 core?
//
// FLASH_ATTN_EXT measures 68.2 GMAC/s aggregate over 8 threads = 8.5 GMAC/s per core, and its
// entire inner structure is a d=256 dot. A register-only FMA loop is not a valid proxy: the
// optimiser folded it and reported 920 GMAC/s per core. So here the operands come from a
// 512 KB array that stays inside the 4 MB L2 and the result accumulates into a volatile sink.
//
// Reports GMAC/s per core and aggregate for:
//   1. one key row per dot   - the horizontal reduction dominates
//   2. four key rows per dot - one q load, four accumulators, reductions amortised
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

static void dot_1(const float * q, const float * k, size_t ndots, double * dt, size_t * macs) {
    const size_t vl = __riscv_vsetvlmax_e32m8();
    const vfloat32m8_t vq = __riscv_vle32_v_f32m8(q, vl);
    float acc = 0;
    const double t0 = now_s();
    for (size_t n = 0; n < ndots; ++n) {
        const vfloat32m8_t vk = __riscv_vle32_v_f32m8(k + (n % NK) * D, vl);
        const vfloat32m8_t vm = __riscv_vfmul_vv_f32m8(vq, vk, vl);
        vfloat32m1_t s = __riscv_vfmv_s_f_f32m1(0.0f, 1);
        s = __riscv_vfredusum_vs_f32m8_f32m1(vm, s, vl);
        acc += __riscv_vfmv_f_s_f32m1_f32(s);
    }
    *dt = now_s() - t0;
    s_sink = acc;
    *macs = ndots * D;
}

static void dot_4(const float * q, const float * k, size_t ndots, double * dt, size_t * macs) {
    const size_t vl = __riscv_vsetvlmax_e32m8();
    const vfloat32m8_t vq = __riscv_vle32_v_f32m8(q, vl);
    float acc = 0;
    const size_t n4 = ndots / 4;
    const double t0 = now_s();
    for (size_t n = 0; n < n4; ++n) {
        const size_t base = (n * 4) % NK;
        const vfloat32m8_t m0 = __riscv_vfmul_vv_f32m8(vq, __riscv_vle32_v_f32m8(k + ((base + 0) % NK) * D, vl), vl);
        const vfloat32m8_t m1 = __riscv_vfmul_vv_f32m8(vq, __riscv_vle32_v_f32m8(k + ((base + 1) % NK) * D, vl), vl);
        const vfloat32m8_t m2 = __riscv_vfmul_vv_f32m8(vq, __riscv_vle32_v_f32m8(k + ((base + 2) % NK) * D, vl), vl);
        const vfloat32m8_t m3 = __riscv_vfmul_vv_f32m8(vq, __riscv_vle32_v_f32m8(k + ((base + 3) % NK) * D, vl), vl);
        vfloat32m1_t s = __riscv_vfmv_s_f_f32m1(0.0f, 1);
        s = __riscv_vfredusum_vs_f32m8_f32m1(m0, s, vl);
        s = __riscv_vfredusum_vs_f32m8_f32m1(m1, s, vl);
        s = __riscv_vfredusum_vs_f32m8_f32m1(m2, s, vl);
        s = __riscv_vfredusum_vs_f32m8_f32m1(m3, s, vl);
        acc += __riscv_vfmv_f_s_f32m1_f32(s);
    }
    *dt = now_s() - t0;
    s_sink = acc;
    *macs = n4 * 4 * D;
}

static void run_arm(int kind, int nth, const std::vector<float> & qf, const std::vector<float> & kf,
                    const char * name) {
    const size_t ndots = 40000;
    std::vector<std::thread> th;
    std::vector<size_t> pm(nth, 0);
    std::vector<double> pt(nth, 0.0);
    for (int t = 0; t < nth; ++t) {
        th.emplace_back([&, t]() {
            if (kind == 0) dot_1(qf.data(), kf.data(), ndots, &pt[t], &pm[t]);
            else           dot_4(qf.data(), kf.data(), ndots, &pt[t], &pm[t]);
        });
    }
    for (auto & e : th) e.join();
    size_t tot = 0;
    double wall = 0;
    for (int t = 0; t < nth; ++t) { tot += pm[t]; if (pt[t] > wall) wall = pt[t]; }
    const double gm = (double) tot / wall / 1e9;
    printf("  %-26s %7.1f ms  %6.2f GMAC/s aggregate  %6.2f per core\n",
           name, wall * 1e3, gm, gm / nth);
}

int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 8;
    bind_a100();
    long vlenb; __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
    printf("cpu=%d vlenb=%ld threads=%d D=%zu NK=%zu (%.0f KB, L2 resident)\n",
           sched_getcpu(), vlenb, nth, D, NK, (double) (NK * D * 4) / 1024.0);
    printf("  FA reference: 8.5 GMAC/s per core, 68.2 aggregate over 8 threads\n\n");

    std::vector<float> qf(D, 0.5f), kf(NK * D);
    for (size_t i = 0; i < NK * D; ++i) kf[i] = 1e-3f * (float) (i % 97);

    run_arm(0, nth, qf, kf, "f32 dot, 1 row per dot");
    run_arm(1, nth, qf, kf, "f32 dot, 4 rows per dot");
    return 0;
}
