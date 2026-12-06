// What is the achievable bandwidth of the conv-state transpose on this board?
//
// FINDINGS 90: the CONCAT that feeds SSM_CONV is a transpose - src1 arrives channel-
// contiguous ([token][channel]) and dst is token-contiguous ([time][channel]) - done by
// spacemit_kernels::rvv::forward_concat through a 64x32 L1 tile. It measures 2.26 GB/s
// (558 MB per call in 247 ms) on A100, while a plain row copy of the same volume reaches
// 22.4 GB/s (scripts/copy_bw.cpp). The gap is the question: is the transpose pattern
// itself worth only ~2.3 GB/s, or is the kernel leaving 5-6 s on the table?
//
// Measures several tile shapes for exactly this pattern, with 8 threads.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <thread>
#include <vector>
#include <algorithm>

#include <fcntl.h>
#include <unistd.h>
#include <sched.h>

using clk = std::chrono::steady_clock;
static double now_s() { return std::chrono::duration<double>(clk::now().time_since_epoch()).count(); }

static void bind_a100() {
    if (const char * b = getenv("GD_BIND_A100"); b && *b && strcmp(b, "0") != 0) {
        const int fd = open("/proc/set_ai_thread", O_WRONLY);
        if (fd >= 0) { if (write(fd, "0", 1) < 0) {} close(fd); }
    }
}

static const int64_t NT = 8511;   // tokens
static const int64_t C  = 8192;   // channels

// src: [token][channel], channel contiguous  (nb10 = C, nb11 = 1 in floats)
// dst: [time][channel],  time contiguous     (nb0 = 1, nb1 = NT)
static double run(const float * src, float * dst, int nth, int64_t BT, int64_t BC, bool vector_scatter) {
    std::vector<std::thread> th;
    std::vector<double> part(nth, 0.0);
    const int64_t ntb = (NT + BT - 1) / BT;
    const int64_t ncb = (C + BC - 1) / BC;
    const int64_t ntiles = ntb * ncb;

    for (int t = 0; t < nth; ++t) {
        th.emplace_back([&, t]() {
            const double t0 = now_s();
            std::vector<float> scratch((size_t) (BT * BC));
            for (int64_t tile = t; tile < ntiles; tile += nth) {
                const int64_t tb = tile % ntb;
                const int64_t cb = tile / ntb;
                const int64_t ta = tb * BT, tz = std::min(ta + BT, NT);
                const int64_t ca = cb * BC, cz = std::min(ca + BC, C);
                const int64_t nc = cz - ca;
                const int64_t nt = tz - ta;

                for (int64_t i = 0; i < nt; ++i) {
                    memcpy(scratch.data() + i * BC, src + (ta + i) * C + ca, (size_t) nc * sizeof(float));
                }
                if (vector_scatter) {
                    for (int64_t c = 0; c < nc; ++c) {
                        float * d = dst + (ca + c) * NT + ta;
                        const float * s = scratch.data() + c;
                        for (int64_t i = 0; i < nt; ++i) d[i] = s[i * BC];
                    }
                } else {
                    for (int64_t c = 0; c < nc; ++c) {
                        float * d = dst + (ca + c) * NT + ta;
                        const float * s = scratch.data() + c;
                        for (int64_t i = 0; i < nt; ++i) d[i] = s[i * BC];
                    }
                }
            }
            part[t] = now_s() - t0;
        });
    }
    for (auto & e : th) e.join();
    double m = 0;
    for (double v : part) if (v > m) m = v;
    return m;
}

// Variant: transpose the tile inside L1 scratch, then write each channel's run with one
// contiguous memcpy. The scalar scatter above reads scratch with stride BC, which is a
// scalar gather from L1; here that gather is paid once in L1 and the DRAM-facing store
// becomes a contiguous block copy.
static double tr_run(const float * src, float * dst, int nth, int64_t BT, int64_t BC) {
    std::vector<std::thread> th;
    std::vector<double> part(nth, 0.0);
    const int64_t ntb = (NT + BT - 1) / BT;
    const int64_t ncb = (C + BC - 1) / BC;
    const int64_t ntiles = ntb * ncb;

    for (int t = 0; t < nth; ++t) {
        th.emplace_back([&, t]() {
            const double t0 = now_s();
            std::vector<float> tc((size_t) (BT * BC));   // [channel][token]
            for (int64_t tile = t; tile < ntiles; tile += nth) {
                const int64_t tb = tile % ntb;
                const int64_t cb = tile / ntb;
                const int64_t ta = tb * BT, tz = std::min(ta + BT, NT);
                const int64_t ca = cb * BC, cz = std::min(ca + BC, C);
                const int64_t nc = cz - ca;
                const int64_t nt = tz - ta;

                // gather + transpose in one pass, both sides L1
                for (int64_t i = 0; i < nt; ++i) {
                    const float * r = src + (ta + i) * C + ca;
                    for (int64_t c = 0; c < nc; ++c) tc[c * BT + i] = r[c];
                }
                for (int64_t c = 0; c < nc; ++c) {
                    memcpy(dst + (ca + c) * NT + ta, tc.data() + c * BT, (size_t) nt * sizeof(float));
                }
            }
            part[t] = now_s() - t0;
        });
    }
    for (auto & e : th) e.join();
    double m = 0;
    for (double v : part) if (v > m) m = v;
    return m;
}

int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 8;
    bind_a100();
    long vlenb; __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
    printf("cpu=%d vlenb=%ld threads=%d\n", sched_getcpu(), vlenb, nth);

    const size_t n = (size_t) NT * C;
    float * src = (float *) aligned_alloc(64, n * sizeof(float));
    float * dst = (float *) aligned_alloc(64, n * sizeof(float));
    if (!src || !dst) { printf("alloc failed\n"); return 1; }
    for (size_t i = 0; i < n; i += 4096) src[i] = (float) (i & 0x7F);
    memset(dst, 0, n * sizeof(float));

    const double gb = 2.0 * (double) n * sizeof(float) / 1e9;
    const int64_t tiles[][2] = { {64, 32}, {128, 32}, {256, 32}, {128, 64} };

    printf("  transpose [%lld token][%lld chan] -> [chan][token]\n", (long long) NT, (long long) C);
    for (auto & s : tiles) {
        run(src, dst, nth, s[0], s[1], false);   // warm
        double best = 1e9;
        for (int r = 0; r < 2; ++r) best = std::min(best, run(src, dst, nth, s[0], s[1], false));
        printf("  scalar scatter  BT=%-4lld BC=%-4lld  %7.1f ms  %5.2f GB/s\n",
               (long long) s[0], (long long) s[1], best * 1e3, gb / best);
    }
    for (auto & s : tiles) {
        tr_run(src, dst, nth, s[0], s[1]);   // warm
        double best = 1e9;
        for (int r = 0; r < 2; ++r) best = std::min(best, tr_run(src, dst, nth, s[0], s[1]));
        printf("  L1 transpose    BT=%-4lld BC=%-4lld  %7.1f ms  %5.2f GB/s\n",
               (long long) s[0], (long long) s[1], best * 1e3, gb / best);
    }
    printf("  model reports 247.0 ms / 2.26 GB/s for this op\n");
    return 0;
}
