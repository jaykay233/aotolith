// What copy bandwidth can each cluster actually reach?
//
// FINDINGS 90 measured CONCAT (a row-wise memcpy) at 2.26 GB/s and SSM_CONV (a blocked
// transpose) at 1.71 GB/s on the A100 cluster, while this document has been using
// 19.7-20.4 GB/s as "DRAM". That number was measured on X100 (86.3, 89.4), so per 89 it
// is not a valid yardstick for the A100-resident model.
//
// This measures, on whichever cluster the caller is on:
//   1. memcpy of a 279 MB buffer (the size of one SSM conv state), 8 threads
//   2. a row-wise copy with a 12-byte prefix, i.e. exactly the CONCAT pattern
//   3. the read side only
// so the answer to "is CONCAT slow or is it at the wall" is a measurement, not a guess.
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

static double now_s() {
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

static void bind_a100() {
    if (const char * b = getenv("GD_BIND_A100"); b && *b && strcmp(b, "0") != 0) {
        const int fd = open("/proc/set_ai_thread", O_WRONLY);
        if (fd >= 0) {
            if (write(fd, "0", 1) < 0) {}
            close(fd);
        }
    }
}

int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 8;
    bind_a100();

    long vlenb;
    __asm__ volatile("csrr %0, vlenb" : "=r"(vlenb));
    printf("cpu=%d vlenb=%ld threads=%d\n", sched_getcpu(), vlenb, nth);

    // one SSM conv state: 8514 x 8192 floats
    const size_t nrow = 8514, nch = 8192;
    const size_t bytes = nrow * nch * sizeof(float);
    float * src = (float *) aligned_alloc(64, bytes);
    float * dst = (float *) aligned_alloc(64, bytes);
    if (!src || !dst) { printf("alloc failed\n"); return 1; }
    for (size_t i = 0; i < nrow * nch; i += 1024) src[i] = (float) (i & 0x3F);
    memset(dst, 0, bytes);

    auto run = [&](int kind) -> double {
        std::vector<std::thread> th;
        std::vector<double> part(nth, 0.0);
        for (int t = 0; t < nth; ++t) {
            th.emplace_back([&, t]() {
                const double t0 = now_s();
                if (kind == 0) {
                    // flat memcpy split by bytes
                    const size_t per = (bytes + nth - 1) / nth;
                    const size_t b0 = per * t, b1 = std::min(b0 + per, bytes);
                    if (b0 < b1) memcpy((char *) dst + b0, (char *) src + b0, b1 - b0);
                } else if (kind == 1) {
                    // CONCAT pattern: 12-byte prefix then 34044 bytes, per row of dst
                    for (size_t r = t; r < nrow; r += nth) {
                        char * d = (char *) dst + r * nch * sizeof(float);
                        const char * s = (const char *) src + r * nch * sizeof(float);
                        memcpy(d, s, 12);
                        memcpy(d + 12, s + 12, nch * sizeof(float) - 12);
                    }
                } else {
                    // read only: sum, so nothing is optimised away
                    volatile float acc = 0;
                    const size_t per = (nrow * nch + nth - 1) / nth;
                    const size_t b0 = per * t, b1 = std::min(b0 + per, nrow * nch);
                    for (size_t i = b0; i < b1; i += 16) acc += src[i];
                    (void) acc;
                }
                part[t] = now_s() - t0;
            });
        }
        for (auto & e : th) e.join();
        double m = 0;
        for (double v : part) if (v > m) m = v;
        return m;
    };

    const char * names[] = { "flat memcpy 279 MB", "row-copy 12B+34044B (CONCAT)", "read only 279 MB" };
    for (int kind = 0; kind < 3; ++kind) {
        run(kind);   // fault in
        double best = 1e9;
        for (int r = 0; r < 3; ++r) best = std::min(best, run(kind));
        const double moved = kind == 2 ? (double) bytes : 2.0 * (double) bytes;   // GB
        printf("  %-30s %7.1f ms  %5.2f GB/s (moved %.0f MB)\n",
               names[kind], best * 1e3, moved / 1e9 / best, moved / 1e6);
    }
    return 0;
}
