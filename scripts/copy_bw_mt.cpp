// Is 19.6 GB/s a one-core load limit or the DRAM bus?
//
// copy_bw_size.cpp showed a single thread reading 19-20 GB/s at every working-set size,
// including a 1 MiB one that lives in the 4 MB L2. A flat curve that ignores the cache says
// the limit is the load pipeline of one core, not memory. The model streams its weights with
// 8 threads and aggregates 19.4 GB/s, which would then be a kernel that is NOT saturating
// DRAM, and decode would have real headroom (FINDINGS 92.2 assumed it was at the wall).
//
// So: same read, N threads over disjoint slices of one large buffer, and report the aggregate.
// If the aggregate climbs well past 20 GB/s, the bus is wider than one core can pull and the
// streaming kernels are the lever. If it stays near 20, DRAM is the wall and 92.2 holds.
//
// Build:  g++ -O2 -pthread -o copy_bw_mt copy_bw_mt.cpp
// Run:    GD_BIND_A100=1 ./copy_bw_mt

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

static double now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void bind_a100() {
    if (const char * b = getenv("GD_BIND_A100")) {
        if (*b && strcmp(b, "0") != 0) {
            const int fd = open("/proc/set_ai_thread", O_WRONLY);
            if (fd >= 0) {
                if (write(fd, "0", 1) < 0) {}
                close(fd);
            }
        }
    }
}

static volatile uint64_t g_sink = 0;

static double read_range(const uint8_t * p, size_t n) {
    const uint64_t * q = (const uint64_t *) p;
    uint64_t acc = 0;
    const size_t n64 = n / 8;
    const double t0 = now_s();
    for (size_t i = 0; i < n64; ++i) {
        acc += q[i];
    }
    const double t1 = now_s();
    // Without a real sink the compiler deletes the whole loop; the first version of this
    // file reported 4630 GB/s for exactly that reason.
    g_sink = acc;
    return t1 - t0;
}

int main() {
    bind_a100();

    const size_t total_mb = 512;
    const size_t total = total_mb * 1024u * 1024u;
    std::vector<uint8_t> buf(total);
    memset(buf.data(), 0x5a, total);   // resident before timing

    printf("%6s %12s %12s\n", "threads", "GB/s", "per-thread");
    for (int nt = 1; nt <= 8; ++nt) {
        const size_t per = total / (size_t) nt;
        double best = 0.0;
        for (int k = 0; k < 3; ++k) {
            std::vector<double> dt((size_t) nt, 0.0);
            const double t0 = now_s();
            std::vector<std::thread> th;
            th.reserve((size_t) nt);
            for (int t = 0; t < nt; ++t) {
                th.emplace_back([&, t]() {
                    dt[(size_t) t] = read_range(buf.data() + per * (size_t) t, per);
                });
            }
            for (auto & h : th) {
                h.join();
            }
            const double t1 = now_s();
            const double g = (double) (per * (size_t) nt) / (t1 - t0) / 1e9;
            if (g > best) best = g;
        }
        printf("%6d %12.2f %12.2f\n", nt, best, best / nt);
    }

    printf("\n(the model streams weights with -t 8 and aggregates 19.4 GB/s on decode)\n");
    return 0;
}
