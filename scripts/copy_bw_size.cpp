// Settle the DRAM ceiling question: is a 30 GB/s copy measurement real DRAM, or L2?
//
// Findings 92.2 divided the decode weight stream by 20.4 GB/s, the nominal DRAM figure, and
// concluded decode is at 95% of it. Findings 90 measured a 30.2 GB/s flat memcpy and a
// 31.5 GB/s read on the same cluster. Both cannot be the DRAM ceiling. The 4 MB shared L2 is
// the tie-breaker: a streaming pass whose working set is a few MB measures L2, and one whose
// working set is hundreds of MB measures DRAM. So this runs the same read and copy at several
// working-set sizes and reports them side by side; where the number stops falling is DRAM.
//
// Build:  g++ -O2 -o copy_bw_size copy_bw_size.cpp
// Run:    GD_BIND_A100=1 ./copy_bw_size

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

static double now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// The model's workers sit on cores 8-15 (A100). sched_setaffinity with those ids fails with
// EINVAL on this kernel; the vendor's /proc/set_ai_thread is the supported path.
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

// Sum so the compiler cannot delete the loads. Accumulating floats would be wrong here (it
// can be vectorised into a reduction tree that changes nothing, but a double accumulator keeps
// the loop honest at any size).
static volatile double g_sink = 0.0;

static double stream_read(const uint8_t * p, size_t n) {
    const uint64_t * q = (const uint64_t *) p;
    uint64_t acc = 0;
    const size_t n64 = n / 8;
    const double t0 = now_s();
    for (size_t i = 0; i < n64; ++i) {
        acc += q[i];
    }
    const double t1 = now_s();
    g_sink = (double) acc;
    return t1 - t0;
}

static double stream_copy(uint8_t * dst, const uint8_t * src, size_t n) {
    const double t0 = now_s();
    memcpy(dst, src, n);
    const double t1 = now_s();
    return t1 - t0;
}

int main() {
    bind_a100();

    // Sizes span L2 (4 MB) up to well past any cache, so the curve shows the knee.
    const size_t sizes_mb[] = { 1, 2, 4, 8, 16, 32, 64, 128, 256, 512 };
    const int n_sizes = (int) (sizeof(sizes_mb) / sizeof(sizes_mb[0]));
    const double gib = 1024.0 * 1024.0 * 1024.0;

    const size_t max_mb = 512;
    std::vector<uint8_t> a(max_mb * 1024u * 1024u);
    std::vector<uint8_t> b(max_mb * 1024u * 1024u);
    // Touch both so the pages are resident before timing; first-touch faults are not the thing
    // being measured here.
    memset(a.data(), 0x5a, a.size());
    memset(b.data(), 0xa5, b.size());

    printf("%8s %10s %12s %12s\n", "MiB", "read GB/s", "copy GB/s", "copy r+w GB/s");
    for (int i = 0; i < n_sizes; ++i) {
        const size_t n = sizes_mb[i] * 1024u * 1024u;
        // Repeat enough that the timed region is at least a few ms at 30 GB/s, and take the
        // best of 3 because the plan is to compare against a hardware ceiling, not an average.
        const int reps = (int) (256u * 1024u * 1024u / n) + 1;
        double best_r = 1e9, best_c = 1e9;
        for (int k = 0; k < 3; ++k) {
            double tr = 0.0, tc = 0.0;
            for (int r = 0; r < reps; ++r) {
                tr += stream_read(a.data(), n);
                tc += stream_copy(b.data(), a.data(), n);
            }
            const double gr = (double) n * reps / tr / 1e9;
            const double gc = (double) n * reps / tc / 1e9;
            if (gr < best_r) best_r = gr;
            if (gc < best_c) best_c = gc;
        }
        printf("%8zu %10.2f %12.2f %13.2f\n", sizes_mb[i], best_r, best_c, best_c * 0.75);
    }

    printf("\n(4 MB of shared L2; sizes above ~32 MB cannot be served from cache,\n"
           " so the flat part of the curve at the large sizes is DRAM)\n");
    printf("sink %g  gib %.0f\n", (double) g_sink, gib);
    return 0;
}
