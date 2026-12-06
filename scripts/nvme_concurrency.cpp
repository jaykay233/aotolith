// How much read bandwidth does this NVMe deliver, and at what concurrency?
//
// Decode spends 156 of 266 ms/token on expert reads - 54 misses of 1.69 MiB, aggregated
// to ~583 MiB/s with the installer reporting par=2.08 across four io threads. Two very
// different explanations fit that number, and they call for opposite fixes:
//
//   device      ~583 MiB/s is what the drive gives no matter how many streams ask, so the
//               only lever is reading fewer bytes (a cache/prediction problem).
//   concurrency the drive can do more, but four preadv streams are not enough to saturate
//               it, so the lever is more threads or larger requests.
//
// This reads the real experts file at the real expert granularity (1.6875 MiB, one packed
// gate|up|down span) at offsets spread across all 40 layers, so the working set exceeds
// page cache and the numbers reflect the device. It sweeps thread counts and request
// sizes, and reports aggregate MiB/s from the wall clock.
//
// Build: g++ -O2 -pthread nvme_concurrency.cpp -o nvme_concurrency
// Run:   ./nvme_concurrency /home/bianbu/models/v47
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/uio.h>
#include <unistd.h>

static double now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e9 + (double) ts.tv_nsec;
}

static constexpr int64_t kLayerBytes  = 452984832;    // 432 MiB, 256 experts
static constexpr int64_t kExpertBytes = kLayerBytes / 256;  // 1.6875 MiB
static constexpr int    kLayers       = 40;

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "/home/bianbu/models/v47";
    // Expert offsets are scattered per layer, so this plus kLayers sets the working set.
    // A set larger than page cache is the only way to see the device rather than RAM.
    const int per_layer = argc > 2 ? std::atoi(argv[2]) : 8;

    struct Case { int n_threads; int64_t req_bytes; const char * label; };
    std::vector<Case> cases;
    for (int t : { 1, 2, 4, 8 }) cases.push_back({ t, kExpertBytes, "1 expert (1.69 MiB)" });

    const int reads_per_layer = per_layer;
    const int total_reads     = kLayers * reads_per_layer;

    std::printf("reading %d x %lld B across %d layers; working set %.0f MiB > page cache\n\n",
                total_reads, (long long) kExpertBytes, kLayers,
                (double) total_reads * (double) kExpertBytes / 1048576.0);
    std::printf("  %-6s %-24s %9s %10s %10s\n", "thr", "request", "ms", "MiB/s", "MiB/s/thr");

    for (auto & c : cases) {
        // Open every layer so the fd work is excluded from the timing.
        std::vector<int> fds(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            char path[512];
            std::snprintf(path, sizeof(path), "%s/layer_%03d.bin", dir.c_str(), l);
            fds[l] = open(path, O_RDONLY);
            if (fds[l] < 0) {
                std::fprintf(stderr, "open %s: %s\n", path, std::strerror(errno));
                return 1;
            }
        }

        // One buffer per thread, sized for the largest request.
        const int64_t buf_bytes = std::max<int64_t>(c.req_bytes, (int64_t) kExpertBytes);
        std::vector<std::vector<uint8_t>> bufs((size_t) c.n_threads, std::vector<uint8_t>((size_t) buf_bytes));

        std::atomic<int>          next{ 0 };
        std::atomic<int64_t>      bytes{ 0 };
        std::vector<std::thread>  threads;
        const double              t0 = now_ns();

        for (int th = 0; th < c.n_threads; ++th) {
            threads.emplace_back([&, th]() {
                uint8_t * buf = bufs[(size_t) th].data();
                for (;;) {
                    const int i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= total_reads) break;
                    const int     layer  = i / reads_per_layer;
                    const int     within = i % reads_per_layer;
                    const int64_t nreq   = (c.req_bytes + kExpertBytes - 1) / kExpertBytes;
                    int64_t       off    = (int64_t) ((within * 256 / reads_per_layer) % 256) * kExpertBytes;
                    int64_t       want   = std::min(c.req_bytes, kLayerBytes - off);
                    // Stay inside the request size even when it is a multiple of an expert.
                    if (nreq > 1) want = c.req_bytes;
                    (void) want;

                    int64_t done = 0;
                    while (done < want) {
                        const ssize_t r = pread(fds[layer], buf + done, (size_t) (want - done), off + done);
                        if (r <= 0) {
                            if (r < 0 && errno == EINTR) continue;
                            break;
                        }
                        done += r;
                    }
                    bytes.fetch_add(done, std::memory_order_relaxed);
                }
            });
        }
        for (auto & t : threads) t.join();
        const double elapsed = (now_ns() - t0) / 1e9;

        for (int l = 0; l < kLayers; ++l) close(fds[l]);

        const double mib = (double) bytes.load() / 1048576.0;
        std::printf("  %-6d %-24s %9.1f %10.1f %10.1f\n",
                    c.n_threads,
                    (c.req_bytes == kExpertBytes) ? c.label
                                                  : (std::to_string(c.req_bytes / 1024) + " KiB").c_str(),
                    elapsed * 1e3, mib / elapsed, mib / elapsed / c.n_threads);
    }

    std::printf("\nIf MiB/s rises with threads, the installer is under-parallel, not the drive.\n"
                "If it is flat, 583 MiB/s is the device and only fewer bytes will help.\n");
    return 0;
}
