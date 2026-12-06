// Is GDN's 1.5x gap caused by the MoE expert stream evicting its state?
//
// Measured shape, from the in-model profiler (findings 85): each GATED_DELTA_NET prefill call
// runs 32 chunks of one head each over 8511 tokens, and thread 0 handles 4 of them. Cost is
// 47.4 us per token-head. The same row walk at the same shape, standalone, costs 31.4 us
// (scripts/gdn_attn_stride.cpp: 267 ms per thread for 8511 tokens).
//
// Per token-head the walk touches the 64 KB state six times - decay read+write, dot(k) read,
// mad read+write, dot(q) read - which is 384 KB. That cannot come from DRAM: 384 KB in
// 47.4 us is 8.1 GB/s per thread, 65 GB/s across eight, well past the 19.7 GB/s the board
// measures. So the state has to be served from L1/L2, and anything that evicts it costs
// directly.
//
// In the real prefill, 22.8 GB of expert weights stream through the same caches over the
// pass. A 64 KB-per-head state against a 4 MB shared L2 with a 22.8 GB stream passing through
// is a plausible victim. This measures it directly: the same row walk, with and without a
// background thread streaming a large buffer, which is what the expert loader does.
//
// Build: g++ -O3 -march=rv64gcv_zfh -ffp-contract=off -pthread gdn_l2_pressure.cpp -o gdn_l2
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cmath>
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>
#include <riscv_vector.h>

static double now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e9 + (double) ts.tv_nsec;
}

static constexpr int S_v = 128;
static constexpr int H   = 32;

static float dot_ref(const float * x, const float * y, int n) {
    const int vlmax = (int) __riscv_vsetvlmax_e32m8();
    vfloat32m1_t vs   = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);
    for (int i = 0; i < n; i += vlmax) {
        const int          vl = (int) __riscv_vsetvl_e32m8(n - i);
        const vfloat32m8_t ax = __riscv_vle32_v_f32m8(&x[i], vl);
        const vfloat32m8_t ay = __riscv_vle32_v_f32m8(&y[i], vl);
        vsum = __riscv_vfmacc_vv_f32m8(vsum, ax, ay, vl);
    }
    vs = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vs, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vs);
}

static void mad_ref(float * d, const float * k, float s, int n) {
    const int vlmax = (int) __riscv_vsetvlmax_e32m8();
    for (int i = 0; i < n; i += vlmax) {
        const int          vl = (int) __riscv_vsetvl_e32m8(n - i);
        const vfloat32m8_t kv = __riscv_vle32_v_f32m8(&k[i], vl);
        vfloat32m8_t       r  = __riscv_vle32_v_f32m8(&d[i], vl);
        r = __riscv_vfmacc_vf_f32m8(r, s, kv, vl);
        __riscv_vse32_v_f32m8(&d[i], r, vl);
    }
}

// Exactly the shipped walk for K==1: decay, dot(k), mad, dot(q), one head over n_tokens.
// Records the section totals the way the in-model profiler does, so the standalone numbers
// and the model numbers being compared are the same quantity.
struct sections { double decay, dotk, mad, dotq; };

static void chunk(float * s_out, const float * k, const float * q, const float * v,
                  const float * g, float beta, float * attn_base, int n_tokens,
                  int head, sections * sec) {
    float delta[S_v];
    float d[S_v];
    for (int t = 0; t < n_tokens; ++t) {
        double t0 = now_ns();
        for (int i = 0; i < S_v; ++i) d[i] = expf(g[i]);
        const int vlmax = (int) __riscv_vsetvlmax_e32m8();
        for (int j = 0; j < S_v; ++j) {
            float * row = &s_out[j * S_v];
            for (int i = 0; i < S_v; i += vlmax) {
                const int vl = (int) __riscv_vsetvl_e32m8(S_v - i);
                vfloat32m8_t r = __riscv_vle32_v_f32m8(&row[i], vl);
                vfloat32m8_t e = __riscv_vle32_v_f32m8(&d[i], vl);
                __riscv_vse32_v_f32m8(&row[i], __riscv_vfmul_vv_f32m8(r, e, vl), vl);
            }
        }
        double t1 = now_ns(); sec->decay += t1 - t0;

        for (int j = 0; j < S_v; ++j) {
            const float sum = dot_ref(&s_out[j * S_v], k, S_v);
            delta[j] = (v[j] - sum) * beta;
        }
        double t2 = now_ns(); sec->dotk += t2 - t1;

        for (int j = 0; j < S_v; ++j) mad_ref(&s_out[j * S_v], k, delta[j], S_v);
        double t3 = now_ns(); sec->mad += t3 - t2;

        float * attn = attn_base + (size_t) t * S_v * H + (size_t) head * S_v;
        for (int j = 0; j < S_v; ++j) attn[j] = dot_ref(&s_out[j * S_v], q, S_v);
        double t4 = now_ns(); sec->dotq += t4 - t3;
    }
}

int main(int argc, char ** argv) {
    const int n_tokens = argc > 1 ? atoi(argv[1]) : 8511;
    const int heads_per_thread = argc > 2 ? atoi(argv[2]) : 4;
    const int n_threads = argc > 3 ? atoi(argv[3]) : 8;
    const int n_noise   = argc > 4 ? atoi(argv[4]) : 0;   // background streaming threads

    const size_t per_head = (size_t) S_v * S_v;
    std::vector<float> states((size_t) n_threads * heads_per_thread * per_head);
    std::vector<float> kv((size_t) n_threads * 4 * S_v);
    std::vector<float> attn((size_t) n_tokens * H * S_v);

    // The noise buffers: one per noise thread, sized like a slice of the expert stream.
    const size_t noise_bytes = 512u * 1024u * 1024u;
    std::vector<std::vector<uint8_t>> noise((size_t) std::max(n_noise, 1));
    if (n_noise > 0) {
        for (int i = 0; i < n_noise; ++i) noise[i].resize(noise_bytes, (uint8_t) i);
    }

    uint32_t seed = 13;
    auto next = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return ((float) ((seed >> 8) % (1u << 20)) / (float) (1u << 20) - 0.5f) * 0.5f;
    };
    for (auto & x : states) x = next();
    for (auto & x : kv) x = next();

    std::printf("%d threads x %d heads x %d tokens, %d noise thread(s)\n",
                n_threads, heads_per_thread, n_tokens, n_noise);

    std::atomic<bool> stop{false};
    std::vector<std::thread> noiseth;
    std::atomic<uint64_t> noise_bytes_read{0};
    for (int i = 0; i < n_noise; ++i) {
        noiseth.emplace_back([&, i]() {
            // Read the buffer repeatedly and fold it into a sum, so the compiler cannot drop
            // the loads. This is a bandwidth consumer, not a realistic loader.
            volatile uint64_t acc = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const uint64_t * p = reinterpret_cast<const uint64_t *>(noise[(size_t) i].data());
                const size_t n = noise_bytes / sizeof(uint64_t);
                uint64_t s = 0;
                for (size_t k = 0; k < n; k += 8) s += p[k];
                acc += s;
                noise_bytes_read.fetch_add(noise_bytes, std::memory_order_relaxed);
            }
            (void) acc;
        });
    }

    sections sec{};
    std::vector<std::thread> th;
    const double t0 = now_ns();
    for (int t = 0; t < n_threads; ++t) {
        th.emplace_back([&, t]() {
            sections local{};
            const float * p = &kv[(size_t) t * 4 * S_v];
            for (int h = 0; h < heads_per_thread; ++h) {
                const size_t idx = (size_t) (t * heads_per_thread + h);
                chunk(&states[idx * per_head], p, p + S_v, p + 2 * S_v, p + 3 * S_v,
                      0.5f, attn.data(), n_tokens, t, &local);
            }
            sec.decay += local.decay; sec.dotk += local.dotk;
            sec.mad += local.mad;     sec.dotq += local.dotq;
        });
    }
    for (auto & x : th) x.join();
    const double elapsed = (now_ns() - t0) / 1e9;
    stop.store(true);
    for (auto & x : noiseth) x.join();

    const double heads = (double) n_threads * heads_per_thread * n_tokens;
    std::printf("  wall %.1f ms -> %.2f us/token-head aggregate, %.2f us latency per thread\n",
                elapsed * 1e3, elapsed * 1e9 / heads, elapsed * 1e9 / heads * n_threads);
    // Sections are summed in ns across threads and divided by total token-heads, so the
    // quotient is the per-token-head latency contribution; /1e3 converts ns to us.
    const double per = 1.0 / 1e3;
    std::printf("  decay %.2f us  dot(k) %.2f us  mad %.2f us  dot(q) %.2f us  (per token-head, latency)\n",
                sec.decay / heads * per, sec.dotk / heads * per,
                sec.mad / heads * per, sec.dotq / heads * per);
    if (n_noise > 0) {
        std::printf("  noise streamed %.1f GB at %.1f GB/s\n",
                    noise_bytes_read.load() / 1e9,
                    noise_bytes_read.load() / 1e9 / elapsed);
    }
    return 0;
}
