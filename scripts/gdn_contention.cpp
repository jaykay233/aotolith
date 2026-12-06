// Is GDN 3.4x slower in the model because of shared-memory contention?
//
// A standalone decomposition (gdn_loop_bench.cpp) costs 29.6 us for one token-head. The
// model's own profile works out to 101.8 us for the same work: 62.5 s over
// 10240 tokens x 30 layers x 16 heads, divided across 8 threads with two heads each.
//
// If the gap is contention for L2 or DRAM, then running 8 threads over distinct state
// buffers should reproduce it, and the lever is reducing the bytes each token touches.
// If 8 threads still run at ~29.6 us each, then the model's cost is somewhere else -
// scheduling, the surrounding op, or the per-token q/k/v/g/beta loads - and traffic
// reduction would be wasted work. FINDINGS 38 already found that fusing the four passes to
// cut traffic by 3x made it 8% slower, which argues against the contention story, but that
// was one configuration and this separates the variable directly.
//
// Each thread owns `heads_per_thread` heads of state (64 KB each), so thread count and
// working set are controlled independently of everything else in the model.
//
// Build: g++ -O3 -march=rv64gcv_zfh -ffp-contract=off -pthread gdn_contention.cpp -o gdn_cont
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <thread>
#include <vector>
#include <cmath>
#include <riscv_vector.h>

static double now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e9 + (double) ts.tv_nsec;
}

static constexpr int S_v = 128;

// The shipped reduction shape: one m8 accumulator, vl=max chunks, one vfredusum.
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

// One token-head exactly as ggml_compute_forward_gated_delta_net_one_chunk runs it.
// kda=false: one expf per token, then one vec_scale over the whole state.
// kda=true : the model's actual path when g->ne[0] == S_v - 128 expf per token, then a
//            per-row vec_mul against the decay vector. Same arithmetic count, very
//            different transcendental count, so this separates the two.
static void token_head(float * s_out, const float * k, const float * q, const float * v,
                       const float * g, float beta, float * attn, float * delta, int n_tokens,
                       bool kda) {
    for (int t = 0; t < n_tokens; ++t) {
        if (kda) {
            for (int i = 0; i < S_v; ++i) delta[i] = expf(g[i]);
            const int vlmax = (int) __riscv_vsetvlmax_e32m8();
            for (int j = 0; j < S_v; ++j) {
                float * row = &s_out[j * S_v];
                for (int i = 0; i < S_v; i += vlmax) {
                    const int vl = (int) __riscv_vsetvl_e32m8(S_v - i);
                    vfloat32m8_t r = __riscv_vle32_v_f32m8(&row[i], vl);
                    vfloat32m8_t d = __riscv_vle32_v_f32m8(&delta[i], vl);
                    __riscv_vse32_v_f32m8(&row[i], __riscv_vfmul_vv_f32m8(r, d, vl), vl);
                }
            }
        } else {
            const float decay = expf(g[0]);
            const int vlmax = (int) __riscv_vsetvlmax_e32m8();
            for (int i = 0; i < S_v * S_v; i += vlmax) {
                const int vl = (int) __riscv_vsetvl_e32m8(S_v * S_v - i);
                vfloat32m8_t r = __riscv_vle32_v_f32m8(&s_out[i], vl);
                __riscv_vse32_v_f32m8(&s_out[i], __riscv_vfmul_vf_f32m8(r, decay, vl), vl);
            }
        }
        for (int j = 0; j < S_v; ++j) {
            const float sum = dot_ref(&s_out[j * S_v], k, S_v);
            delta[j] = (v[j] - sum) * beta;
        }
        for (int j = 0; j < S_v; ++j) mad_ref(&s_out[j * S_v], k, delta[j], S_v);
        for (int j = 0; j < S_v; ++j) attn[j] = dot_ref(&s_out[j * S_v], q, S_v);
        s_out[0] += 1e-7f;
    }
}

int main(int argc, char ** argv) {
    const int n_threads      = argc > 1 ? atoi(argv[1]) : 1;
    const int heads_per_th   = argc > 2 ? atoi(argv[2]) : 1;
    const int n_tokens       = argc > 3 ? atoi(argv[3]) : 512;
    const bool kda           = argc > 4 ? (atoi(argv[4]) != 0) : false;

    // Per thread: heads_per_th heads of 64 KB state, plus the small per-token operands.
    const size_t state_bytes = (size_t) heads_per_th * S_v * S_v;
    std::vector<std::vector<float>> states((size_t) n_threads, std::vector<float>(state_bytes));
    std::vector<std::vector<float>> kv((size_t) n_threads, std::vector<float>(5 * S_v));
    std::vector<std::vector<float>> aux((size_t) n_threads, std::vector<float>(2 * S_v));

    uint32_t seed = 3;
    auto next = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return ((float) ((seed >> 8) % (1u << 20)) / (float) (1u << 20) - 0.5f) * 0.5f;
    };
    for (auto & s : states) for (auto & x : s) x = next();
    for (auto & s : kv) for (auto & x : s) x = next();

    std::printf("%d threads x %d head(s), %d tokens, kda=%d (working set %.2f MB)\n",
                n_threads, heads_per_th, n_tokens, (int) kda,
                (double) n_threads * heads_per_th * 64.0 / 1024.0);

    std::vector<std::thread> threads;
    const double t0 = now_ns();
    for (int th = 0; th < n_threads; ++th) {
        threads.emplace_back([&, th]() {
            float * st = states[(size_t) th].data();
            const float * k = kv[(size_t) th].data();
            const float * q = k + S_v;
            const float * v = q + S_v;
            const float * g = v + S_v;
            float * attn  = aux[(size_t) th].data();
            float * delta = attn + S_v;
            for (int h = 0; h < heads_per_th; ++h) {
                token_head(st + (size_t) h * S_v * S_v, k, q, v, g, 0.5f, attn, delta, n_tokens, kda);
            }
        });
    }
    for (auto & t : threads) t.join();
    const double elapsed = (now_ns() - t0) / 1e9;

    // Per token-head: total heads processed / total time, then invert.
    const double heads = (double) n_threads * heads_per_th * n_tokens;
    const double ns_per_head = elapsed * 1e9 / heads;
    std::printf("  %.2f ms  -> %8.1f ns per token-head  %.2f GMAC/s aggregate\n",
                elapsed * 1e3, ns_per_head, heads * 3.0 * S_v * S_v / elapsed / 1e9);
    return 0;
}
