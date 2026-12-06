// Does the attn output's 16 KB stride explain the GDN gap?
//
// The model's GATED_DELTA_NET runs at about 12 us per token-head. The same row walk, same
// shape (one head per chunk, 128-wide state, kda decay on), runs at 4.6 us standalone in
// scripts/gdn_contention.cpp. Sections 84.4 and 84.5 could not attribute the difference.
//
// One structural difference was never tested: the attn output is not contiguous. one_chunk
// writes attn_data[j] for j < 128 and then does
//
//     attn_data += S_v * H;          // 128 * 32 floats = 16 KB
//
// so no single head's attn rows are adjacent. Every token writes 512 B in a new 16 KB
// region: 8511 tokens span 136 MB while touching 4.4 MB. In the standalone bench attn was
// written contiguously, which is the one place the two differ in memory behaviour.
//
// Two things could follow from that stride, and they are separable: TLB/page pressure from
// touching 8511 distinct 4 KB pages, and L2 eviction of the 64 KB state by the write stream.
// This measures the stride directly against a contiguous attn, at the model's exact shape.
//
// Build: g++ -O3 -march=rv64gcv_zfh -ffp-contract=off -pthread gdn_attn_stride.cpp -o gdn_as
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cmath>
#include <algorithm>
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

// One chunk exactly as the model runs it when K==1: a single head walked over n_tokens,
// with the attn rows either contiguous or at the model's S_v*H stride.
static void chunk(float * s_out, const float * k, const float * q, const float * v,
                  const float * g, float beta, float * attn_base, int n_tokens,
                  bool strided_attn, int head) {
    float delta[S_v];
    float d[S_v];
    for (int t = 0; t < n_tokens; ++t) {
        for (int i = 0; i < S_v; ++i) d[i] = expf(g[i]);
        for (int j = 0; j < S_v; ++j) {
            float * row = &s_out[j * S_v];
            const int vlmax = (int) __riscv_vsetvlmax_e32m8();
            for (int i = 0; i < S_v; i += vlmax) {
                const int vl = (int) __riscv_vsetvl_e32m8(S_v - i);
                vfloat32m8_t r = __riscv_vle32_v_f32m8(&row[i], vl);
                vfloat32m8_t e = __riscv_vle32_v_f32m8(&d[i], vl);
                __riscv_vse32_v_f32m8(&row[i], __riscv_vfmul_vv_f32m8(r, e, vl), vl);
            }
        }
        for (int j = 0; j < S_v; ++j) {
            const float sum = dot_ref(&s_out[j * S_v], k, S_v);
            delta[j] = (v[j] - sum) * beta;
        }
        for (int j = 0; j < S_v; ++j) mad_ref(&s_out[j * S_v], k, delta[j], S_v);
        // The only line that differs between the two arms.
        float * attn = strided_attn
            ? attn_base + (size_t) t * S_v * H + (size_t) head * S_v   // model layout
            : attn_base + (size_t) t * S_v;                            // contiguous
        for (int j = 0; j < S_v; ++j) attn[j] = dot_ref(&s_out[j * S_v], q, S_v);
    }
}

int main(int argc, char ** argv) {
    const int n_threads = argc > 1 ? atoi(argv[1]) : 8;
    const int n_tokens  = argc > 2 ? atoi(argv[2]) : 8511;

    const size_t per_head = (size_t) S_v * S_v;
    std::vector<float> states((size_t) n_threads * per_head);
    std::vector<float> kv((size_t) n_threads * 4 * S_v);
    // attn output sized for the model layout: n_tokens x H x S_v
    std::vector<float> attn((size_t) n_tokens * H * S_v);

    uint32_t seed = 11;
    auto next = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return ((float) ((seed >> 8) % (1u << 20)) / (float) (1u << 20) - 0.5f) * 0.5f;
    };
    for (auto & x : states) x = next();
    for (auto & x : kv) x = next();

    std::printf("%d threads, %d tokens per chunk, attn span %.0f MB\n",
                n_threads, n_tokens, (double) attn.size() * 4.0 / 1e6);

    auto run = [&](bool strided) {
        std::vector<std::thread> th;
        const double t0 = now_ns();
        for (int t = 0; t < n_threads; ++t) {
            th.emplace_back([&, t]() {
                const float * p = &kv[(size_t) t * 4 * S_v];
                chunk(&states[(size_t) t * per_head], p, p + S_v, p + 2 * S_v, p + 3 * S_v,
                      0.5f, attn.data(), n_tokens, strided, t);
            });
        }
        for (auto & x : th) x.join();
        return (now_ns() - t0) / 1e9;
    };

    // warm up, then take the best of three
    double best_contig = 1e30, best_strided = 1e30;
    run(false); run(true);
    for (int r = 0; r < 3; ++r) best_contig = std::min(best_contig, run(false));
    for (int r = 0; r < 3; ++r) best_strided = std::min(best_strided, run(true));

    const double tok_heads = (double) n_threads * n_tokens;
    std::printf("  contiguous attn: %7.2f ms/thread  -> %6.3f us per token-head\n",
                best_contig * 1e3, best_contig * 1e9 / tok_heads);
    std::printf("  model 16 KB stride: %7.2f ms/thread  -> %6.3f us per token-head  %.2fx\n",
                best_strided * 1e3, best_strided * 1e9 / tok_heads, best_strided / best_contig);
    return 0;
}
