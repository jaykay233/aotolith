// Can the state copy and the decay be fused?
//
// The model's GATED_DELTA_NET section profile puts the per-head 64 KB state copy at 27% and
// the decay at 24% of the time attributable to the row walk: 11.6 ms of 22.9 ms. Both are
// numerically trivial - a memcpy and a multiply - so 64 KB should not cost that.
//
// The two passes exist separately because the code copies the input state into the output
// slot and then decays the output slot in place. That is read 64 KB + write 64 KB, then
// read 64 KB + write 64 KB: 256 KB of traffic for a transform that needs 128 KB.
//
// Section 38 already falsified fusing ALL four passes, because that serialises
// dot(row,k) -> mad(row) -> dot(row,q) on a single row and stalls the pipeline on a
// dependency the split passes had hidden. This is a narrower question: copy and decay have
// no such dependency. Row j's decayed value depends only on row j's input, and all 128 rows
// remain independent, so the instruction-level parallelism section 38 relied on is intact.
//
// The fused form is also exactly equivalent, not merely close: it computes
// s_out[j][i] = s_in[j][i] * exp(g[i]), which is what memcpy-then-multiply computes. The
// self-check below asserts byte equality rather than trusting that.
//
// Build: g++ -O3 -march=rv64gcv_zfh -ffp-contract=off -pthread gdn_copy_decay.cpp -o gdn_cd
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

// What the model does today: memcpy the input state out, then decay the copy in place.
static void copy_then_decay(float * dst, const float * src, const float * g, bool kda) {
    std::memcpy(dst, src, (size_t) S_v * S_v * sizeof(float));
    if (kda) {
        std::vector<float> d(S_v);
        for (int i = 0; i < S_v; ++i) d[i] = expf(g[i]);
        for (int j = 0; j < S_v; ++j) {
            float * row = &dst[j * S_v];
            const int vlmax = (int) __riscv_vsetvlmax_e32m8();
            for (int i = 0; i < S_v; i += vlmax) {
                const int vl = (int) __riscv_vsetvl_e32m8(S_v - i);
                vfloat32m8_t r = __riscv_vle32_v_f32m8(&row[i], vl);
                vfloat32m8_t e = __riscv_vle32_v_f32m8(&d[i], vl);
                __riscv_vse32_v_f32m8(&row[i], __riscv_vfmul_vv_f32m8(r, e, vl), vl);
            }
        }
    } else {
        const float e = expf(g[0]);
        const int vlmax = (int) __riscv_vsetvlmax_e32m8();
        for (int i = 0; i < S_v * S_v; i += vlmax) {
            const int vl = (int) __riscv_vsetvl_e32m8(S_v * S_v - i);
            vfloat32m8_t r = __riscv_vle32_v_f32m8(&dst[i], vl);
            __riscv_vse32_v_f32m8(&dst[i], __riscv_vfmul_vf_f32m8(r, e, vl), vl);
        }
    }
}

// One pass: read the input, scale, write the output.
static void fused_copy_decay(float * dst, const float * src, const float * g, bool kda) {
    const int vlmax = (int) __riscv_vsetvlmax_e32m8();
    if (kda) {
        float d[S_v];
        for (int i = 0; i < S_v; ++i) d[i] = expf(g[i]);
        for (int j = 0; j < S_v; ++j) {
            const float * in = &src[j * S_v];
            float *       out = &dst[j * S_v];
            for (int i = 0; i < S_v; i += vlmax) {
                const int vl = (int) __riscv_vsetvl_e32m8(S_v - i);
                const vfloat32m8_t r = __riscv_vle32_v_f32m8(&in[i], vl);
                const vfloat32m8_t e = __riscv_vle32_v_f32m8(&d[i], vl);
                __riscv_vse32_v_f32m8(&out[i], __riscv_vfmul_vv_f32m8(r, e, vl), vl);
            }
        }
    } else {
        const float e = expf(g[0]);
        for (int i = 0; i < S_v * S_v; i += vlmax) {
            const int vl = (int) __riscv_vsetvl_e32m8(S_v * S_v - i);
            const vfloat32m8_t r = __riscv_vle32_v_f32m8(&src[i], vl);
            __riscv_vse32_v_f32m8(&dst[i], __riscv_vfmul_vf_f32m8(r, e, vl), vl);
        }
    }
}

int main(int argc, char ** argv) {
    const int n_threads    = argc > 1 ? atoi(argv[1]) : 8;
    const int heads_per_th = argc > 2 ? atoi(argv[2]) : 2;
    const int n_calls      = argc > 3 ? atoi(argv[3]) : 60;

    const size_t per_head = (size_t) S_v * S_v;
    const size_t n_head   = (size_t) n_threads * heads_per_th;
    std::vector<float> src(n_head * per_head), dst(n_head * per_head), g(n_head * S_v);

    uint32_t seed = 7;
    auto next = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return ((float) ((seed >> 8) % (1u << 20)) / (float) (1u << 20) - 0.5f) * 0.5f;
    };
    for (auto & x : src) x = next();
    for (auto & x : g) x = -0.001f - fabsf(next()) * 0.004f;

    std::printf("S_v=%d  %d threads x %d heads  %d calls  (%.1f MB/pass)\n\n",
                S_v, n_threads, heads_per_th, n_calls,
                (double) n_head * per_head * 4.0 / 1024.0 / 1024.0);

    // ---- byte equality of the fused form ----
    std::vector<float> a(n_head * per_head, 0.0f), b(n_head * per_head, 0.0f);
    for (size_t h = 0; h < n_head; ++h) {
        copy_then_decay(&a[h * per_head], &src[h * per_head], &g[h * S_v], true);
        fused_copy_decay(&b[h * per_head], &src[h * per_head], &g[h * S_v], true);
    }
    const bool exact = std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    std::printf("fused == memcpy-then-decay, byte for byte: %s\n\n", exact ? "YES" : "NO");

    auto run = [&](bool fused, bool kda) {
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            const double t0 = now_ns();
            std::vector<std::thread> th;
            for (int t = 0; t < n_threads; ++t) {
                th.emplace_back([&, t]() {
                    for (int c = 0; c < n_calls; ++c) {
                        for (int h = 0; h < heads_per_th; ++h) {
                            const size_t idx = (size_t) (t * heads_per_th + h);
                            if (fused) {
                                fused_copy_decay(&dst[idx * per_head], &src[idx * per_head],
                                                 &g[idx * S_v], kda);
                            } else {
                                copy_then_decay(&dst[idx * per_head], &src[idx * per_head],
                                                &g[idx * S_v], kda);
                            }
                        }
                    }
                });
            }
            for (auto & x : th) x.join();
            best = std::min(best, (now_ns() - t0) / 1e9);
        }
        return best / n_calls / (double) n_head * 1e3;  // ms per head
    };

    for (bool kda : {false, true}) {
        const double sep = run(false, kda);
        const double fus = run(true, kda);
        std::printf("kda=%-5s  memcpy+decay %7.4f ms/head   fused %7.4f ms/head   %5.2fx  (saves %.4f)\n",
                    kda ? "on" : "off", sep, fus, sep / fus, sep - fus);
    }
    return 0;
}
