// Does streaming k/q/v per token explain GDN's 1.9x gap?
//
// Section 85 closed GDN's accounting (8.17M token-heads at 47.4 us / 8 threads = 48.4 s
// against 50.5 s measured) but left one thing unexplained: the three row loops cost 43.3 us
// per token-head in the model against 22.5 us in the standalone bench at the same shape,
// after removing the kda/decay difference.
//
// Every standalone bench so far has a flaw that only shows up in this comparison: it passes
// the SAME 128 floats as k, q and v for all 8511 tokens. In the model those are per-token
// slices out of real tensors - `k` is [S_k=128, n_tokens=8511, H=32] at 139 MB, so token t
// of head h reads a 512 B line 4.4 MB away from token t of head h+1. That distinction affects
// exactly the row loops (dot(k), mad, dot(q)) and not the decay, which is the shape of the
// measured gap.
//
// The gap being explained is not small: 43.3 - 22.5 = 20.8 us per token-head over 8.17M
// token-heads is 21 s of a 287 s prefill. If it is cold operand loads, the fix is prefetch or
// a tile that reuses k/q across heads; if it is not, that 21 s stays unexplained.
//
// Build: g++ -O3 -march=rv64gcv_zfh -ffp-contract=off -pthread gdn_stream_kq.cpp -o gdn_sk
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cmath>
#include <algorithm>
#include <new>
#include <atomic>
#include <fcntl.h>
#include <unistd.h>
#include <sched.h>
#include <cerrno>
#include <cstring>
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

// kda off, which is what the model runs (section 85.2): one expf, one vec_scale over the
// state, then the three row loops. Sections are timed separately.
struct sec { double decay = 0, dotk = 0, mad = 0, dotq = 0, elapsed = 0; };

static void head_walk(float * st, const float * k_all, const float * q_all, const float * v_all,
                      const float * g_all, float beta, float * attn, int n_tokens, int head,
                      bool stream, sec * s) {
    float delta[S_v];
    const float * k_fix = k_all;                       // fixed: first token's slice, reused
    const float * q_fix = q_all;
    const float * v_fix = v_all;

    for (int t = 0; t < n_tokens; ++t) {
        // The only difference between the two arms: whether the operands move per token.
        const float * k_d = stream ? k_all + ((size_t) head * n_tokens + t) * S_v : k_fix;
        const float * q_d = stream ? q_all + ((size_t) head * n_tokens + t) * S_v : q_fix;
        const float * v_d = stream ? v_all + ((size_t) head * n_tokens + t) * S_v : v_fix;
        const float   g   = stream ? g_all[(size_t) head * n_tokens + t] : g_all[head];

        double t0 = now_ns();
        const float e = expf(g);
        {
            const int vlmax = (int) __riscv_vsetvlmax_e32m8();
            for (int i = 0; i < S_v * S_v; i += vlmax) {
                const int vl = (int) __riscv_vsetvl_e32m8(S_v * S_v - i);
                vfloat32m8_t r = __riscv_vle32_v_f32m8(&st[i], vl);
                __riscv_vse32_v_f32m8(&st[i], __riscv_vfmul_vf_f32m8(r, e, vl), vl);
            }
        }
        double t1 = now_ns(); s->decay += t1 - t0;

        for (int j = 0; j < S_v; ++j) {
            const float sum = dot_ref(&st[j * S_v], k_d, S_v);
            delta[j] = (v_d[j] - sum) * beta;
        }
        double t2 = now_ns(); s->dotk += t2 - t1;

        for (int j = 0; j < S_v; ++j) mad_ref(&st[j * S_v], k_d, delta[j], S_v);
        double t3 = now_ns(); s->mad += t3 - t2;

        float * a = attn + (size_t) t * S_v * H + (size_t) head * S_v;
        for (int j = 0; j < S_v; ++j) a[j] = dot_ref(&st[j * S_v], q_d, S_v);
        double t4 = now_ns(); s->dotq += t4 - t3;
    }
}

int main(int argc, char ** argv) {
    const int n_tokens    = argc > 1 ? atoi(argv[1]) : 8511;
    const int heads_th    = argc > 2 ? atoi(argv[2]) : 4;
    const int n_threads   = argc > 3 ? atoi(argv[3]) : 8;
    const int n_spin      = argc > 4 ? atoi(argv[4]) : 0;   // rival CPU-bound threads

    // Optional: move this thread onto the A100 cluster via the SpacemiT procfs hook, the same
    // mechanism the backend uses (ime.cpp bind_ai_thread). env GD_BIND_A100=1.
    if (const char * b = std::getenv("GD_BIND_A100"); b && *b && std::strcmp(b, "0") != 0) {
#ifdef __linux__
        const int fd = ::open("/proc/set_ai_thread", O_WRONLY);
        if (fd >= 0) {
            const char * z = "0";
            const ssize_t w = ::write(fd, z, 1);
            ::close(fd);
            std::printf("[bind] /proc/set_ai_thread write=%zd, running on cpu %d\n", w, sched_getcpu());
        } else {
            std::printf("[bind] /proc/set_ai_thread open failed: %s\n", std::strerror(errno));
        }
#endif
    }

    // Model tensors: k/q/v are [S_v, n_tokens, H] = 32*8511*128 floats = 139 MB each.
    const size_t tok_head = (size_t) H * n_tokens * S_v;
    float * k_all = new (std::nothrow) float[tok_head];
    float * q_all = new (std::nothrow) float[tok_head];
    float * v_all = new (std::nothrow) float[tok_head];
    float * g_all = new (std::nothrow) float[(size_t) H * n_tokens];
    float * attn  = new (std::nothrow) float[(size_t) n_tokens * H * S_v];
    std::vector<float> st((size_t) n_threads * heads_th * S_v * S_v);
    if (!k_all || !q_all || !v_all || !g_all || !attn) {
        std::printf("allocation failed\n");
        return 1;
    }

    uint32_t seed = 17;
    auto next = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return ((float) ((seed >> 8) % (1u << 20)) / (float) (1u << 20) - 0.5f) * 0.5f;
    };
    for (size_t i = 0; i < tok_head; ++i) { k_all[i] = next(); q_all[i] = next(); v_all[i] = next(); }
    for (size_t i = 0; i < (size_t) H * n_tokens; ++i) g_all[i] = -0.001f - fabsf(next()) * 0.004f;
    for (auto & x : st) x = next();

    std::printf("%d compute threads x %d heads x %d tokens, %d rival threads; k/q/v %.0f MB each\n",
                n_threads, heads_th, n_tokens, n_spin, (double) tok_head * 4 / 1e6);

    std::atomic<bool> stop{false};
    std::vector<std::thread> spinners;
    for (int i = 0; i < n_spin; ++i) {
        spinners.emplace_back([&stop]() {
            volatile double x = 1.0;
            while (!stop.load(std::memory_order_relaxed)) {
                for (int k = 0; k < 200000; ++k) x = x * 1.0000001 + 1e-9;
            }
            (void) x;
        });
    }

    auto run = [&](bool stream) {
        sec total{};
        std::vector<std::thread> th;
        const double t0 = now_ns();
        for (int t = 0; t < n_threads; ++t) {
            th.emplace_back([&, t]() {
                sec local{};
                for (int h = 0; h < heads_th; ++h) {
                    const size_t idx = (size_t) (t * heads_th + h);
                    const int head = (t * heads_th + h) % H;
                    head_walk(&st[idx * S_v * S_v], k_all, q_all, v_all, g_all, 0.5f,
                              attn, n_tokens, head, stream, &local);
                }
                total.decay += local.decay; total.dotk += local.dotk;
                total.mad += local.mad;     total.dotq += local.dotq;
            });
        }
        for (auto & x : th) x.join();
        const double elapsed = (now_ns() - t0) / 1e9;
        total.elapsed = elapsed;
        return total;
    };

    struct res { double elapsed, decay, dotk, mad, dotq; };
    auto to_res = [](const sec & s) {
        return res{ s.elapsed, s.decay, s.dotk, s.mad, s.dotq };
    };

    run(false); run(true);   // warm

    res fixed = to_res(run(false));
    res strm  = to_res(run(true));

    // Per token-head LATENCY: each thread's serial work divided by that thread's tokens.
    const double th_tokens = (double) heads_th * n_tokens;
    // Sections are summed across threads, so normalise by every token-head in the run.
    const double us = 1.0 / (th_tokens * n_threads) / 1e3;   // ns -> us per token-head
    auto line = [&](const char * name, const res & r) {
        std::printf("%-8s wall %8.1f ms | decay %6.2f dotk %6.2f mad %6.2f dotq %6.2f "
                    "| loops %6.2f us/token-head\n",
                    name, r.elapsed * 1e3, r.decay * us, r.dotk * us, r.mad * us, r.dotq * us,
                    (r.dotk + r.mad + r.dotq) * us);
    };
    line("fixed", fixed);
    line("stream", strm);
    stop.store(true);
    for (auto & sp : spinners) sp.join();
    std::printf("\nloops: stream/fixed = %.2fx   (model vs fixed bench was 43.3/22.5 = 1.92x)\n",
                (strm.dotk + strm.mad + strm.dotq) / (fixed.dotk + fixed.mad + fixed.dotq));
    return 0;
}
