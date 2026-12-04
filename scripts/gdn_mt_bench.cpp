// Does 8-thread concurrency explain the gap between the bench dot (64 ns) and
// the same dot inside GATED_DELTA_NET (180 ns)?
//
// gdn_loop_bench.cpp and dot_real_bench.cpp both run single-threaded and both
// measure ~60 ns for the 128-element dot that the op pays 180 ns for; mad is
// 37 ns against 64 ns. The op runs 8 threads, each with its own 64 KB state,
// all hammering the same L1/L2/memory at once. This runs the full token-head
// walk (scale + 128 dot_k + 128 mad + 128 dot_q) with 1, 2, 4 and 8 threads on
// private states and reports thread-time per token-head, the same unit the
// in-op section counters use.
//
// Build: g++ -O3 -march=rv64gcv_zfh -ffp-contract=off -pthread gdn_mt_bench.cpp
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <thread>
#include <vector>

#include <riscv_vector.h>

static inline double now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e9 + (double) ts.tv_nsec;
}

static float dot128(const float * x, const float * y) {
    int vl = __riscv_vsetvlmax_e32m8();
    vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vl);
    for (int i = 0; i < 128; i += vl) {
        vl = __riscv_vsetvl_e32m8(128 - i);
        vfloat32m8_t ax = __riscv_vle32_v_f32m8(&x[i], vl);
        vfloat32m8_t ay = __riscv_vle32_v_f32m8(&y[i], vl);
        vsum = __riscv_vfmacc_vv_f32m8(vsum, ax, ay, vl);
    }
    vl = __riscv_vsetvlmax_e32m8();
    vfloat32m1_t vs = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vs = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vs, vl);
    return __riscv_vfmv_f_s_f32m1_f32(vs);
}

static void mad128(float * y, const float * x, float v) {
    for (int i = 0, avl; i < 128; i += avl) {
        avl = __riscv_vsetvl_e32m8(128 - i);
        vfloat32m8_t ax = __riscv_vle32_v_f32m8(&x[i], avl);
        vfloat32m8_t ay = __riscv_vle32_v_f32m8(&y[i], avl);
        __riscv_vse32_v_f32m8(&y[i], __riscv_vfmadd_vf_f32m8(ax, v, ay, avl), avl);
    }
}

static void scale128(float * y, const float * x) {
    int i = 0;
    while (i < 128) {
        const size_t vl = __riscv_vsetvl_e32m8((size_t) (128 - i));
        vfloat32m8_t a = __riscv_vle32_v_f32m8(y + i, vl);
        vfloat32m8_t b = __riscv_vle32_v_f32m8(x + i, vl);
        __riscv_vse32_v_f32m8(y + i, __riscv_vfmul_vv_f32m8(a, b, vl), vl);
        i += (int) vl;
    }
}

struct alignas(64) Worker {
    float state[128 * 128];
    float k[128], q[128], v[128], delta[128], out[128];
    double ns;
    long token_heads;
};

static void walk(Worker * w, int tokens) {
    double t0 = now_ns();
    long th = 0;
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < 128; ++j) scale128(&w->state[j * 128], w->delta);
        for (int j = 0; j < 128; ++j)
            w->out[j] = (w->v[j] - dot128(&w->state[j * 128], w->k)) * 0.7f;
        for (int j = 0; j < 128; ++j) mad128(&w->state[j * 128], w->k, w->out[j]);
        for (int j = 0; j < 128; ++j) w->out[j] = dot128(&w->state[j * 128], w->q) * 0.0625f;
        th += 1; // one walk = one token-head, the op's unit
    }
    w->ns = now_ns() - t0;
    w->token_heads = th;
}

static double run(int nthreads, int tokens) {
    std::vector<Worker> ws(nthreads);
    for (auto & w : ws) {
        for (int i = 0; i < 128 * 128; ++i) w.state[i] = 0.001f * (float) (i % 997);
        for (int i = 0; i < 128; ++i) {
            w.k[i] = 0.01f * (float) i;
            w.q[i] = 0.02f * (float) i;
            w.v[i] = 0.03f * (float) i;
            w.delta[i] = 0.9f + 0.0001f * (float) i;
        }
        w.ns = 0;
        w.token_heads = 0;
    }
    std::vector<std::thread> ts;
    std::atomic<int> ready{0}, go{0};
    for (int i = 0; i < nthreads; ++i) {
        ts.emplace_back([&, i] {
            ready.fetch_add(1);
            while (!go.load()) { /* spin */ }
            walk(&ws[i], tokens);
        });
    }
    while (ready.load() < nthreads) { /* wait */ }
    double tw0 = now_ns();
    go.store(1);
    for (auto & th : ts) th.join();
    double wall = now_ns() - tw0;

    double sum_ns = 0;
    long sum_th = 0;
    for (auto & w : ws) {
        sum_ns += w.ns;
        sum_th += w.token_heads;
    }
    // thread-ns per token-head: the unit the op profile uses
    printf("%d threads: wall %6.1f ms, thread-time %6.1f ms, %8.0f ns/tokhead-thread\n",
           nthreads, wall / 1e6, sum_ns / 1e6, sum_ns / sum_th);
    return sum_ns / sum_th;
}

int main() {
    const int tokens = 400;
    printf("target from op profile: 57000 ns/tokhead (thread-time)\n");
    for (int n : {1, 2, 4, 8}) run(n, tokens);
    return 0;
}
