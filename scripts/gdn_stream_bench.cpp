// Does the model-tensor stream explain why the op's dot costs 191 ns while the
// same dot on hot buffers costs 64 ns?
//
// Section counters (scripts/gdn_sections.py) put dot_k at 115 thread-seconds
// over ~4.7 M token-heads = 24.5 us per token-head for 128 dots = 191 ns each.
// Isolated measurements disagree: the real ggml_vec_dot_f32 symbol from
// libggml-cpu.so runs at 64 ns hot, 65 ns over a private 64 KB state, 64 ns
// while another process infers, and 8 threads on private states only add 7%.
//
// What none of those replicas do is touch the model tensors. In the op, every
// token reads k, q, v at an 8 KB stride (128 floats per head, 16 heads) and
// writes attn at the same stride, ~128 MB of streaming per call across a 64 KB
// state that has to stay resident for four passes. This replica adds exactly
// that stream around the same walk.
//
// Build: g++ -O3 -march=rv64gcv_zfh -ffp-contract=off -pthread gdn_stream_bench.cpp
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

// Per-thread slice of the model tensors, sized like one call of the op at
// 512 tokens: k/q/v are [128, 16, tokens] with an 8 KB token stride, attn is
// written the same way.
static const int MAXTOK = 4096;
static const size_t TSTRIDE = 16 * 128; // floats between tokens: 8 KB

struct alignas(64) Worker {
    float state[128 * 128];
    float kq[3 * MAXTOK * TSTRIDE]; // k, q, v back to back
    float attn[MAXTOK * TSTRIDE];
    float delta[128], out[128];
    double ns;
    long token_heads;
};

static void walk(Worker * w, int tokens, bool stream) {
    const size_t stride = TSTRIDE;
    const size_t qoff = (size_t) MAXTOK * TSTRIDE;
    double t0 = now_ns();
    long th = 0;
    for (int t = 0; t < tokens; ++t) {
        const float * k_row = stream ? &w->kq[t * stride] : w->kq;
        const float * q_row = stream ? &w->kq[qoff + t * stride] : w->kq;
        const float * v_row = stream ? &w->kq[2 * qoff + t * stride] : w->kq;
        float *       a_row = stream ? &w->attn[t * stride] : w->attn;

        for (int j = 0; j < 128; ++j) scale128(&w->state[j * 128], w->delta);
        for (int j = 0; j < 128; ++j)
            w->out[j] = (v_row[j] - dot128(&w->state[j * 128], k_row)) * 0.7f;
        for (int j = 0; j < 128; ++j) mad128(&w->state[j * 128], k_row, w->out[j]);
        for (int j = 0; j < 128; ++j) a_row[j] = dot128(&w->state[j * 128], q_row) * 0.0625f;
        th += 1;
    }
    w->ns = now_ns() - t0;
    w->token_heads = th;
}

static double run(int nthreads, int tokens, bool stream) {
    std::vector<Worker> ws(nthreads);
    for (auto & w : ws) {
        for (int i = 0; i < 128 * 128; ++i) w.state[i] = 0.001f * (float) (i % 997);
        for (size_t i = 0; i < sizeof(w.kq) / sizeof(float); ++i)
            w.kq[i] = 0.001f * (float) (i % 991);
        for (size_t i = 0; i < sizeof(w.attn) / sizeof(float); ++i) w.attn[i] = 0.0f;
        for (int i = 0; i < 128; ++i) w.delta[i] = 0.9f + 0.0001f * (float) i;
        w.ns = 0;
        w.token_heads = 0;
    }
    std::vector<std::thread> ts;
    std::atomic<int> ready{0}, go{0};
    for (int i = 0; i < nthreads; ++i) {
        ts.emplace_back([&, i] {
            ready.fetch_add(1);
            while (!go.load()) { /* spin */ }
            walk(&ws[i], tokens, stream);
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
    printf("%d threads stream=%d: wall %7.1f ms, %8.0f ns/tokhead-thread\n", nthreads, (int) stream,
           wall / 1e6, sum_ns / sum_th);
    return sum_ns / sum_th;
}

int main() {
    const int tokens = 512;
    printf("op section counters: 57000 ns/tokhead; no-stream replica: 26400\n");
    // The real process runs 8 compute threads plus LLAMA_MOE_IO_THREADS=6
    // MoE IO threads and a main thread on the same 8 cores. If those spin
    // while GATED_DELTA_NET runs, they steal cycles the replica never pays.
    const int spinners = 6;
    printf("adding %d spinner threads to mimic the MoE IO pool\n", spinners);
    std::vector<std::thread> ss;
    std::atomic<bool> stop{false};
    for (int i = 0; i < spinners; ++i) {
        ss.emplace_back([&] {
            while (!stop.load()) { /* busy */ }
        });
    }
    for (int n : {1, 8}) {
        run(n, tokens, false);
        run(n, tokens, true);
    }
    stop.store(true);
    for (auto & s : ss) s.join();
    return 0;
}
