// Where does the gated delta net's inner loop time actually go?
//
// The in-op section counters (scripts/gdn_sections.py) put dot_k + dot_q at
// 79.5% of GATED_DELTA_NET and report ~396 cycles for one 128-element
// ggml_vec_dot_f32, against ~40-60 if the m8 vector path were running at L1
// speed. Three suspects, separated here:
//
//   1. call overhead + the vfredusum reduction (serial on many cores): the
//      same dot in a tight loop over two hot 512-byte buffers.
//   2. L1 capacity: the state is exactly 64 KB, the size of L1 D, so streaming
//      its rows may evict the 512-byte k/q operands (4-way, 256 sets).
//   3. the whole row walk as GDN runs it: scale + 128 dot_k + 128 mad +
//      128 dot_q over the 64 KB state.
//
// The dot and mad bodies are copied from vec.cpp / vec.h exactly as compiled
// (m8, vfredusum reduction), so numbers are comparable with the in-op sections.
//
// Build: g++ -O3 -march=rv64gcv_zfh -ffp-contract=off gdn_loop_bench.cpp
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>

#include <riscv_vector.h>

static inline double now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e9 + (double) ts.tv_nsec;
}

// ggml_vec_dot_f32, riscv branch of vec.cpp, verbatim in structure.
static float dot128(const float * x, const float * y) {
    float sumf = 0.0f;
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
    sumf += __riscv_vfmv_f_s_f32m1_f32(vs);
    return sumf;
}

// ggml_vec_mad_f32, riscv branch of vec.h, verbatim in structure.
static void mad128(float * y, const float * x, float v) {
    for (int i = 0, avl; i < 128; i += avl) {
        avl = __riscv_vsetvl_e32m8(128 - i);
        vfloat32m8_t ax = __riscv_vle32_v_f32m8(&x[i], avl);
        vfloat32m8_t ay = __riscv_vle32_v_f32m8(&y[i], avl);
        vfloat32m8_t ny = __riscv_vfmadd_vf_f32m8(ax, v, ay, avl);
        __riscv_vse32_v_f32m8(&y[i], ny, avl);
    }
}

int main() {
    const int S = 128;
    const int REPS = 200000;

    static float state[S * S];   // 64 KB, exactly one L1
    static float k[S], q[S], v[S], delta[S];
    static float out[S];

    for (int i = 0; i < S * S; ++i) state[i] = 0.001f * (float) (i % 997);
    for (int i = 0; i < S; ++i) {
        k[i] = 0.01f * (float) i;
        q[i] = 0.02f * (float) i;
        v[i] = 0.03f * (float) i;
        delta[i] = 0.5f;
    }

    // 1. tight dot over two hot buffers: call + reduction + nothing else.
    double t0 = now_ns();
    float acc = 0.0f;
    for (int r = 0; r < REPS; ++r) acc += dot128(k, q);
    double t1 = now_ns();
    printf("dot128 hot       %7.1f ns/call   (acc %g)\n", (t1 - t0) / REPS, acc);

    // 2. dot over every row of the 64 KB state against hot k: L1 capacity.
    const int ROWS = 4000;
    t0 = now_ns();
    acc = 0.0f;
    for (int r = 0; r < ROWS; ++r) {
        for (int j = 0; j < S; ++j) {
            acc += dot128(&state[j * S], k);
        }
    }
    t1 = now_ns();
    printf("dot128 rows      %7.1f ns/call   (64 KB state, hot k; acc %g)\n",
           (t1 - t0) / (ROWS * S), acc);

    // 3. mad over every row: writes the whole state, reads hot k.
    t0 = now_ns();
    for (int r = 0; r < ROWS; ++r) {
        for (int j = 0; j < S; ++j) {
            mad128(&state[j * S], k, delta[j]);
        }
    }
    t1 = now_ns();
    printf("mad128 rows      %7.1f ns/call\n", (t1 - t0) / (ROWS * S));

    // 4. the full GDN row walk as one_chunk runs it, one token-head.
    t0 = now_ns();
    const int TOKENS = 4000;
    for (int t = 0; t < TOKENS; ++t) {
        // scale pass (kda form): row *= delta
        for (int j = 0; j < S; ++j) {
            for (int i = 0; i < S; ++i) state[j * S + i] *= delta[i];
        }
        // dot_k
        for (int j = 0; j < S; ++j) out[j] = (v[j] - dot128(&state[j * S], k)) * 0.7f;
        // mad
        for (int j = 0; j < S; ++j) mad128(&state[j * S], k, out[j]);
        // dot_q
        for (int j = 0; j < S; ++j) out[j] = dot128(&state[j * S], q) * 0.0625f;
    }
    t1 = now_ns();
    printf("full token-head  %7.1f us   (target from op profile: 57 us)\n",
           (t1 - t0) / TOKENS / 1000.0);

    return 0;
}
