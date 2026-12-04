// Is the op's 2.2x gap over the replica a misalignment penalty?
//
// The instrumented GATED_DELTA_NET (scripts/gdn_sections.py) spends 24.4 us per
// token-iteration in dot_k for 128 dots = 190 ns per 128-element dot, and 8.6 us
// in mad = 67 ns per call. The replica in gdn_loop_bench.cpp measures 59 ns and
// 37 ns for the same two shapes over the same 64 KB state. The op walks
// contiguous rows of S_v = 128 floats, exactly as the replica does, and
// everything else that differed has been ruled out (function body, core type,
// inlining, L1 capacity, 8-thread contention, tensor streaming, IO threads).
//
// What the replica never varied is where the state lives. The op's s_out points
// into a wdata arena chunk, so its alignment is whatever the allocator handed
// out. This sweeps the state's start offset in floats and reports the dot and
// mad cost, so a misalignment cliff shows up directly.
//
// Build: g++ -O3 -march=rv64gcv_zfh -ffp-contract=off gdn_align_bench.cpp
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <initializer_list>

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

// 16 KB of slack so any offset is in bounds, plus a full state.
static float arena[128 * 128 + 4096];
static float k[128], delta[128], out[128];

int main() {
    for (int i = 0; i < 128 * 128 + 4096; ++i) arena[i] = 0.001f * (float) (i % 997);
    for (int i = 0; i < 128; ++i) {
        k[i] = 0.01f * (float) i;
        delta[i] = 0.5f;
    }

    const int ROUNDS = 3000;
    printf("%-10s %-8s %10s %10s\n", "offset", "byte", "dot ns", "mad ns");
    for (int off : {0, 1, 2, 4, 8, 16, 32, 63, 64}) {
        float * s = arena + off;
        // dot over all 128 rows
        double t0 = now_ns();
        float acc = 0.0f;
        for (int r = 0; r < ROUNDS; ++r) {
            for (int j = 0; j < 128; ++j) acc += dot128(&s[j * 128], k);
        }
        double t1 = now_ns();
        const double dot = (t1 - t0) / (ROUNDS * 128);
        // mad over all 128 rows
        for (int r = 0; r < ROUNDS; ++r) {
            for (int j = 0; j < 128; ++j) mad128(&s[j * 128], k, delta[j]);
        }
        double t2 = now_ns();
        const double mad = (t2 - t1) / (ROUNDS * 128);
        printf("%-10d %-8d %10.1f %10.1f\n", off, off * 4, dot, mad);
        (void) acc;
    }
    return 0;
}
