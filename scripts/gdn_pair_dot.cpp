// Can two rows share one y-load and overlap two reductions?
//
// GDN spends 62.5 s of the 300 s prefill, on 0.24 TMAC - 3% of the arithmetic for 21% of
// the time. A standalone decomposition (scripts/gdn_loop_bench.cpp) puts one hot 128-element
// dot at 104 cycles and a whole token-head at 29.6 us, while the model's own profile implies
// 101.8 us: a 3.4x gap between the same code alone and the same code under load.
//
// The reason a dot costs 104 cycles instead of ~45 is register pressure. ggml_vec_dot_f32
// uses LMUL=8, and an m8 value occupies 8 of the 32 vector registers, so only four m8 values
// fit in the whole file. With a sum, an x and a y there is no room for a second independent
// accumulator, and every row's reduction has to wait out its full latency.
//
// This measures the obvious fix: two rows at a time, one shared y load, two accumulators.
// That is exactly four m8 values, so it fits.
//
// The reduction must stay identical for the result to be admissible. Each row still
// accumulates into its own m8 register over vl=max chunks in ascending i, and is reduced
// with a single vfredusum over the same lane count, so row r of the pair bit-matches the
// shipped function called on row r alone. The self-check asserts that rather than trusting it.
//
// Build: g++ -O3 -march=rv64gcv_zfh -ffp-contract=off gdn_pair_dot.cpp -o gdn_pair
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <vector>
#include <riscv_vector.h>

static double now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e9 + (double) ts.tv_nsec;
}

// The shipped reduction, reproduced so the comparison is against the real thing:
// accumulate into one m8 over vl=max chunks, then one vfredusum.
static float dot_ref(const float * x, const float * y, int n) {
    const int vlmax = (int) __riscv_vsetvlmax_e32m8();
    vfloat32m1_t vs   = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);
    for (int i = 0; i < n; i += vlmax) {
        const int    vl = (int) __riscv_vsetvl_e32m8(n - i);
        const vfloat32m8_t ax = __riscv_vle32_v_f32m8(&x[i], vl);
        const vfloat32m8_t ay = __riscv_vle32_v_f32m8(&y[i], vl);
        vsum = __riscv_vfmacc_vv_f32m8(vsum, ax, ay, vl);
    }
    vs = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vs, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vs);
}

// Two rows, one y load, two independent accumulators. Fits in four m8 registers.
static void dot_pair(const float * x0, const float * x1, const float * y, int n, float * out) {
    const int vlmax = (int) __riscv_vsetvlmax_e32m8();
    vfloat32m1_t s0 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t s1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m8_t a0 = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);
    vfloat32m8_t a1 = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);
    for (int i = 0; i < n; i += vlmax) {
        const int vl = (int) __riscv_vsetvl_e32m8(n - i);
        const vfloat32m8_t yv = __riscv_vle32_v_f32m8(&y[i], vl);
        const vfloat32m8_t xa = __riscv_vle32_v_f32m8(&x0[i], vl);
        const vfloat32m8_t xb = __riscv_vle32_v_f32m8(&x1[i], vl);
        a0 = __riscv_vfmacc_vv_f32m8(a0, xa, yv, vl);
        a1 = __riscv_vfmacc_vv_f32m8(a1, xb, yv, vl);
    }
    s0 = __riscv_vfredusum_vs_f32m8_f32m1(a0, s0, vlmax);
    s1 = __riscv_vfredusum_vs_f32m8_f32m1(a1, s1, vlmax);
    out[0] = __riscv_vfmv_f_s_f32m1_f32(s0);
    out[1] = __riscv_vfmv_f_s_f32m1_f32(s1);
}

// Same shape for the outer-product update: two rows, one shared k load.
static void mad_pair(float * d0, float * d1, const float * k, float s0, float s1, int n) {
    const int vlmax = (int) __riscv_vsetvlmax_e32m8();
    for (int i = 0; i < n; i += vlmax) {
        const int vl = (int) __riscv_vsetvl_e32m8(n - i);
        const vfloat32m8_t kv = __riscv_vle32_v_f32m8(&k[i], vl);
        vfloat32m8_t r0 = __riscv_vle32_v_f32m8(&d0[i], vl);
        vfloat32m8_t r1 = __riscv_vle32_v_f32m8(&d1[i], vl);
        r0 = __riscv_vfmacc_vf_f32m8(r0, s0, kv, vl);
        r1 = __riscv_vfmacc_vf_f32m8(r1, s1, kv, vl);
        __riscv_vse32_v_f32m8(&d0[i], r0, vl);
        __riscv_vse32_v_f32m8(&d1[i], r1, vl);
    }
}

static void mad_ref(float * d, const float * k, float s, int n) {
    const int vlmax = (int) __riscv_vsetvlmax_e32m8();
    for (int i = 0; i < n; i += vlmax) {
        const int vl = (int) __riscv_vsetvl_e32m8(n - i);
        const vfloat32m8_t kv = __riscv_vle32_v_f32m8(&k[i], vl);
        vfloat32m8_t r = __riscv_vle32_v_f32m8(&d[i], vl);
        r = __riscv_vfmacc_vf_f32m8(r, s, kv, vl);
        __riscv_vse32_v_f32m8(&d[i], r, vl);
    }
}

static constexpr int S_v = 128;

int main() {

    std::vector<float> state((size_t) S_v * S_v), k(S_v), q(S_v), v(S_v), g(S_v);
    uint32_t seed = 5;
    auto next = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return ((float) ((seed >> 8) % (1u << 20)) / (float) (1u << 20) - 0.5f) * 0.5f;
    };
    for (auto & x : state) x = next();
    for (auto & x : k) x = next();
    for (auto & x : q) x = next();
    for (auto & x : v) x = next();
    for (auto & x : g) x = (float) ((seed = seed * 1664525u + 1013904223u) % 1000) / 2000.0f - 0.25f;

    std::printf("S_v=%d, vlmax=%d\n\n", S_v, (int) __riscv_vsetvlmax_e32m8());

    // ---- bit-exactness of the pair form against two reference calls ----
    float r_ref[S_v], r_pair[S_v];
    for (int j = 0; j < S_v; ++j) r_ref[j] = dot_ref(&state[j * S_v], k.data(), S_v);
    for (int j = 0; j + 1 < S_v; j += 2) dot_pair(&state[j * S_v], &state[(j + 1) * S_v], k.data(), S_v, &r_pair[j]);
    const int dots_exact = std::memcmp(r_ref, r_pair, sizeof(r_ref)) == 0;

    std::vector<float> m0 = state, m1 = state;
    float mr[S_v];
    for (int j = 0; j < S_v; ++j) mad_ref(&m0[j * S_v], k.data(), 0.01f, S_v);
    for (int j = 0; j + 1 < S_v; j += 2) mad_pair(&m1[j * S_v], &m1[(j + 1) * S_v], k.data(), 0.01f, 0.01f, S_v);
    const bool mads_exact = std::memcmp(m0.data(), m1.data(), m0.size() * sizeof(float)) == 0;
    (void) mr;

    std::printf("bit-exact vs shipped reduction: dots %s, mads %s\n\n",
                dots_exact ? "YES" : "NO", mads_exact ? "YES" : "NO");

    // ---- timing on the real per-token-head shape ----
    const int rep = 200;
    double best_ref = 1e30, best_pair = 1e30;

    for (int r = 0; r < 40; ++r) {
        const double t0 = now_ns();
        for (int rep_i = 0; rep_i < rep; ++rep_i) {
            for (int j = 0; j < S_v; ++j) r_ref[j] = dot_ref(&state[j * S_v], k.data(), S_v);
        }
        best_ref = std::min(best_ref, (now_ns() - t0) / 1e9);
    }
    for (int r = 0; r < 40; ++r) {
        const double t0 = now_ns();
        for (int rep_i = 0; rep_i < rep; ++rep_i) {
            for (int j = 0; j + 1 < S_v; j += 2) dot_pair(&state[j * S_v], &state[(j + 1) * S_v], k.data(), S_v, &r_pair[j]);
        }
        best_pair = std::min(best_pair, (now_ns() - t0) / 1e9);
    }
    const double per_dot_ref  = best_ref  / rep / S_v * 1e9;
    const double per_dot_pair = best_pair / rep / S_v * 1e9;
    std::printf("dot loop, 128 rows:  separate %8.1f ns/row   paired %8.1f ns/row   %5.2fx\n",
                per_dot_ref, per_dot_pair, per_dot_ref / per_dot_pair);

    double best_mref = 1e30, best_mpair = 1e30;
    for (int r = 0; r < 40; ++r) {
        const double t0 = now_ns();
        for (int rep_i = 0; rep_i < rep; ++rep_i)
            for (int j = 0; j < S_v; ++j) mad_ref(&m0[j * S_v], k.data(), 0.01f, S_v);
        best_mref = std::min(best_mref, (now_ns() - t0) / 1e9);
    }
    for (int r = 0; r < 40; ++r) {
        const double t0 = now_ns();
        for (int rep_i = 0; rep_i < rep; ++rep_i)
            for (int j = 0; j + 1 < S_v; j += 2)
                mad_pair(&m1[j * S_v], &m1[(j + 1) * S_v], k.data(), 0.01f, 0.01f, S_v);
        best_mpair = std::min(best_mpair, (now_ns() - t0) / 1e9);
    }
    const double per_mad_ref  = best_mref  / rep / S_v * 1e9;
    const double per_mad_pair = best_mpair / rep / S_v * 1e9;
    std::printf("mad loop, 128 rows:  separate %8.1f ns/row   paired %8.1f ns/row   %5.2fx\n",
                per_mad_ref, per_mad_pair, per_mad_ref / per_mad_pair);

    // What the whole token-head would cost with the paired row ops.
    const double head_ref  = 128 * per_dot_ref  * 2 + 128 * per_mad_ref;
    const double head_pair = 128 * per_dot_pair * 2 + 128 * per_mad_pair;
    std::printf("\ntoken-head row-op total: %.1f us -> %.1f us  (%.2fx)\n",
                head_ref / 1e3, head_pair / 1e3, head_ref / head_pair);
    return 0;
}
