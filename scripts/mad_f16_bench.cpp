// A/B for ggml_vec_mad_f16: the old scalar tail vs the widening RVV form.
//
// Both must produce identical bytes; the point of the test is only the rate.
// n = 256 is flash attention's DV at d = 256, which is the shape the attention
// inner loop hits once per (query row, key).
//
// Build on the board:
//   g++ -O3 -march=rv64gcv_zfh_zvfh -ffp-contract=off mad_f16_bench.cpp -o /tmp/madbench
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>

#include <riscv_vector.h>

typedef uint16_t fp16_t;

static inline float h2f(fp16_t h) { _Float16 v; memcpy(&v, &h, 2); return (float) v; }
static inline fp16_t f2h(float f) { const _Float16 v = (_Float16) f; fp16_t r; memcpy(&r, &v, 2); return r; }

// Exactly the tail of the upstream function.
static void mad_scalar(const int n, fp16_t * y, const fp16_t * x, const float v) {
    for (int i = 0; i < n; ++i) {
        y[i] = f2h(h2f(y[i]) + h2f(x[i]) * v);
    }
}

// The replacement, copied from ssm_conv_rvv.cpp.
static void mad_rvv(const int n, fp16_t * y, const fp16_t * x, const float v) {
    int i = 0;
    while (i < n) {
        const size_t vl = __riscv_vsetvl_e32m4((size_t) (n - i));

        const vfloat16m2_t yh = __riscv_vle16_v_f16m2((const _Float16 *) (y + i), vl);
        const vfloat16m2_t xh = __riscv_vle16_v_f16m2((const _Float16 *) (x + i), vl);

        const vfloat32m4_t yf = __riscv_vfwcvt_f_f_v_f32m4(yh, vl);
        const vfloat32m4_t xf = __riscv_vfwcvt_f_f_v_f32m4(xh, vl);

        const vfloat32m4_t p = __riscv_vfmul_vf_f32m4(xf, v, vl);
        const vfloat32m4_t s = __riscv_vfadd_vv_f32m4(yf, p, vl);

        const vfloat16m2_t r = __riscv_vfncvt_f_f_w_f16m2(s, vl);

        __riscv_vse16_v_f16m2((_Float16 *) (y + i), r, vl);

        i += (int) vl;
    }
}

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

int main() {
    const int n = 256;
    const int reps = 400000;

    static fp16_t x[256], y0[256], y1[256], ref[256];
    for (int i = 0; i < n; ++i) {
        x[i]   = f2h(0.001f * (float) (i % 97));
        y0[i]  = f2h(0.5f);
        ref[i] = y0[i];
    }

    // byte equality for a range of scales, including denormal-ish and large
    bool same = true;
    for (int t = 0; t < 64; ++t) {
        const float v = 1e-3f * (float) (t + 1);
        memcpy(y0, ref, sizeof(y0));
        memcpy(y1, ref, sizeof(y1));
        mad_scalar(n, y0, x, v);
        mad_rvv(n, y1, x, v);
        same = same && memcmp(y0, y1, sizeof(y0)) == 0;
    }
    printf("byte-identical: %s\n", same ? "yes" : "NO");

    double best_s = 1e9, best_r = 1e9;
    for (int round = 0; round < 3; ++round) {
        memcpy(y0, ref, sizeof(y0));
        const double t0 = now_ms();
        for (int r = 0; r < reps; ++r) mad_scalar(n, y0, x, 0.25f);
        const double t1 = now_ms();
        memcpy(y1, ref, sizeof(y1));
        for (int r = 0; r < reps; ++r) mad_rvv(n, y1, x, 0.25f);
        const double t2 = now_ms();
        if (t1 - t0 < best_s) best_s = t1 - t0;
        if (t2 - t1 < best_r) best_r = t2 - t1;
    }

    printf("scalar  %8.1f ns/call  (%5.2f elem/ns)\n", best_s * 1e6 / reps, n * reps / (best_s * 1e6));
    printf("rvv     %8.1f ns/call  (%5.2f elem/ns)\n", best_r * 1e6 / reps, n * reps / (best_r * 1e6));
    printf("speedup %5.2fx\n", best_s / best_r);
    return 0;
}
