// Is the ordered reduction, not the multiply-accumulate, what costs the time?
//
// ggml_vec_dot_f32 finishes with vfredusum, which is an *ordered* reduction: the
// lanes must collapse in a defined sequence to keep the result reproducible. If
// the implementation walks the lanes instead of folding them pairwise, that step
// can cost more than the four vfmacc that produced the values.
//
// Each case runs the same four m8 multiply-accumulates over d=256, and adds one
// reduction step. The difference between cases is the reduction cost alone.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <ctime>

#include <riscv_vector.h>

static double now_s() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

static float g_a[256] __attribute__((aligned(64)));
static float g_b[256] __attribute__((aligned(64)));
static float g_out[64] __attribute__((aligned(64)));

// four m8 fma over d=256, no reduction
static inline vfloat32m8_t macc4(const float * a, const float * b, int vl) {
    vfloat32m8_t s = __riscv_vfmv_v_f_f32m8_tu(s, 0.0f, vl);
    for (int i = 0; i < 256; i += vl) {
        const int v = __riscv_vsetvl_e32m8(256 - i);
        vfloat32m8_t va = __riscv_vle32_v_f32m8_tu(va, a + i, v);
        vfloat32m8_t vb = __riscv_vle32_v_f32m8_tu(vb, b + i, v);
        s = __riscv_vfmacc_vv_f32m8_tu(s, va, vb, v);
    }
    return s;
}

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 200000;
    const int vl = (int) __riscv_vsetvlmax_e32m8();
    for (int i = 0; i < 256; ++i) { g_a[i] = (float) (i % 17) * 0.01f; g_b[i] = (float) (i % 13) * 0.01f; }
    printf("vl(m8) = %d lanes\n", vl);

    // 1: fma only
    {
        const double t0 = now_s();
        vfloat32m8_t acc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        for (int it = 0; it < iters; ++it) {
            acc = __riscv_vfadd_vv_f32m8_tu(acc, macc4(g_a, g_b, vl), vl);
        }
        __riscv_vse32_v_f32m8(g_out, acc, vl);
        const double dt = now_s() - t0;
        printf("fma only        %7.1f cyc/iter @1.8GHz  (%7.1f MAC/cyc)\n",
               dt / iters * 1.8e9, 256.0 / (dt / iters * 1.8e9));
    }

    // 2: fma + ordered reduction, the shape vec_dot_f32 actually has
    {
        const double t0 = now_s();
        float sum = 0.0f;
        for (int it = 0; it < iters; ++it) {
            vfloat32m8_t acc = macc4(g_a, g_b, vl);
            vfloat32m1_t vs = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vs = __riscv_vfredusum_vs_f32m8_f32m1(acc, vs, vl);
            sum += __riscv_vfmv_f_s_f32m1_f32(vs);
        }
        const double dt = now_s() - t0;
        printf("fma + vfredusum %7.1f cyc/iter @1.8GHz  (%7.1f MAC/cyc)  sum=%g\n",
               dt / iters * 1.8e9, 256.0 / (dt / iters * 1.8e9), (double) sum);
    }

    // 3: fma + unordered reduction, for the size of the ordered penalty
    {
        const double t0 = now_s();
        float sum = 0.0f;
        for (int it = 0; it < iters; ++it) {
            vfloat32m8_t acc = macc4(g_a, g_b, vl);
            vfloat32m1_t vs = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vs = __riscv_vfredosum_vs_f32m8_f32m1(acc, vs, vl);
            sum += __riscv_vfmv_f_s_f32m1_f32(vs);
        }
        const double dt = now_s() - t0;
        printf("fma + vfredosum %7.1f cyc/iter @1.8GHz  (%7.1f MAC/cyc)  sum=%g\n",
               dt / iters * 1.8e9, 256.0 / (dt / iters * 1.8e9), (double) sum);
    }
    return 0;
}
