// Gated-delta-net inner loop: is the per-row reduction the cost, and can it be
// hidden without changing a single bit?
//
// ggml_compute_forward_gated_delta_net_one_chunk, per token per head (S_v = 128,
// H = 32, 30 such layers in this model, from the shape probe):
//
//   s_out *= exp(g[0])                      one full pass, ggml_vec_scale_f32
//   delta[j] = dot(row j of S, k)           128 calls to ggml_vec_dot_f32
//   row j of S += delta[j] * k              128 calls to ggml_vec_mad_f32
//   attn[j]  = dot(row j of S, q)           128 calls to ggml_vec_dot_f32
//
// On this board vlenb = 32, so e32m8 has 64 lanes. Each dot is 128 elements: two
// vfmacc into an m8 accumulator, then vfredusum over 64 lanes, then vfmv_f_s to a
// scalar. The reduction is a serial tree and the scalar move drains the vector
// unit, so there are 256 of them per token-head, each on a critical path.
//
// Variants:
//   A  what the op does: one dot at a time, one reduction at a time, and the
//      update and the attention dot as separate passes over each row.
//   B  the same arithmetic with eight rows in flight. Each row keeps its own m8
//      accumulator and its own 64-lane vfredusum, so each row's summation order is
//      untouched and the result must be bit-identical to A. The only changes are
//      that eight reductions are issued back to back instead of one at a time, and
//      that the row update and the attention dot share one read of the row.
//
// Build (on the board):
//   gcc -O3 -march=rv64gcv_zfh_zvfh_zicbop_zihintpause_zba_xsmtvdotii gdn_rows.c -o gdn_rows -lm
//
// Usage: ./gdn_rows [iters]
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <riscv_vector.h>

#define SV 128
#define RB 8

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

// One dot exactly as ggml_vec_dot_f32's RVV branch does it.
static inline float gdn_dot_rvv(const float * x, const float * y) {
    size_t vl = __riscv_vsetvlmax_e32m8();
    vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vl);
    for (int i = 0; i < SV; i += (int) vl) {
        vl = __riscv_vsetvl_e32m8(SV - i);
        vsum = __riscv_vfmacc_vv_f32m8_tu(vsum,
                                          __riscv_vle32_v_f32m8(x + i, vl),
                                          __riscv_vle32_v_f32m8(y + i, vl), vl);
    }
    vl = __riscv_vsetvlmax_e32m8();
    vfloat32m1_t vs = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vs = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vs, vl);
    return __riscv_vfmv_f_s_f32m1_f32(vs);
}

static inline void scale_pass(float * S, float decay) {
    for (int i = 0; i < SV * SV; ) {
        const size_t vl = __riscv_vsetvl_e32m8(SV * SV - i);
        __riscv_vse32_v_f32m8(S + i, __riscv_vfmul_vf_f32m8(__riscv_vle32_v_f32m8(S + i, vl), decay, vl), vl);
        i += (int) vl;
    }
}

// A: the op's shape, written out so both variants run the same outer code.
static void variant_a(float * S, const float * k, const float * q, const float * v,
                      float g, float beta, float * delta, float * attn) {
    scale_pass(S, expf(g));
    for (int j = 0; j < SV; ++j) {
        delta[j] = (v[j] - gdn_dot_rvv(&S[j * SV], k)) * beta;
    }
    for (int j = 0; j < SV; ++j) {
        float * row = &S[j * SV];
        for (int i = 0; i < SV; ) {
            const size_t vl = __riscv_vsetvl_e32m8(SV - i);
            __riscv_vse32_v_f32m8(row + i,
                                  __riscv_vfmadd_vf_f32m8(__riscv_vle32_v_f32m8(k + i, vl), delta[j],
                                                          __riscv_vle32_v_f32m8(row + i, vl), vl), vl);
            i += (int) vl;
        }
    }
    for (int j = 0; j < SV; ++j) {
        attn[j] = gdn_dot_rvv(&S[j * SV], q);
    }
}

static inline void red8(float * out,
                        vfloat32m8_t a0, vfloat32m8_t a1, vfloat32m8_t a2, vfloat32m8_t a3,
                        vfloat32m8_t a4, vfloat32m8_t a5, vfloat32m8_t a6, vfloat32m8_t a7, size_t vl) {
    const vfloat32m1_t z = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t r0 = __riscv_vfredusum_vs_f32m8_f32m1(a0, z, vl);
    vfloat32m1_t r1 = __riscv_vfredusum_vs_f32m8_f32m1(a1, z, vl);
    vfloat32m1_t r2 = __riscv_vfredusum_vs_f32m8_f32m1(a2, z, vl);
    vfloat32m1_t r3 = __riscv_vfredusum_vs_f32m8_f32m1(a3, z, vl);
    vfloat32m1_t r4 = __riscv_vfredusum_vs_f32m8_f32m1(a4, z, vl);
    vfloat32m1_t r5 = __riscv_vfredusum_vs_f32m8_f32m1(a5, z, vl);
    vfloat32m1_t r6 = __riscv_vfredusum_vs_f32m8_f32m1(a6, z, vl);
    vfloat32m1_t r7 = __riscv_vfredusum_vs_f32m8_f32m1(a7, z, vl);
    out[0] = __riscv_vfmv_f_s_f32m1_f32(r0);
    out[1] = __riscv_vfmv_f_s_f32m1_f32(r1);
    out[2] = __riscv_vfmv_f_s_f32m1_f32(r2);
    out[3] = __riscv_vfmv_f_s_f32m1_f32(r3);
    out[4] = __riscv_vfmv_f_s_f32m1_f32(r4);
    out[5] = __riscv_vfmv_f_s_f32m1_f32(r5);
    out[6] = __riscv_vfmv_f_s_f32m1_f32(r6);
    out[7] = __riscv_vfmv_f_s_f32m1_f32(r7);
}

// B: eight rows in flight, each row's own accumulator and own reduction.
static void variant_b(float * S, const float * k, const float * q, const float * v,
                      float g, float beta, float * delta, float * attn) {
    scale_pass(S, expf(g));

    const size_t vlm = __riscv_vsetvlmax_e32m8();

    for (int j = 0; j < SV; j += RB) {
        vfloat32m8_t a0 = __riscv_vfmv_v_f_f32m8(0.0f, vlm), a1 = a0, a2 = a0, a3 = a0;
        vfloat32m8_t a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int i = 0; i < SV; ) {
            const size_t vl = __riscv_vsetvl_e32m8(SV - i);
            const vfloat32m8_t vk = __riscv_vle32_v_f32m8(k + i, vl);
            a0 = __riscv_vfmacc_vv_f32m8_tu(a0, __riscv_vle32_v_f32m8(&S[(j + 0) * SV + i], vl), vk, vl);
            a1 = __riscv_vfmacc_vv_f32m8_tu(a1, __riscv_vle32_v_f32m8(&S[(j + 1) * SV + i], vl), vk, vl);
            a2 = __riscv_vfmacc_vv_f32m8_tu(a2, __riscv_vle32_v_f32m8(&S[(j + 2) * SV + i], vl), vk, vl);
            a3 = __riscv_vfmacc_vv_f32m8_tu(a3, __riscv_vle32_v_f32m8(&S[(j + 3) * SV + i], vl), vk, vl);
            a4 = __riscv_vfmacc_vv_f32m8_tu(a4, __riscv_vle32_v_f32m8(&S[(j + 4) * SV + i], vl), vk, vl);
            a5 = __riscv_vfmacc_vv_f32m8_tu(a5, __riscv_vle32_v_f32m8(&S[(j + 5) * SV + i], vl), vk, vl);
            a6 = __riscv_vfmacc_vv_f32m8_tu(a6, __riscv_vle32_v_f32m8(&S[(j + 6) * SV + i], vl), vk, vl);
            a7 = __riscv_vfmacc_vv_f32m8_tu(a7, __riscv_vle32_v_f32m8(&S[(j + 7) * SV + i], vl), vk, vl);
            i += (int) vl;
        }
        float s[RB];
        red8(s, a0, a1, a2, a3, a4, a5, a6, a7, vlm);
        for (int r = 0; r < RB; ++r) {
            delta[j + r] = (v[j + r] - s[r]) * beta;
        }
    }

    for (int j = 0; j < SV; j += RB) {
        vfloat32m8_t a0 = __riscv_vfmv_v_f_f32m8(0.0f, vlm), a1 = a0, a2 = a0, a3 = a0;
        vfloat32m8_t a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (int i = 0; i < SV; ) {
            const size_t vl = __riscv_vsetvl_e32m8(SV - i);
            const vfloat32m8_t vk = __riscv_vle32_v_f32m8(k + i, vl);
            const vfloat32m8_t vq = __riscv_vle32_v_f32m8(q + i, vl);
            vfloat32m8_t u;
            u = __riscv_vfmadd_vf_f32m8(vk, delta[j + 0], __riscv_vle32_v_f32m8(&S[(j + 0) * SV + i], vl), vl);
            __riscv_vse32_v_f32m8(&S[(j + 0) * SV + i], u, vl);
            a0 = __riscv_vfmacc_vv_f32m8_tu(a0, u, vq, vl);
            u = __riscv_vfmadd_vf_f32m8(vk, delta[j + 1], __riscv_vle32_v_f32m8(&S[(j + 1) * SV + i], vl), vl);
            __riscv_vse32_v_f32m8(&S[(j + 1) * SV + i], u, vl);
            a1 = __riscv_vfmacc_vv_f32m8_tu(a1, u, vq, vl);
            u = __riscv_vfmadd_vf_f32m8(vk, delta[j + 2], __riscv_vle32_v_f32m8(&S[(j + 2) * SV + i], vl), vl);
            __riscv_vse32_v_f32m8(&S[(j + 2) * SV + i], u, vl);
            a2 = __riscv_vfmacc_vv_f32m8_tu(a2, u, vq, vl);
            u = __riscv_vfmadd_vf_f32m8(vk, delta[j + 3], __riscv_vle32_v_f32m8(&S[(j + 3) * SV + i], vl), vl);
            __riscv_vse32_v_f32m8(&S[(j + 3) * SV + i], u, vl);
            a3 = __riscv_vfmacc_vv_f32m8_tu(a3, u, vq, vl);
            u = __riscv_vfmadd_vf_f32m8(vk, delta[j + 4], __riscv_vle32_v_f32m8(&S[(j + 4) * SV + i], vl), vl);
            __riscv_vse32_v_f32m8(&S[(j + 4) * SV + i], u, vl);
            a4 = __riscv_vfmacc_vv_f32m8_tu(a4, u, vq, vl);
            u = __riscv_vfmadd_vf_f32m8(vk, delta[j + 5], __riscv_vle32_v_f32m8(&S[(j + 5) * SV + i], vl), vl);
            __riscv_vse32_v_f32m8(&S[(j + 5) * SV + i], u, vl);
            a5 = __riscv_vfmacc_vv_f32m8_tu(a5, u, vq, vl);
            u = __riscv_vfmadd_vf_f32m8(vk, delta[j + 6], __riscv_vle32_v_f32m8(&S[(j + 6) * SV + i], vl), vl);
            __riscv_vse32_v_f32m8(&S[(j + 6) * SV + i], u, vl);
            a6 = __riscv_vfmacc_vv_f32m8_tu(a6, u, vq, vl);
            u = __riscv_vfmadd_vf_f32m8(vk, delta[j + 7], __riscv_vle32_v_f32m8(&S[(j + 7) * SV + i], vl), vl);
            __riscv_vse32_v_f32m8(&S[(j + 7) * SV + i], u, vl);
            a7 = __riscv_vfmacc_vv_f32m8_tu(a7, u, vq, vl);
            i += (int) vl;
        }
        float s[RB];
        red8(s, a0, a1, a2, a3, a4, a5, a6, a7, vlm);
        for (int r = 0; r < RB; ++r) {
            attn[j + r] = s[r];
        }
    }
}

typedef void (*variant_fn)(float *, const float *, const float *, const float *, float, float, float *, float *);

static void fill(float * S, float * k, float * q, float * v, unsigned seed) {
    unsigned s = seed;
    for (int i = 0; i < SV * SV; ++i) {
        s = s * 1664525u + 1013904223u;
        S[i] = (float) ((int) ((s >> 8) % 2001) - 1000) * 1e-4f;
    }
    for (int i = 0; i < SV; ++i) {
        s = s * 1664525u + 1013904223u; k[i] = (float) ((int) ((s >> 8) % 2001) - 1000) * 1e-4f;
        s = s * 1664525u + 1013904223u; q[i] = (float) ((int) ((s >> 8) % 2001) - 1000) * 1e-4f;
        s = s * 1664525u + 1013904223u; v[i] = (float) ((int) ((s >> 8) % 2001) - 1000) * 1e-4f;
    }
}

static double bench(variant_fn fn, int iters) {
    float * S = aligned_alloc(64, (size_t) SV * SV * sizeof(float));
    float k[SV], q[SV], v[SV], delta[SV], attn[SV];
    fill(S, k, q, v, 12345u);
    fn(S, k, q, v, -0.01f, 0.5f, delta, attn);
    const double t0 = now_s();
    for (int it = 0; it < iters; ++it) {
        fn(S, k, q, v, -0.01f, 0.5f, delta, attn);
    }
    const double dt = now_s() - t0;
    free(S);
    return dt / iters * 1e6;
}

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 3000;
    const double macs = (double) SV * SV * 4;

    {
        float * Sa = aligned_alloc(64, (size_t) SV * SV * sizeof(float));
        float * Sb = aligned_alloc(64, (size_t) SV * SV * sizeof(float));
        float k[SV], q[SV], v[SV], da[SV], db[SV], aa[SV], ab[SV];
        fill(Sa, k, q, v, 999u);
        memcpy(Sb, Sa, (size_t) SV * SV * sizeof(float));
        variant_a(Sa, k, q, v, -0.01f, 0.5f, da, aa);
        variant_b(Sb, k, q, v, -0.01f, 0.5f, db, ab);
        printf("bits: state=%s delta=%s attn=%s\n",
               memcmp(Sa, Sb, (size_t) SV * SV * sizeof(float)) == 0 ? "identical" : "DIFFER",
               memcmp(da, db, sizeof(da)) == 0 ? "identical" : "DIFFER",
               memcmp(aa, ab, sizeof(aa)) == 0 ? "identical" : "DIFFER");
        free(Sa);
        free(Sb);
    }

    const double ta = bench(variant_a, iters);
    const double tb = bench(variant_b, iters);

    printf("vlenb=%zu e32m8_vlmax=%zu  macs/token-head=%.0f\n",
           __riscv_vlenb(), __riscv_vsetvlmax_e32m8(), macs);
    printf("  A one row at a time    %8.2f us  %6.2f GMAC/s\n", ta, macs / ta * 1e-3);
    printf("  B eight rows in flight %8.2f us  %6.2f GMAC/s\n", tb, macs / tb * 1e-3);
    printf("  speedup %.2fx\n", ta / tb);
    return 0;
}
