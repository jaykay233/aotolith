// What does d=256 f32 attention cost per key, and does sharing the K/V load
// across two query rows keep it bit-identical?
//
// V47 spends 125.9 s of its 420.5 s 10k prefill in FLASH_ATTN_EXT (30.0%),
// which is 24 GMAC/s against an f32 vector peak of ~256 GMAC/s. The generic
// path calls ggml_vec_dot_f32 once per (query row, key) pair, so every pair
// re-streams 1 KB of K and 1 KB of V.
//
// The dot product's numerics are fixed by the board's VLEN: vec_dot_f32 packs
// into f32m8 (64 lanes), accumulates with vfmacc (one rounding), and closes
// with a single ordered vfredusum. Lane l therefore owns k = l, l+64, l+128,
// l+192. Any row batching has to keep that per-row pattern untouched, which is
// why this probe checks bit equality rather than an error bound.
//
//   m1      one row per key pass, the generic path's structure
//   m2      two rows per key pass: K and V loaded once, two accumulators
//   dot     the dot product alone, no softmax and no PV, to separate the
//           load-limited part from the rest
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <ctime>

#include <riscv_vector.h>

static double now_s() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

// Byte-for-byte the RISC-V branch of ggml_vec_dot_f32, so that equality against
// this function is equality against the generic attention path.
static inline float dot_m8(int n, const float * x, const float * y) {
    int vl = __riscv_vsetvlmax_e32m8();
    vfloat32m1_t vs = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m8_t vsum;
    vsum = __riscv_vfmv_v_f_f32m8_tu(vsum, 0.0f, vl);
    for (int i = 0; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m8(n - i);
        vfloat32m8_t ax = __riscv_vle32_v_f32m8_tu(vsum, &x[i], vl);
        vfloat32m8_t ay = __riscv_vle32_v_f32m8_tu(vsum, &y[i], vl);
        vsum = __riscv_vfmacc_vv_f32m8_tu(vsum, ax, ay, vl);
    }
    vl = __riscv_vsetvlmax_e32m8();
    vs = __riscv_vfredusum_vs_f32m8_f32m1(vsum, vs, vl);
    float sumf = 0.0f;
    sumf += __riscv_vfmv_f_s_f32m1_f32(vs);
    return sumf;
}

// y[i] += s * x[i], fused, which is what ggml_vec_mad_f32 lowers to.
static inline void mad_m8(int n, float * y, const float * x, float s) {
    int vl;
    for (int i = 0; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m8(n - i);
        vfloat32m8_t vy = __riscv_vle32_v_f32m8_tu(vy, &y[i], vl);
        vfloat32m8_t vx = __riscv_vle32_v_f32m8_tu(vx, &x[i], vl);
        vy = __riscv_vfmacc_vf_f32m8_tu(vy, s, vx, vl);
        __riscv_vse32_v_f32m8(&y[i], vy, vl);
    }
}

// One query row against all keys, structured exactly like the generic path:
// online softmax with the same rescale sequence, libm expf, f32 PV.
static void row_m1(const float * q, const float * k, const float * v, float * out,
                   int nk, int d, float scale) {
    float M = -INFINITY, S = 0.0f;
    memset(out, 0, (size_t) d * sizeof(float));
    for (int ic = 0; ic < nk; ++ic) {
        float s = dot_m8(d, k + (size_t) ic * d, q) * scale;
        float Mold = M, ms = 1.0f, vs = 1.0f;
        if (s > M) {
            M  = s;
            ms = expf(Mold - M);
            for (int i = 0; i < d; ++i) out[i] *= ms;
        } else {
            vs = expf(s - M);
        }
        mad_m8(d, out, v + (size_t) ic * d, vs);
        S = S * ms + vs;
    }
    const float inv = 1.0f / S;
    for (int i = 0; i < d; ++i) out[i] *= inv;
}

// Two rows, one K/V pass. Each row keeps its own f32m8 accumulator and its own
// max/sum, so the per-row arithmetic is the same as row_m1; only the loads are
// shared.
static void row_m2(const float * q0, const float * q1,
                   const float * k, const float * v, float * o0, float * o1,
                   int nk, int d, float scale) {
    float M0 = -INFINITY, S0 = 0.0f;
    float M1 = -INFINITY, S1 = 0.0f;
    memset(o0, 0, (size_t) d * sizeof(float));
    memset(o1, 0, (size_t) d * sizeof(float));
    for (int ic = 0; ic < nk; ++ic) {
        const float * kp = k + (size_t) ic * d;
        float s0 = dot_m8(d, kp, q0) * scale;
        float s1 = dot_m8(d, kp, q1) * scale;

        float m0 = 1.0f, v0 = 1.0f;
        if (s0 > M0) { float o = M0; M0 = s0; m0 = expf(o - M0); }
        else         { v0 = expf(s0 - M0); }
        float m1 = 1.0f, v1 = 1.0f;
        if (s1 > M1) { float o = M1; M1 = s1; m1 = expf(o - M1); }
        else         { v1 = expf(s1 - M1); }

        const float * vp = v + (size_t) ic * d;
        if (m0 != 1.0f) for (int i = 0; i < d; ++i) o0[i] *= m0;
        if (m1 != 1.0f) for (int i = 0; i < d; ++i) o1[i] *= m1;
        mad_m8(d, o0, vp, v0);
        mad_m8(d, o1, vp, v1);

        S0 = S0 * m0 + v0;
        S1 = S1 * m1 + v1;
    }
    const float i0 = 1.0f / S0, i1 = 1.0f / S1;
    for (int i = 0; i < d; ++i) { o0[i] *= i0; o1[i] *= i1; }
}

int main(int argc, char ** argv) {
    const int d  = argc > 1 ? atoi(argv[1]) : 256;
    const int nk = argc > 2 ? atoi(argv[2]) : 8637;
    const int nq = argc > 3 ? atoi(argv[3]) : 16;
    const float scale = 1.0f / sqrtf((float) d);

    float * k = (float *) aligned_alloc(64, (size_t) nk * d * sizeof(float));
    float * v = (float *) aligned_alloc(64, (size_t) nk * d * sizeof(float));
    float * q = (float *) aligned_alloc(64, (size_t) nq * d * sizeof(float));
    float * r0 = (float *) aligned_alloc(64, (size_t) d * sizeof(float));
    float * r1 = (float *) aligned_alloc(64, (size_t) d * sizeof(float));
    float * s1 = (float *) aligned_alloc(64, (size_t) d * sizeof(float));
    if (!k || !v || !q || !r0 || !r1 || !s1) { printf("oom\n"); return 1; }

    srand(7);
    for (size_t i = 0; i < (size_t) nk * d; ++i) {
        k[i] = (float) ((rand() % 2000) - 1000) * 0.001f;
        v[i] = (float) ((rand() % 2000) - 1000) * 0.001f;
    }
    for (int i = 0; i < nq * d; ++i) q[i] = (float) ((rand() % 2000) - 1000) * 0.001f;

    // bit-exactness of the two-row pass against the one-row pass
    row_m1(q, k, v, r0, nk, d, scale);
    row_m1(q + d, k, v, r1, nk, d, scale);
    row_m2(q, q + d, k, v, r0, r1, nk, d, scale);
    {
        row_m1(q, k, v, s1, nk, d, scale);
        const int bad0 = memcmp(r0, s1, (size_t) d * sizeof(float)) != 0;
        row_m1(q + d, k, v, s1, nk, d, scale);
        const int bad1 = memcmp(r1, s1, (size_t) d * sizeof(float)) != 0;
        printf("m2 bit-exact vs m1: row0 %s, row1 %s\n",
               bad0 ? "NO" : "yes", bad1 ? "NO" : "yes");
    }

    // dot product alone: the load-limited floor for this geometry
    {
        double best = 1e9;
        for (int rep = 0; rep < 3; ++rep) {
            const double t0 = now_s();
            float acc = 0.0f;
            for (int r = 0; r < nq; ++r) {
                for (int ic = 0; ic < nk; ++ic) acc += dot_m8(d, k + (size_t) ic * d, q + r * d);
            }
            const double dt = now_s() - t0;
            if (dt < best) best = dt;
            if (acc == 12345.0f) printf(" ");
        }
        const double mac = (double) nq * nk * d;
        printf("dot only      %8.3f s  %7.1f GMAC/s  %6.1f B/cyc @1.8GHz\n",
               best, mac / best / 1e9,
               (double) nq * nk * d * 8 / (best * 1.8e9));
    }

    // full attention, m1 and m2, over the same work
    {
        double best = 1e9;
        for (int rep = 0; rep < 3; ++rep) {
            const double t0 = now_s();
            for (int r = 0; r < nq; ++r) row_m1(q + (size_t) r * d, k, v, s1, nk, d, scale);
            const double dt = now_s() - t0;
            if (dt < best) best = dt;
        }
        const double mac = (double) nq * nk * d * 2;
        printf("attention m1  %8.3f s  %7.1f GMAC/s  %7.1f ns/key/row\n",
               best, mac / best / 1e9, best / ((double) nq * nk) * 1e9);
    }
    {
        double best = 1e9;
        for (int rep = 0; rep < 3; ++rep) {
            const double t0 = now_s();
            for (int r = 0; r + 1 < nq; r += 2)
                row_m2(q + (size_t) r * d, q + (size_t) (r + 1) * d, k, v, s1, r0, nk, d, scale);
            const double dt = now_s() - t0;
            if (dt < best) best = dt;
        }
        const double mac = (double) nq * nk * d * 2;
        printf("attention m2  %8.3f s  %7.1f GMAC/s  %7.1f ns/key/row\n",
               best, mac / best / 1e9, best / ((double) nq * nk) * 1e9);
    }
    return 0;
}
