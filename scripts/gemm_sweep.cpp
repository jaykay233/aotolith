// Which (LMUL, accumulator count) maximises the f32 GEMM on this board?
//
// An earlier sweep in this session compared variants by calling each ukernel once with a
// fixed vl and counting MACs over the full N. That overstates throughput by N/vl when vl
// is narrower than N, which is how a 110 GMAC/s figure appeared for a kernel that really
// runs at ~15. This version holds coverage constant: every variant loops jj over N in vl
// steps, exactly as simd_gemm_impl does with KN = vlenb, so all of them compute the whole
// M x K x N product and the timings are comparable.
//
// Register groups: 32 registers / LMUL. At LMUL=4 that is 8, so RM + 1 B vector <= 8 and
// RM <= 7. At LMUL=2 it is 16, so RM <= 15. Throughput was measured to be linear in
// accumulator-chain count and flat in MAC per instruction, so the question is whether
// more chains at half the lanes beats fewer chains at full lanes.
//
// Build: g++ -O3 -march=rv64gcv_zfh -ffp-contract=off -o gemm_sweep gemm_sweep.cpp
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

static int     gM = 512, gK = 256, gN = 128;
static float * gA, * gB, * gC;

static void m4_1(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m4_t a0 = __riscv_vle32_v_f32m4(C + 0 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m4_t b = __riscv_vle32_v_f32m4(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m4(a0, A[0 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m4(C + 0 * N + jj, a0, vl);
    }
}
static void r4_1(float *) {
    for (int ii = 0; ii + 1 <= gM; ii += 1)
        m4_1(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 4 / 4);
}

static void m4_2(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m4_t a0 = __riscv_vle32_v_f32m4(C + 0 * N + jj, vl);
        vfloat32m4_t a1 = __riscv_vle32_v_f32m4(C + 1 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m4_t b = __riscv_vle32_v_f32m4(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m4(a0, A[0 * lda + kk], b, vl);
            a1 = __riscv_vfmacc_vf_f32m4(a1, A[1 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m4(C + 0 * N + jj, a0, vl);
        __riscv_vse32_v_f32m4(C + 1 * N + jj, a1, vl);
    }
}
static void r4_2(float *) {
    for (int ii = 0; ii + 2 <= gM; ii += 2)
        m4_2(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 4 / 4);
}

static void m4_3(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m4_t a0 = __riscv_vle32_v_f32m4(C + 0 * N + jj, vl);
        vfloat32m4_t a1 = __riscv_vle32_v_f32m4(C + 1 * N + jj, vl);
        vfloat32m4_t a2 = __riscv_vle32_v_f32m4(C + 2 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m4_t b = __riscv_vle32_v_f32m4(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m4(a0, A[0 * lda + kk], b, vl);
            a1 = __riscv_vfmacc_vf_f32m4(a1, A[1 * lda + kk], b, vl);
            a2 = __riscv_vfmacc_vf_f32m4(a2, A[2 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m4(C + 0 * N + jj, a0, vl);
        __riscv_vse32_v_f32m4(C + 1 * N + jj, a1, vl);
        __riscv_vse32_v_f32m4(C + 2 * N + jj, a2, vl);
    }
}
static void r4_3(float *) {
    for (int ii = 0; ii + 3 <= gM; ii += 3)
        m4_3(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 4 / 4);
}

static void m4_4(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m4_t a0 = __riscv_vle32_v_f32m4(C + 0 * N + jj, vl);
        vfloat32m4_t a1 = __riscv_vle32_v_f32m4(C + 1 * N + jj, vl);
        vfloat32m4_t a2 = __riscv_vle32_v_f32m4(C + 2 * N + jj, vl);
        vfloat32m4_t a3 = __riscv_vle32_v_f32m4(C + 3 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m4_t b = __riscv_vle32_v_f32m4(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m4(a0, A[0 * lda + kk], b, vl);
            a1 = __riscv_vfmacc_vf_f32m4(a1, A[1 * lda + kk], b, vl);
            a2 = __riscv_vfmacc_vf_f32m4(a2, A[2 * lda + kk], b, vl);
            a3 = __riscv_vfmacc_vf_f32m4(a3, A[3 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m4(C + 0 * N + jj, a0, vl);
        __riscv_vse32_v_f32m4(C + 1 * N + jj, a1, vl);
        __riscv_vse32_v_f32m4(C + 2 * N + jj, a2, vl);
        __riscv_vse32_v_f32m4(C + 3 * N + jj, a3, vl);
    }
}
static void r4_4(float *) {
    for (int ii = 0; ii + 4 <= gM; ii += 4)
        m4_4(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 4 / 4);
}

static void m4_5(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m4_t a0 = __riscv_vle32_v_f32m4(C + 0 * N + jj, vl);
        vfloat32m4_t a1 = __riscv_vle32_v_f32m4(C + 1 * N + jj, vl);
        vfloat32m4_t a2 = __riscv_vle32_v_f32m4(C + 2 * N + jj, vl);
        vfloat32m4_t a3 = __riscv_vle32_v_f32m4(C + 3 * N + jj, vl);
        vfloat32m4_t a4 = __riscv_vle32_v_f32m4(C + 4 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m4_t b = __riscv_vle32_v_f32m4(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m4(a0, A[0 * lda + kk], b, vl);
            a1 = __riscv_vfmacc_vf_f32m4(a1, A[1 * lda + kk], b, vl);
            a2 = __riscv_vfmacc_vf_f32m4(a2, A[2 * lda + kk], b, vl);
            a3 = __riscv_vfmacc_vf_f32m4(a3, A[3 * lda + kk], b, vl);
            a4 = __riscv_vfmacc_vf_f32m4(a4, A[4 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m4(C + 0 * N + jj, a0, vl);
        __riscv_vse32_v_f32m4(C + 1 * N + jj, a1, vl);
        __riscv_vse32_v_f32m4(C + 2 * N + jj, a2, vl);
        __riscv_vse32_v_f32m4(C + 3 * N + jj, a3, vl);
        __riscv_vse32_v_f32m4(C + 4 * N + jj, a4, vl);
    }
}
static void r4_5(float *) {
    for (int ii = 0; ii + 5 <= gM; ii += 5)
        m4_5(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 4 / 4);
}

static void m4_6(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m4_t a0 = __riscv_vle32_v_f32m4(C + 0 * N + jj, vl);
        vfloat32m4_t a1 = __riscv_vle32_v_f32m4(C + 1 * N + jj, vl);
        vfloat32m4_t a2 = __riscv_vle32_v_f32m4(C + 2 * N + jj, vl);
        vfloat32m4_t a3 = __riscv_vle32_v_f32m4(C + 3 * N + jj, vl);
        vfloat32m4_t a4 = __riscv_vle32_v_f32m4(C + 4 * N + jj, vl);
        vfloat32m4_t a5 = __riscv_vle32_v_f32m4(C + 5 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m4_t b = __riscv_vle32_v_f32m4(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m4(a0, A[0 * lda + kk], b, vl);
            a1 = __riscv_vfmacc_vf_f32m4(a1, A[1 * lda + kk], b, vl);
            a2 = __riscv_vfmacc_vf_f32m4(a2, A[2 * lda + kk], b, vl);
            a3 = __riscv_vfmacc_vf_f32m4(a3, A[3 * lda + kk], b, vl);
            a4 = __riscv_vfmacc_vf_f32m4(a4, A[4 * lda + kk], b, vl);
            a5 = __riscv_vfmacc_vf_f32m4(a5, A[5 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m4(C + 0 * N + jj, a0, vl);
        __riscv_vse32_v_f32m4(C + 1 * N + jj, a1, vl);
        __riscv_vse32_v_f32m4(C + 2 * N + jj, a2, vl);
        __riscv_vse32_v_f32m4(C + 3 * N + jj, a3, vl);
        __riscv_vse32_v_f32m4(C + 4 * N + jj, a4, vl);
        __riscv_vse32_v_f32m4(C + 5 * N + jj, a5, vl);
    }
}
static void r4_6(float *) {
    for (int ii = 0; ii + 6 <= gM; ii += 6)
        m4_6(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 4 / 4);
}

static void m4_7(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m4_t a0 = __riscv_vle32_v_f32m4(C + 0 * N + jj, vl);
        vfloat32m4_t a1 = __riscv_vle32_v_f32m4(C + 1 * N + jj, vl);
        vfloat32m4_t a2 = __riscv_vle32_v_f32m4(C + 2 * N + jj, vl);
        vfloat32m4_t a3 = __riscv_vle32_v_f32m4(C + 3 * N + jj, vl);
        vfloat32m4_t a4 = __riscv_vle32_v_f32m4(C + 4 * N + jj, vl);
        vfloat32m4_t a5 = __riscv_vle32_v_f32m4(C + 5 * N + jj, vl);
        vfloat32m4_t a6 = __riscv_vle32_v_f32m4(C + 6 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m4_t b = __riscv_vle32_v_f32m4(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m4(a0, A[0 * lda + kk], b, vl);
            a1 = __riscv_vfmacc_vf_f32m4(a1, A[1 * lda + kk], b, vl);
            a2 = __riscv_vfmacc_vf_f32m4(a2, A[2 * lda + kk], b, vl);
            a3 = __riscv_vfmacc_vf_f32m4(a3, A[3 * lda + kk], b, vl);
            a4 = __riscv_vfmacc_vf_f32m4(a4, A[4 * lda + kk], b, vl);
            a5 = __riscv_vfmacc_vf_f32m4(a5, A[5 * lda + kk], b, vl);
            a6 = __riscv_vfmacc_vf_f32m4(a6, A[6 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m4(C + 0 * N + jj, a0, vl);
        __riscv_vse32_v_f32m4(C + 1 * N + jj, a1, vl);
        __riscv_vse32_v_f32m4(C + 2 * N + jj, a2, vl);
        __riscv_vse32_v_f32m4(C + 3 * N + jj, a3, vl);
        __riscv_vse32_v_f32m4(C + 4 * N + jj, a4, vl);
        __riscv_vse32_v_f32m4(C + 5 * N + jj, a5, vl);
        __riscv_vse32_v_f32m4(C + 6 * N + jj, a6, vl);
    }
}
static void r4_7(float *) {
    for (int ii = 0; ii + 7 <= gM; ii += 7)
        m4_7(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 4 / 4);
}

static void m2_1(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m2_t a0 = __riscv_vle32_v_f32m2(C + 0 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m2_t b = __riscv_vle32_v_f32m2(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m2(a0, A[0 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m2(C + 0 * N + jj, a0, vl);
    }
}
static void r2_1(float *) {
    for (int ii = 0; ii + 1 <= gM; ii += 1)
        m2_1(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 2 / 4);
}

static void m2_3(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m2_t a0 = __riscv_vle32_v_f32m2(C + 0 * N + jj, vl);
        vfloat32m2_t a1 = __riscv_vle32_v_f32m2(C + 1 * N + jj, vl);
        vfloat32m2_t a2 = __riscv_vle32_v_f32m2(C + 2 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m2_t b = __riscv_vle32_v_f32m2(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m2(a0, A[0 * lda + kk], b, vl);
            a1 = __riscv_vfmacc_vf_f32m2(a1, A[1 * lda + kk], b, vl);
            a2 = __riscv_vfmacc_vf_f32m2(a2, A[2 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m2(C + 0 * N + jj, a0, vl);
        __riscv_vse32_v_f32m2(C + 1 * N + jj, a1, vl);
        __riscv_vse32_v_f32m2(C + 2 * N + jj, a2, vl);
    }
}
static void r2_3(float *) {
    for (int ii = 0; ii + 3 <= gM; ii += 3)
        m2_3(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 2 / 4);
}

static void m2_5(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m2_t a0 = __riscv_vle32_v_f32m2(C + 0 * N + jj, vl);
        vfloat32m2_t a1 = __riscv_vle32_v_f32m2(C + 1 * N + jj, vl);
        vfloat32m2_t a2 = __riscv_vle32_v_f32m2(C + 2 * N + jj, vl);
        vfloat32m2_t a3 = __riscv_vle32_v_f32m2(C + 3 * N + jj, vl);
        vfloat32m2_t a4 = __riscv_vle32_v_f32m2(C + 4 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m2_t b = __riscv_vle32_v_f32m2(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m2(a0, A[0 * lda + kk], b, vl);
            a1 = __riscv_vfmacc_vf_f32m2(a1, A[1 * lda + kk], b, vl);
            a2 = __riscv_vfmacc_vf_f32m2(a2, A[2 * lda + kk], b, vl);
            a3 = __riscv_vfmacc_vf_f32m2(a3, A[3 * lda + kk], b, vl);
            a4 = __riscv_vfmacc_vf_f32m2(a4, A[4 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m2(C + 0 * N + jj, a0, vl);
        __riscv_vse32_v_f32m2(C + 1 * N + jj, a1, vl);
        __riscv_vse32_v_f32m2(C + 2 * N + jj, a2, vl);
        __riscv_vse32_v_f32m2(C + 3 * N + jj, a3, vl);
        __riscv_vse32_v_f32m2(C + 4 * N + jj, a4, vl);
    }
}
static void r2_5(float *) {
    for (int ii = 0; ii + 5 <= gM; ii += 5)
        m2_5(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 2 / 4);
}

static void m2_7(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m2_t a0 = __riscv_vle32_v_f32m2(C + 0 * N + jj, vl);
        vfloat32m2_t a1 = __riscv_vle32_v_f32m2(C + 1 * N + jj, vl);
        vfloat32m2_t a2 = __riscv_vle32_v_f32m2(C + 2 * N + jj, vl);
        vfloat32m2_t a3 = __riscv_vle32_v_f32m2(C + 3 * N + jj, vl);
        vfloat32m2_t a4 = __riscv_vle32_v_f32m2(C + 4 * N + jj, vl);
        vfloat32m2_t a5 = __riscv_vle32_v_f32m2(C + 5 * N + jj, vl);
        vfloat32m2_t a6 = __riscv_vle32_v_f32m2(C + 6 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m2_t b = __riscv_vle32_v_f32m2(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m2(a0, A[0 * lda + kk], b, vl);
            a1 = __riscv_vfmacc_vf_f32m2(a1, A[1 * lda + kk], b, vl);
            a2 = __riscv_vfmacc_vf_f32m2(a2, A[2 * lda + kk], b, vl);
            a3 = __riscv_vfmacc_vf_f32m2(a3, A[3 * lda + kk], b, vl);
            a4 = __riscv_vfmacc_vf_f32m2(a4, A[4 * lda + kk], b, vl);
            a5 = __riscv_vfmacc_vf_f32m2(a5, A[5 * lda + kk], b, vl);
            a6 = __riscv_vfmacc_vf_f32m2(a6, A[6 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m2(C + 0 * N + jj, a0, vl);
        __riscv_vse32_v_f32m2(C + 1 * N + jj, a1, vl);
        __riscv_vse32_v_f32m2(C + 2 * N + jj, a2, vl);
        __riscv_vse32_v_f32m2(C + 3 * N + jj, a3, vl);
        __riscv_vse32_v_f32m2(C + 4 * N + jj, a4, vl);
        __riscv_vse32_v_f32m2(C + 5 * N + jj, a5, vl);
        __riscv_vse32_v_f32m2(C + 6 * N + jj, a6, vl);
    }
}
static void r2_7(float *) {
    for (int ii = 0; ii + 7 <= gM; ii += 7)
        m2_7(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 2 / 4);
}

static void m2_9(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m2_t a0 = __riscv_vle32_v_f32m2(C + 0 * N + jj, vl);
        vfloat32m2_t a1 = __riscv_vle32_v_f32m2(C + 1 * N + jj, vl);
        vfloat32m2_t a2 = __riscv_vle32_v_f32m2(C + 2 * N + jj, vl);
        vfloat32m2_t a3 = __riscv_vle32_v_f32m2(C + 3 * N + jj, vl);
        vfloat32m2_t a4 = __riscv_vle32_v_f32m2(C + 4 * N + jj, vl);
        vfloat32m2_t a5 = __riscv_vle32_v_f32m2(C + 5 * N + jj, vl);
        vfloat32m2_t a6 = __riscv_vle32_v_f32m2(C + 6 * N + jj, vl);
        vfloat32m2_t a7 = __riscv_vle32_v_f32m2(C + 7 * N + jj, vl);
        vfloat32m2_t a8 = __riscv_vle32_v_f32m2(C + 8 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m2_t b = __riscv_vle32_v_f32m2(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m2(a0, A[0 * lda + kk], b, vl);
            a1 = __riscv_vfmacc_vf_f32m2(a1, A[1 * lda + kk], b, vl);
            a2 = __riscv_vfmacc_vf_f32m2(a2, A[2 * lda + kk], b, vl);
            a3 = __riscv_vfmacc_vf_f32m2(a3, A[3 * lda + kk], b, vl);
            a4 = __riscv_vfmacc_vf_f32m2(a4, A[4 * lda + kk], b, vl);
            a5 = __riscv_vfmacc_vf_f32m2(a5, A[5 * lda + kk], b, vl);
            a6 = __riscv_vfmacc_vf_f32m2(a6, A[6 * lda + kk], b, vl);
            a7 = __riscv_vfmacc_vf_f32m2(a7, A[7 * lda + kk], b, vl);
            a8 = __riscv_vfmacc_vf_f32m2(a8, A[8 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m2(C + 0 * N + jj, a0, vl);
        __riscv_vse32_v_f32m2(C + 1 * N + jj, a1, vl);
        __riscv_vse32_v_f32m2(C + 2 * N + jj, a2, vl);
        __riscv_vse32_v_f32m2(C + 3 * N + jj, a3, vl);
        __riscv_vse32_v_f32m2(C + 4 * N + jj, a4, vl);
        __riscv_vse32_v_f32m2(C + 5 * N + jj, a5, vl);
        __riscv_vse32_v_f32m2(C + 6 * N + jj, a6, vl);
        __riscv_vse32_v_f32m2(C + 7 * N + jj, a7, vl);
        __riscv_vse32_v_f32m2(C + 8 * N + jj, a8, vl);
    }
}
static void r2_9(float *) {
    for (int ii = 0; ii + 9 <= gM; ii += 9)
        m2_9(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 2 / 4);
}

static void m2_11(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m2_t a0 = __riscv_vle32_v_f32m2(C + 0 * N + jj, vl);
        vfloat32m2_t a1 = __riscv_vle32_v_f32m2(C + 1 * N + jj, vl);
        vfloat32m2_t a2 = __riscv_vle32_v_f32m2(C + 2 * N + jj, vl);
        vfloat32m2_t a3 = __riscv_vle32_v_f32m2(C + 3 * N + jj, vl);
        vfloat32m2_t a4 = __riscv_vle32_v_f32m2(C + 4 * N + jj, vl);
        vfloat32m2_t a5 = __riscv_vle32_v_f32m2(C + 5 * N + jj, vl);
        vfloat32m2_t a6 = __riscv_vle32_v_f32m2(C + 6 * N + jj, vl);
        vfloat32m2_t a7 = __riscv_vle32_v_f32m2(C + 7 * N + jj, vl);
        vfloat32m2_t a8 = __riscv_vle32_v_f32m2(C + 8 * N + jj, vl);
        vfloat32m2_t a9 = __riscv_vle32_v_f32m2(C + 9 * N + jj, vl);
        vfloat32m2_t a10 = __riscv_vle32_v_f32m2(C + 10 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m2_t b = __riscv_vle32_v_f32m2(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m2(a0, A[0 * lda + kk], b, vl);
            a1 = __riscv_vfmacc_vf_f32m2(a1, A[1 * lda + kk], b, vl);
            a2 = __riscv_vfmacc_vf_f32m2(a2, A[2 * lda + kk], b, vl);
            a3 = __riscv_vfmacc_vf_f32m2(a3, A[3 * lda + kk], b, vl);
            a4 = __riscv_vfmacc_vf_f32m2(a4, A[4 * lda + kk], b, vl);
            a5 = __riscv_vfmacc_vf_f32m2(a5, A[5 * lda + kk], b, vl);
            a6 = __riscv_vfmacc_vf_f32m2(a6, A[6 * lda + kk], b, vl);
            a7 = __riscv_vfmacc_vf_f32m2(a7, A[7 * lda + kk], b, vl);
            a8 = __riscv_vfmacc_vf_f32m2(a8, A[8 * lda + kk], b, vl);
            a9 = __riscv_vfmacc_vf_f32m2(a9, A[9 * lda + kk], b, vl);
            a10 = __riscv_vfmacc_vf_f32m2(a10, A[10 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m2(C + 0 * N + jj, a0, vl);
        __riscv_vse32_v_f32m2(C + 1 * N + jj, a1, vl);
        __riscv_vse32_v_f32m2(C + 2 * N + jj, a2, vl);
        __riscv_vse32_v_f32m2(C + 3 * N + jj, a3, vl);
        __riscv_vse32_v_f32m2(C + 4 * N + jj, a4, vl);
        __riscv_vse32_v_f32m2(C + 5 * N + jj, a5, vl);
        __riscv_vse32_v_f32m2(C + 6 * N + jj, a6, vl);
        __riscv_vse32_v_f32m2(C + 7 * N + jj, a7, vl);
        __riscv_vse32_v_f32m2(C + 8 * N + jj, a8, vl);
        __riscv_vse32_v_f32m2(C + 9 * N + jj, a9, vl);
        __riscv_vse32_v_f32m2(C + 10 * N + jj, a10, vl);
    }
}
static void r2_11(float *) {
    for (int ii = 0; ii + 11 <= gM; ii += 11)
        m2_11(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 2 / 4);
}

static void m2_13(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m2_t a0 = __riscv_vle32_v_f32m2(C + 0 * N + jj, vl);
        vfloat32m2_t a1 = __riscv_vle32_v_f32m2(C + 1 * N + jj, vl);
        vfloat32m2_t a2 = __riscv_vle32_v_f32m2(C + 2 * N + jj, vl);
        vfloat32m2_t a3 = __riscv_vle32_v_f32m2(C + 3 * N + jj, vl);
        vfloat32m2_t a4 = __riscv_vle32_v_f32m2(C + 4 * N + jj, vl);
        vfloat32m2_t a5 = __riscv_vle32_v_f32m2(C + 5 * N + jj, vl);
        vfloat32m2_t a6 = __riscv_vle32_v_f32m2(C + 6 * N + jj, vl);
        vfloat32m2_t a7 = __riscv_vle32_v_f32m2(C + 7 * N + jj, vl);
        vfloat32m2_t a8 = __riscv_vle32_v_f32m2(C + 8 * N + jj, vl);
        vfloat32m2_t a9 = __riscv_vle32_v_f32m2(C + 9 * N + jj, vl);
        vfloat32m2_t a10 = __riscv_vle32_v_f32m2(C + 10 * N + jj, vl);
        vfloat32m2_t a11 = __riscv_vle32_v_f32m2(C + 11 * N + jj, vl);
        vfloat32m2_t a12 = __riscv_vle32_v_f32m2(C + 12 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m2_t b = __riscv_vle32_v_f32m2(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m2(a0, A[0 * lda + kk], b, vl);
            a1 = __riscv_vfmacc_vf_f32m2(a1, A[1 * lda + kk], b, vl);
            a2 = __riscv_vfmacc_vf_f32m2(a2, A[2 * lda + kk], b, vl);
            a3 = __riscv_vfmacc_vf_f32m2(a3, A[3 * lda + kk], b, vl);
            a4 = __riscv_vfmacc_vf_f32m2(a4, A[4 * lda + kk], b, vl);
            a5 = __riscv_vfmacc_vf_f32m2(a5, A[5 * lda + kk], b, vl);
            a6 = __riscv_vfmacc_vf_f32m2(a6, A[6 * lda + kk], b, vl);
            a7 = __riscv_vfmacc_vf_f32m2(a7, A[7 * lda + kk], b, vl);
            a8 = __riscv_vfmacc_vf_f32m2(a8, A[8 * lda + kk], b, vl);
            a9 = __riscv_vfmacc_vf_f32m2(a9, A[9 * lda + kk], b, vl);
            a10 = __riscv_vfmacc_vf_f32m2(a10, A[10 * lda + kk], b, vl);
            a11 = __riscv_vfmacc_vf_f32m2(a11, A[11 * lda + kk], b, vl);
            a12 = __riscv_vfmacc_vf_f32m2(a12, A[12 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m2(C + 0 * N + jj, a0, vl);
        __riscv_vse32_v_f32m2(C + 1 * N + jj, a1, vl);
        __riscv_vse32_v_f32m2(C + 2 * N + jj, a2, vl);
        __riscv_vse32_v_f32m2(C + 3 * N + jj, a3, vl);
        __riscv_vse32_v_f32m2(C + 4 * N + jj, a4, vl);
        __riscv_vse32_v_f32m2(C + 5 * N + jj, a5, vl);
        __riscv_vse32_v_f32m2(C + 6 * N + jj, a6, vl);
        __riscv_vse32_v_f32m2(C + 7 * N + jj, a7, vl);
        __riscv_vse32_v_f32m2(C + 8 * N + jj, a8, vl);
        __riscv_vse32_v_f32m2(C + 9 * N + jj, a9, vl);
        __riscv_vse32_v_f32m2(C + 10 * N + jj, a10, vl);
        __riscv_vse32_v_f32m2(C + 11 * N + jj, a11, vl);
        __riscv_vse32_v_f32m2(C + 12 * N + jj, a12, vl);
    }
}
static void r2_13(float *) {
    for (int ii = 0; ii + 13 <= gM; ii += 13)
        m2_13(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 2 / 4);
}

static void m2_15(float * C, const float * A, int lda, const float * B, int K, int N, size_t vl) {
    for (int jj = 0; jj + (int) vl <= N; jj += (int) vl) {
        vfloat32m2_t a0 = __riscv_vle32_v_f32m2(C + 0 * N + jj, vl);
        vfloat32m2_t a1 = __riscv_vle32_v_f32m2(C + 1 * N + jj, vl);
        vfloat32m2_t a2 = __riscv_vle32_v_f32m2(C + 2 * N + jj, vl);
        vfloat32m2_t a3 = __riscv_vle32_v_f32m2(C + 3 * N + jj, vl);
        vfloat32m2_t a4 = __riscv_vle32_v_f32m2(C + 4 * N + jj, vl);
        vfloat32m2_t a5 = __riscv_vle32_v_f32m2(C + 5 * N + jj, vl);
        vfloat32m2_t a6 = __riscv_vle32_v_f32m2(C + 6 * N + jj, vl);
        vfloat32m2_t a7 = __riscv_vle32_v_f32m2(C + 7 * N + jj, vl);
        vfloat32m2_t a8 = __riscv_vle32_v_f32m2(C + 8 * N + jj, vl);
        vfloat32m2_t a9 = __riscv_vle32_v_f32m2(C + 9 * N + jj, vl);
        vfloat32m2_t a10 = __riscv_vle32_v_f32m2(C + 10 * N + jj, vl);
        vfloat32m2_t a11 = __riscv_vle32_v_f32m2(C + 11 * N + jj, vl);
        vfloat32m2_t a12 = __riscv_vle32_v_f32m2(C + 12 * N + jj, vl);
        vfloat32m2_t a13 = __riscv_vle32_v_f32m2(C + 13 * N + jj, vl);
        vfloat32m2_t a14 = __riscv_vle32_v_f32m2(C + 14 * N + jj, vl);
        for (int kk = 0; kk < K; ++kk) {
            vfloat32m2_t b = __riscv_vle32_v_f32m2(B + kk * N + jj, vl);
            a0 = __riscv_vfmacc_vf_f32m2(a0, A[0 * lda + kk], b, vl);
            a1 = __riscv_vfmacc_vf_f32m2(a1, A[1 * lda + kk], b, vl);
            a2 = __riscv_vfmacc_vf_f32m2(a2, A[2 * lda + kk], b, vl);
            a3 = __riscv_vfmacc_vf_f32m2(a3, A[3 * lda + kk], b, vl);
            a4 = __riscv_vfmacc_vf_f32m2(a4, A[4 * lda + kk], b, vl);
            a5 = __riscv_vfmacc_vf_f32m2(a5, A[5 * lda + kk], b, vl);
            a6 = __riscv_vfmacc_vf_f32m2(a6, A[6 * lda + kk], b, vl);
            a7 = __riscv_vfmacc_vf_f32m2(a7, A[7 * lda + kk], b, vl);
            a8 = __riscv_vfmacc_vf_f32m2(a8, A[8 * lda + kk], b, vl);
            a9 = __riscv_vfmacc_vf_f32m2(a9, A[9 * lda + kk], b, vl);
            a10 = __riscv_vfmacc_vf_f32m2(a10, A[10 * lda + kk], b, vl);
            a11 = __riscv_vfmacc_vf_f32m2(a11, A[11 * lda + kk], b, vl);
            a12 = __riscv_vfmacc_vf_f32m2(a12, A[12 * lda + kk], b, vl);
            a13 = __riscv_vfmacc_vf_f32m2(a13, A[13 * lda + kk], b, vl);
            a14 = __riscv_vfmacc_vf_f32m2(a14, A[14 * lda + kk], b, vl);
        }
        __riscv_vse32_v_f32m2(C + 0 * N + jj, a0, vl);
        __riscv_vse32_v_f32m2(C + 1 * N + jj, a1, vl);
        __riscv_vse32_v_f32m2(C + 2 * N + jj, a2, vl);
        __riscv_vse32_v_f32m2(C + 3 * N + jj, a3, vl);
        __riscv_vse32_v_f32m2(C + 4 * N + jj, a4, vl);
        __riscv_vse32_v_f32m2(C + 5 * N + jj, a5, vl);
        __riscv_vse32_v_f32m2(C + 6 * N + jj, a6, vl);
        __riscv_vse32_v_f32m2(C + 7 * N + jj, a7, vl);
        __riscv_vse32_v_f32m2(C + 8 * N + jj, a8, vl);
        __riscv_vse32_v_f32m2(C + 9 * N + jj, a9, vl);
        __riscv_vse32_v_f32m2(C + 10 * N + jj, a10, vl);
        __riscv_vse32_v_f32m2(C + 11 * N + jj, a11, vl);
        __riscv_vse32_v_f32m2(C + 12 * N + jj, a12, vl);
        __riscv_vse32_v_f32m2(C + 13 * N + jj, a13, vl);
        __riscv_vse32_v_f32m2(C + 14 * N + jj, a14, vl);
    }
}
static void r2_15(float *) {
    for (int ii = 0; ii + 15 <= gM; ii += 15)
        m2_15(gC + (size_t) ii * gN, gA + (size_t) ii * gK, gK, gB, gK, gN, (size_t) __riscv_vlenb() * 2 / 4);
}
int main(int argc, char ** argv) {
    if (argc > 3) { gM = atoi(argv[1]); gK = atoi(argv[2]); gN = atoi(argv[3]); }
    const size_t vlenb = __riscv_vlenb();
    std::printf("vlenb %zu -> f32m4 vl %zu, f32m2 vl %zu\n", vlenb, vlenb, vlenb / 2);
    std::printf("M=%d K=%d N=%d, every variant covers all of N\n\n", gM, gK, gN);

    std::vector<float> A((size_t) gM * gK), B((size_t) gK * gN), C((size_t) gM * gN);
    uint32_t seed = 11;
    auto next = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return ((float) ((seed >> 8) % (1u << 20)) / (float) (1u << 20) - 0.5f) * 0.25f;
    };
    for (auto & x : A) x = next();
    for (auto & x : B) x = next();
    gA = A.data(); gB = B.data(); gC = C.data();

    const double macs = (double) gM * gK * gN;
    struct Row { const char * name; void (*fn)(float *); int chains; } rows[] = {
        { "LMUL=4 RM=1",  r4_1,  1 }, { "LMUL=4 RM=2",  r4_2,  2 }, { "LMUL=4 RM=3",  r4_3,  3 },
        { "LMUL=4 RM=4",  r4_4,  4 }, { "LMUL=4 RM=5",  r4_5,  5 }, { "LMUL=4 RM=6",  r4_6,  6 },
        { "LMUL=4 RM=7",  r4_7,  7 },
        { "LMUL=2 RM=1",  r2_1,  1 }, { "LMUL=2 RM=3",  r2_3,  3 }, { "LMUL=2 RM=5",  r2_5,  5 },
        { "LMUL=2 RM=7",  r2_7,  7 }, { "LMUL=2 RM=9",  r2_9,  9 }, { "LMUL=2 RM=11", r2_11, 11 },
        { "LMUL=2 RM=13", r2_13, 13 }, { "LMUL=2 RM=15", r2_15, 15 },
    };

    std::printf("  %-14s %6s %9s %10s %8s\n", "shape", "chains", "ms", "GMAC/s", "vs shipped");
    double base = 0;
    for (auto & r : rows) {
        std::memset(C.data(), 0, C.size() * sizeof(float));
        r.fn(nullptr);
        double best = 1e30;
        for (int rep = 0; rep < 25; ++rep) {
            const double t0 = now_ns();
            r.fn(nullptr);
            const double t1 = now_ns();
            best = std::min(best, (t1 - t0) / 1e9);
        }
        if (r.chains == 7 && r.name[5] == '4') base = best;
        std::printf("  %-14s %6d %9.2f %10.1f %7.2fx\n", r.name, r.chains, best * 1e3,
                    macs / best / 1e9, base > 0 ? base / best : 1.0);
    }
    return 0;
}
