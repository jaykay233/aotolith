#!/usr/bin/env python3
"""Remove the 64 KB per-tile scatter buffer clear from the tiled flash attention.

Section 28 moved `k_repack` from 34.1% to 12.0% of attention, which left `qk_gemm`
at 40.8%. Part of that section is not the GEMM: the loop does

    memset(KQ, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(float));   // 64 KB at Q_TILE=256
    simd_gemm(KQ, Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);
    ggml_vec_scale_f32(Q_TILE_SZ * KV_TILE_SZ, KQ, scale);

so a 64 KB tile is zeroed, then read and written by the GEMM, then read and written
by the scale - five passes over the tile where one would do.

`simd_gemm`'s microkernel seeds its accumulators with `vle32(C)`, which is why the
zeroing exists at all: it accumulates rather than overwrites. Adding a variant whose
accumulators start at `vfmv(0.0f)` removes the need for the clear. That is exact:
`0.0f + x` and a `vle32` of a cleared buffer produce the same bit pattern for every
accumulator, so the result is unchanged rather than merely close.

The scale stays where it is. Folding it into `Q_q` would turn `(a*b)*s` into
`(a*s)*b`, which is a different rounding.

Usage: fa_drop_kq_clear.py [--revert]
"""
import sys

SIMD = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/simd-gemm.h"
OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

UK_OLD = """template <int RM>
static inline void rvv_simd_gemm_ukernel(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, size_t vl)
{
    static_assert(RM >= 1 && RM <= 7, "RM must be 1..7 for LMUL=4");

    vfloat32m4_t acc_0 = __riscv_vle32_v_f32m4(C + 0 * N, vl);
    vfloat32m4_t acc_1, acc_2, acc_3, acc_4, acc_5, acc_6;
    if constexpr (RM > 1) acc_1 = __riscv_vle32_v_f32m4(C + 1 * N, vl);
    if constexpr (RM > 2) acc_2 = __riscv_vle32_v_f32m4(C + 2 * N, vl);
    if constexpr (RM > 3) acc_3 = __riscv_vle32_v_f32m4(C + 3 * N, vl);
    if constexpr (RM > 4) acc_4 = __riscv_vle32_v_f32m4(C + 4 * N, vl);
    if constexpr (RM > 5) acc_5 = __riscv_vle32_v_f32m4(C + 5 * N, vl);
    if constexpr (RM > 6) acc_6 = __riscv_vle32_v_f32m4(C + 6 * N, vl);
"""

UK_NEW = """// CLEAR seeds the accumulators with zero instead of loading C, so a caller that
// knows C is being overwritten outright can skip zeroing it first. Same bit
// pattern as loading a cleared buffer.
template <int RM, bool CLEAR = false>
static inline void rvv_simd_gemm_ukernel(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, size_t vl)
{
    static_assert(RM >= 1 && RM <= 7, "RM must be 1..7 for LMUL=4");

    vfloat32m4_t acc_0 = CLEAR ? __riscv_vfmv_v_f_f32m4(0.0f, vl) : __riscv_vle32_v_f32m4(C + 0 * N, vl);
    vfloat32m4_t acc_1, acc_2, acc_3, acc_4, acc_5, acc_6;
    if constexpr (RM > 1) acc_1 = CLEAR ? __riscv_vfmv_v_f_f32m4(0.0f, vl) : __riscv_vle32_v_f32m4(C + 1 * N, vl);
    if constexpr (RM > 2) acc_2 = CLEAR ? __riscv_vfmv_v_f_f32m4(0.0f, vl) : __riscv_vle32_v_f32m4(C + 2 * N, vl);
    if constexpr (RM > 3) acc_3 = CLEAR ? __riscv_vfmv_v_f_f32m4(0.0f, vl) : __riscv_vle32_v_f32m4(C + 3 * N, vl);
    if constexpr (RM > 4) acc_4 = CLEAR ? __riscv_vfmv_v_f_f32m4(0.0f, vl) : __riscv_vle32_v_f32m4(C + 4 * N, vl);
    if constexpr (RM > 5) acc_5 = CLEAR ? __riscv_vfmv_v_f_f32m4(0.0f, vl) : __riscv_vle32_v_f32m4(C + 5 * N, vl);
    if constexpr (RM > 6) acc_6 = CLEAR ? __riscv_vfmv_v_f_f32m4(0.0f, vl) : __riscv_vle32_v_f32m4(C + 6 * N, vl);
"""

TAIL_OLD = """template <int RM>
static inline void rvv_simd_gemm_dispatch_tail(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, int KN, int remaining_rows)
{
    if constexpr (RM > 0) {
        if (remaining_rows == RM) {
            int64_t jj = 0;
            for (; jj + KN <= N; jj += KN) {
                rvv_simd_gemm_ukernel<RM>(C + jj, A, B + jj, K, N, KN);
            }
            if (jj < N) {
                rvv_simd_gemm_ukernel<RM>(C + jj, A, B + jj, K, N, N - jj);
            }
        } else {
            rvv_simd_gemm_dispatch_tail<RM - 1>(C, A, B, K, N, KN, remaining_rows);
        }
    }
}"""

TAIL_NEW = """template <int RM, bool CLEAR = false>
static inline void rvv_simd_gemm_dispatch_tail(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, int KN, int remaining_rows)
{
    if constexpr (RM > 0) {
        if (remaining_rows == RM) {
            int64_t jj = 0;
            for (; jj + KN <= N; jj += KN) {
                rvv_simd_gemm_ukernel<RM, CLEAR>(C + jj, A, B + jj, K, N, KN);
            }
            if (jj < N) {
                rvv_simd_gemm_ukernel<RM, CLEAR>(C + jj, A, B + jj, K, N, N - jj);
            }
        } else {
            rvv_simd_gemm_dispatch_tail<RM - 1, CLEAR>(C, A, B, K, N, KN, remaining_rows);
        }
    }
}"""

GEMM_OLD = """// C[M x N] += A[M x K] * B[K x N]
static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    const int KN = (int)__riscv_vlenb();
    int64_t ii = 0;
    for (; ii + GEMM_RM <= M; ii += GEMM_RM) {
        int64_t jj = 0;
        for (; jj + KN <= N; jj += KN) {
            rvv_simd_gemm_ukernel<GEMM_RM>(C + jj, A, B + jj, K, N, KN);
        }
        if (jj < N) {
            rvv_simd_gemm_ukernel<GEMM_RM>(C + jj, A, B + jj, K, N, N - jj);
        }
        A += GEMM_RM * K;
        C += GEMM_RM * N;
    }

    int remaining_rows = M - ii;
    rvv_simd_gemm_dispatch_tail<GEMM_RM - 1>(C, A, B, K, N, KN, remaining_rows);
}"""

GEMM_NEW = """// C[M x N] = A[M x K] * B[K x N], C fully overwritten (no pre-clear needed).
template <bool CLEAR>
static void simd_gemm_impl(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    const int KN = (int)__riscv_vlenb();
    int64_t ii = 0;
    for (; ii + GEMM_RM <= M; ii += GEMM_RM) {
        int64_t jj = 0;
        for (; jj + KN <= N; jj += KN) {
            rvv_simd_gemm_ukernel<GEMM_RM, CLEAR>(C + jj, A, B + jj, K, N, KN);
        }
        if (jj < N) {
            rvv_simd_gemm_ukernel<GEMM_RM, CLEAR>(C + jj, A, B + jj, K, N, N - jj);
        }
        A += GEMM_RM * K;
        C += GEMM_RM * N;
    }

    int remaining_rows = M - ii;
    rvv_simd_gemm_dispatch_tail<GEMM_RM - 1, CLEAR>(C, A, B, K, N, KN, remaining_rows);
}

// C[M x N] += A[M x K] * B[K x N]
static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    simd_gemm_impl<false>(C, A, B, M, K, N);
}

// C[M x N] = A[M x K] * B[K x N], for a C whose previous contents do not matter.
static void simd_gemm_nc(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    simd_gemm_impl<true>(C, A, B, M, K, N);
}"""

OPS_OLD = """            memset(KQ, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(float));
            simd_gemm(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);"""

OPS_NEW = """            // No clear: simd_gemm_nc seeds its accumulators at zero, which is the
            // same bits as loading a zeroed tile. See FA_DROP_KQ_CLEAR.
            simd_gemm_nc(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);"""


def main():
    simd = open(SIMD).read()
    ops = open(OPS).read()

    if "--revert" in sys.argv:
        if GEMM_NEW in simd:
            simd = simd.replace(GEMM_NEW, GEMM_OLD, 1)
        if TAIL_NEW in simd:
            simd = simd.replace(TAIL_NEW, TAIL_OLD, 1)
        if UK_NEW in simd:
            simd = simd.replace(UK_NEW, UK_OLD, 1)
        if OPS_NEW in ops:
            ops = ops.replace(OPS_NEW, OPS_OLD, 1)
        open(SIMD, "w").write(simd)
        open(OPS, "w").write(ops)
        print("reverted")
        return 0

    if GEMM_NEW in simd:
        print("already applied")
        return 0
    for name, hay, needle in (("uk", simd, UK_OLD), ("tail", simd, TAIL_OLD),
                              ("gemm", simd, GEMM_OLD), ("ops", ops, OPS_OLD)):
        if hay.count(needle) != 1:
            print("%s anchor count %d" % (name, hay.count(needle)))
            return 1

    simd = simd.replace(UK_OLD, UK_NEW, 1)
    simd = simd.replace(TAIL_OLD, TAIL_NEW, 1)
    simd = simd.replace(GEMM_OLD, GEMM_NEW, 1)
    ops = ops.replace(OPS_OLD, OPS_NEW, 1)
    open(SIMD, "w").write(simd)
    open(OPS, "w").write(ops)
    print("kq clear removed")
    return 0


sys.exit(main())
