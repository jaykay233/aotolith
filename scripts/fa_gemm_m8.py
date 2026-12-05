#!/usr/bin/env python3
"""Add an LMUL=8 variant of the small-GEMM microkernel and use it for attention.

`rvv_simd_gemm_ukernel` holds `GEMM_RM = 7` accumulator vectors at LMUL=4 plus one
B vector, which is the whole 32-register file. Per k step it issues 7 scalar loads,
1 vector load and 7 `vfmacc.vf`: 15 instructions for 7 * 32 = 224 MAC, i.e. 14.9 MAC
per instruction. The attention QK GEMM runs at 110 GMAC/s, which at 8 cores and
1.8 GHz is about 0.95 instructions per cycle, so that kernel is issue bound and the
only way forward is more MACs per instruction.

Widening to LMUL=8 gives 64 lanes per vector. Three accumulators plus the B vector
fill the register file, so RM drops to 3, but each k step is now 3 scalar loads,
1 vector load and 3 `vfmacc.vf`: 7 instructions for 3 * 64 = 192 MAC, i.e. 27.4 MAC
per instruction, about 1.8x the LMUL=4 ratio.

This is bit-exact by construction. Vector width only changes how many *output
elements* are computed per step; every output element still sums its own k
contributions in increasing k order inside a single accumulator lane. No reduction
is reassociated.

Guard: the m8 path needs N divisible by 2 * vlenb (64 on this board) so that a whole
row is covered by whole vectors. The attention calls use N = KV_TILE_SZ = 64 (QK)
and N = DV = 256 (PV), both exact.

Knobs, both off by default so the shipped path is unchanged:

    GGML_FA_GEMM_M8=1     use the m8 kernel for the attention GEMMs
    GGML_FA_GEMM_RM=n     accumulator count for it (2 or 3, default 3)

Usage: fa_gemm_m8.py [--revert]
"""
import sys

HDR = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/simd-gemm.h"
OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

ANCHOR_HDR = """// C[M x N] = A[M x K] * B[K x N], for a C whose previous contents do not matter.
static void simd_gemm_nc(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    simd_gemm_impl<true>(C, A, B, M, K, N);
}
"""

M8 = """// FA_GEMM_M8_BEGIN (see fa_gemm_m8.py)
// LMUL=8 microkernel. Same contract as rvv_simd_gemm_ukernel, but a vector holds
// 2*vlenb f32 elements, so `vl` is 2*vlenb and three accumulators plus the B vector
// fill the register file. Wider N per step is what raises MAC per instruction; the
// k reduction order is untouched, so the result is bit-identical to the m4 kernel.
template <int RM, bool CLEAR>
static inline void rvv_simd_gemm_ukernel_m8(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, size_t vl)
{
    static_assert(RM >= 1 && RM <= 3, "RM must be 1..3 for LMUL=8");

    vfloat32m8_t acc_0 = CLEAR ? __riscv_vfmv_v_f_f32m8(0.0f, vl) : __riscv_vle32_v_f32m8(C + 0 * N, vl);
    vfloat32m8_t acc_1, acc_2;
    if constexpr (RM > 1) acc_1 = CLEAR ? __riscv_vfmv_v_f_f32m8(0.0f, vl) : __riscv_vle32_v_f32m8(C + 1 * N, vl);
    if constexpr (RM > 2) acc_2 = CLEAR ? __riscv_vfmv_v_f_f32m8(0.0f, vl) : __riscv_vle32_v_f32m8(C + 2 * N, vl);

    for (int kk = 0; kk < K; kk++) {
        vfloat32m8_t b_0 = __riscv_vle32_v_f32m8(B + kk * N, vl);

                              acc_0 = __riscv_vfmacc_vf_f32m8(acc_0, A[0 * K + kk], b_0, vl);
        if constexpr (RM > 1) acc_1 = __riscv_vfmacc_vf_f32m8(acc_1, A[1 * K + kk], b_0, vl);
        if constexpr (RM > 2) acc_2 = __riscv_vfmacc_vf_f32m8(acc_2, A[2 * K + kk], b_0, vl);
    }

                          __riscv_vse32_v_f32m8(C + 0 * N, acc_0, vl);
    if constexpr (RM > 1) __riscv_vse32_v_f32m8(C + 1 * N, acc_1, vl);
    if constexpr (RM > 2) __riscv_vse32_v_f32m8(C + 2 * N, acc_2, vl);
}

template <bool CLEAR>
static void simd_gemm_m8_impl(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    static const int fa_rm = [] {
        const char * s = getenv("GGML_FA_GEMM_RM");
        const int    v = s ? atoi(s) : 3;
        return (v >= 2 && v <= 3) ? v : 3;
    }();

    const size_t vl = 2 * __riscv_vlenb();
    const int    R  = (fa_rm == 2) ? 2 : 3;

    int64_t ii = 0;
    for (; ii + R <= M; ii += R) {
        int jj = 0;
        for (; jj + (int) vl <= N; jj += (int) vl) {
            if (R == 2) {
                rvv_simd_gemm_ukernel_m8<2, CLEAR>(C + jj, A, B + jj, K, N, vl);
            } else {
                rvv_simd_gemm_ukernel_m8<3, CLEAR>(C + jj, A, B + jj, K, N, vl);
            }
        }
        A += R * K;
        C += R * N;
    }

    // Remaining rows: fall back to the m4 kernel, which covers 1..7 rows exactly.
    const int remaining = (int) (M - ii);
    if (remaining > 0) {
        rvv_simd_gemm_dispatch_tail<GEMM_RM - 1, CLEAR>(C, A, B, K, N, (int) __riscv_vlenb(), remaining);
    }
}

static bool fa_gemm_use_m8(int N) {
    static const bool on = [] {
        const char * s = getenv("GGML_FA_GEMM_M8");
        return s != nullptr && atoi(s) != 0;
    }();
    return on && (N % (int) (2 * __riscv_vlenb())) == 0;
}

// C[M x N] = A[M x K] * B[K x N], previous C discarded, LMUL=8 when enabled.
static void simd_gemm_nc_wide(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    if (fa_gemm_use_m8(N)) {
        simd_gemm_m8_impl<true>(C, A, B, M, K, N);
    } else {
        simd_gemm_impl<true>(C, A, B, M, K, N);
    }
}

// C[M x N] += A[M x K] * B[K x N], LMUL=8 when enabled.
static void simd_gemm_wide(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    if (fa_gemm_use_m8(N)) {
        simd_gemm_m8_impl<false>(C, A, B, M, K, N);
    } else {
        simd_gemm_impl<false>(C, A, B, M, K, N);
    }
}
// FA_GEMM_M8_END

// C[M x N] = A[M x K] * B[K x N], for a C whose previous contents do not matter.
static void simd_gemm_nc(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    simd_gemm_impl<true>(C, A, B, M, K, N);
}
"""

OLD_QK = "            simd_gemm_nc(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);"
NEW_QK = "            simd_gemm_nc_wide(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);"

OLD_PV = "            simd_gemm(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);"
NEW_PV = "            simd_gemm_wide(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);"


def main():
    hdr = open(HDR).read()
    ops = open(OPS).read()

    if "--revert" in sys.argv:
        if "FA_GEMM_M8_BEGIN" in hdr:
            start = hdr.index("// FA_GEMM_M8_BEGIN")
            end = hdr.index("// FA_GEMM_M8_END") + len("// FA_GEMM_M8_END\n")
            hdr = hdr[:start] + hdr[end:]
            open(HDR, "w").write(hdr)
        ops = ops.replace(NEW_QK, OLD_QK).replace(NEW_PV, OLD_PV)
        open(OPS, "w").write(ops)
        print("m8 kernel removed")
        return 0

    if "FA_GEMM_M8_BEGIN" in hdr:
        print("already applied")
        return 0
    if hdr.count(ANCHOR_HDR) != 1:
        print("hdr anchor count %d" % hdr.count(ANCHOR_HDR))
        return 1
    if ops.count(OLD_QK) != 1 or ops.count(OLD_PV) != 1:
        print("ops anchor counts %d / %d" % (ops.count(OLD_QK), ops.count(OLD_PV)))
        return 1
    hdr = hdr.replace(ANCHOR_HDR, M8, 1)
    if "#include <cstdlib>" not in hdr:
        hdr = hdr.replace("#include <cstring>\n", "#include <cstdlib>\n#include <cstring>\n", 1)
    ops = ops.replace(OLD_QK, NEW_QK).replace(OLD_PV, NEW_PV)
    open(HDR, "w").write(hdr)
    open(OPS, "w").write(ops)
    print("m8 kernel added")
    return 0


sys.exit(main())
