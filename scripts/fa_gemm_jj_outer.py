#!/usr/bin/env python3
"""Interchange the two block loops in the f32 GEMM so the B slice stays hot.

`simd_gemm_impl` walks row blocks outermost and the 32-lane N blocks innermost:

    for ii in steps of GEMM_RM:        // 74 blocks over Q_TILE = 512
        for jj in steps of KN:         // 2 blocks over KV_TILE = 64
            ukernel(C + ii*N + jj, A + ii*K, B + jj, K, N, KN)

Each ukernel call reads the whole B slice for that jj - `K * KN` floats, 32 KB at
K = 256 - and there are `74 * 2 = 148` calls, so B is read 4.7 MB per tile. Over the
2.94M tiles of a 10k prefill that is 13.7 TB in 72.5 s, 190 GB/s, which would have to be
served by the 4 MB L2.

Both loops cover *independent* output blocks, so their order cannot change a single
resulting bit: each output element still accumulates its own k contributions in
increasing k order inside one accumulator lane. Swapping them puts the `jj` loop
outside, and then B's 32 KB slice is read by all 74 row blocks while it is hot:

    for jj:                            // 2 blocks
        for ii in steps of GEMM_RM:    // 74 blocks, B stays in L1
            ukernel(...)

B traffic drops from 4.7 MB to 64 KB per tile, and the instruction count is unchanged -
this is not the §36 experiment, which traded bytes for `vfwcvt` instructions and lost.

The row-block tail needs its own helper because `rvv_simd_gemm_dispatch_tail` sweeps all
of `jj` itself; `rvv_simd_gemm_one_jj` covers the rows 1..GEMM_RM-1 of a single slice.

Gated by `GGML_FA_GEMM_JJ_OUTER=1` and applied only to the two attention GEMM calls, so
the default path is byte-for-byte the old one. Usage: fa_gemm_jj_outer.py [--revert]
"""
import sys

HDR = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/simd-gemm.h"
OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

ANCHOR = """// C[M x N] = A[M x K] * B[K x N], for a C whose previous contents do not matter.
static void simd_gemm_nc(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    simd_gemm_impl<true>(C, A, B, M, K, N);
}
"""

ADD = """// FA_GEMM_JJ_OUTER_BEGIN (see fa_gemm_jj_outer.py)
// Covers the 1..GEMM_RM-1 leftover rows of a single N slice, where
// rvv_simd_gemm_dispatch_tail would sweep every slice.
template <int RM, bool CLEAR>
static inline void rvv_simd_gemm_one_jj(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, int64_t jj, int vl, int rows)
{
    if constexpr (RM > 0) {
        if (rows == RM) {
            rvv_simd_gemm_ukernel<RM, CLEAR>(C + jj, A, B + jj, K, N, (size_t) vl);
        } else {
            rvv_simd_gemm_one_jj<RM - 1, CLEAR>(C, A, B, K, N, jj, vl, rows);
        }
    }
}

// Same product as simd_gemm_impl, with the N-block loop outside the row-block loop so
// the B slice for a given jj is reused by every row block while it is still in L1.
// The two loops cover independent output blocks, so the result is bit-identical.
template <bool CLEAR>
static void simd_gemm_impl_jj_outer(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    const int KN = (int)__riscv_vlenb();

    for (int64_t jj = 0; jj < N; jj += KN) {
        const int vl = (int) (N - jj < KN ? N - jj : KN);

        int64_t ii = 0;
        for (; ii + GEMM_RM <= M; ii += GEMM_RM) {
            rvv_simd_gemm_ukernel<GEMM_RM, CLEAR>(C + ii * N + jj, A + ii * K, B + jj, K, N, (size_t) vl);
        }

        const int remaining = (int) (M - ii);
        if (remaining > 0) {
            rvv_simd_gemm_one_jj<GEMM_RM - 1, CLEAR>(C + ii * N, A + ii * K, B, K, N, jj, vl, remaining);
        }
    }
}

static bool fa_gemm_jj_outer(void) {
    static const bool on = [] {
        const char * s = getenv("GGML_FA_GEMM_JJ_OUTER");
        return s != nullptr && atoi(s) != 0;
    }();
    return on;
}

// C[M x N] = A[M x K] * B[K x N], previous C discarded.
static void simd_gemm_nc_fa(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    if (fa_gemm_jj_outer()) {
        simd_gemm_impl_jj_outer<true>(C, A, B, M, K, N);
    } else {
        simd_gemm_impl<true>(C, A, B, M, K, N);
    }
}

// C[M x N] += A[M x K] * B[K x N].
static void simd_gemm_fa(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    if (fa_gemm_jj_outer()) {
        simd_gemm_impl_jj_outer<false>(C, A, B, M, K, N);
    } else {
        simd_gemm_impl<false>(C, A, B, M, K, N);
    }
}
// FA_GEMM_JJ_OUTER_END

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
NEW_QK = "            simd_gemm_nc_fa(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);"

OLD_PV = "            simd_gemm(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);"
NEW_PV = "            simd_gemm_fa(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);"


def main():
    hdr = open(HDR).read()
    ops = open(OPS).read()

    if "--revert" in sys.argv:
        if "FA_GEMM_JJ_OUTER_BEGIN" in hdr:
            start = hdr.index("// FA_GEMM_JJ_OUTER_BEGIN")
            end = hdr.index("// FA_GEMM_JJ_OUTER_END\n") + len("// FA_GEMM_JJ_OUTER_END\n\n")
            hdr = hdr[:start] + hdr[end:]
            open(HDR, "w").write(hdr)
        ops = ops.replace(NEW_QK, OLD_QK).replace(NEW_PV, OLD_PV)
        open(OPS, "w").write(ops)
        print("jj-outer removed")
        return 0

    if "FA_GEMM_JJ_OUTER_BEGIN" in hdr:
        print("already applied")
        return 0
    if hdr.count(ANCHOR) != 1:
        print("hdr anchor count %d" % hdr.count(ANCHOR))
        return 1
    if ops.count(OLD_QK) != 1 or ops.count(OLD_PV) != 1:
        print("ops anchor counts %d / %d" % (ops.count(OLD_QK), ops.count(OLD_PV)))
        return 1

    hdr = hdr.replace(ANCHOR, ADD, 1)
    if "#include <cstdlib>" not in hdr:
        hdr = hdr.replace('#include "simd-mappings.h"\n',
                          '#include "simd-mappings.h"\n\n#include <cstdlib>\n', 1)
    ops = ops.replace(OLD_QK, NEW_QK).replace(OLD_PV, NEW_PV)
    open(HDR, "w").write(hdr)
    open(OPS, "w").write(ops)
    print("jj-outer applied")
    return 0


sys.exit(main())
