"""Run the tiled-attention GEMMs at the width their N actually needs.

The in-GEMM vlenb probe (scripts/vlenb_probe.py) settled section 50's contradiction and
produced the two shapes that matter:

    QK  simd_gemm_nc   M=512  K=256  N=64     (DK = 256)
    PV  simd_gemm      M=512  K=64   N=256    (DV = 256)

Inside the process vlenb = 128, i.e. VLEN = 1024, so an f32 m4 group holds 128 lanes and
`KN = __riscv_vlenb()` = 128. Two consequences:

  - PV's N=256 takes two m4 instructions where one m8 instruction would do;
  - QK's N=64 fills 64 of the 128 lanes it reserves, and cannot be widened without
    changing N, which is the KV-tile-pairing change and is separate.

This patch fixes the first. It is bit-exact by construction, not by an argument about
rounding: a GEMM has no cross-lane operation. Every lane holds one independent output
element and its accumulation order over kk is the sequence of vfmacc in the loop, so
which register group holds a lane, and how many lanes are live, cannot change any value.
Only the instruction count per column changes.

The m4 path keeps its RM, its KN and its operation order, so shapes that do not qualify
run exactly the code they ran before.

Usage: fa_gemm_wide.py [--revert]
"""
import sys

SG = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/simd-gemm.h"
BAK = "/tmp/simd-gemm.h.patched"

START = "// RM accumulators + 1 B vector = RM + 1 <= 8  =>  RM <= 7\n"
END = "    simd_gemm_impl<true>(C, A, B, M, K, N);\n}"

NEW = r'''// RM accumulators + 1 B vector = RM + 1 <= 8  =>  RM <= 7
// Microkernel: C[RM x vl] += A[RM x K] * B[K x N]
// CLEAR seeds the accumulators with zero instead of loading C, so a caller that
// knows C is being overwritten outright can skip zeroing it first. Same bit
// pattern as loading a cleared buffer.
//
// L selects the register group. A GEMM has no cross-lane operation: every lane
// holds one independent output element, and its accumulation order over kk is the
// sequence of vfmacc below. So the group width cannot change any result - it only
// decides how many columns of N one instruction retires. Two groups are needed
// because __riscv_vlenb(), which sizes the m4 group, is narrower than N in the hot
// shapes: flash attention's QK GEMM is N = 64 and its PV GEMM is N = 256.
struct rvv_f32m4 {
    using vf = vfloat32m4_t;
    // 7 accumulators + 1 B group = 8 groups of 4 registers = 32 registers exactly.
    static constexpr int rm = 7;
    static inline size_t vlmax() { return __riscv_vsetvlmax_e32m4(); }
    static inline vf     zero(size_t vl)                  { return __riscv_vfmv_v_f_f32m4(0.0f, vl); }
    static inline vf     load(const float * p, size_t vl)  { return __riscv_vle32_v_f32m4(p, vl); }
    static inline void   store(float * p, vf v, size_t vl) { __riscv_vse32_v_f32m4(p, v, vl); }
    static inline vf     fma(vf a, float s, vf b, size_t vl) { return __riscv_vfmacc_vf_f32m4(a, s, b, vl); }
};

struct rvv_f32m8 {
    using vf = vfloat32m8_t;
    // 7 accumulators would be 56 registers before the B vector. An m8 group is 8
    // registers and the file has 32, so RM has to come down: 2 accumulators plus
    // the B group is 24 registers, leaving 8 for the loop and the pointers.
    // Measured with RM=7 the group is spilled and PV is 9x slower.
    static constexpr int rm = 2;
    static inline size_t vlmax() { return __riscv_vsetvlmax_e32m8(); }
    static inline vf     zero(size_t vl)                  { return __riscv_vfmv_v_f_f32m8(0.0f, vl); }
    static inline vf     load(const float * p, size_t vl)  { return __riscv_vle32_v_f32m8(p, vl); }
    static inline void   store(float * p, vf v, size_t vl) { __riscv_vse32_v_f32m8(p, v, vl); }
    static inline vf     fma(vf a, float s, vf b, size_t vl) { return __riscv_vfmacc_vf_f32m8(a, s, b, vl); }
};

template <class L, int RM, bool CLEAR = false>
static inline void rvv_simd_gemm_ukernel(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int K, int N, size_t vl)
{
    static_assert(RM >= 1 && RM <= 7, "RM must be 1..7 for one B vector");

    using vf = typename L::vf;

    vf acc_0 = CLEAR ? L::zero(vl) : L::load(C + 0 * N, vl);
    vf acc_1, acc_2, acc_3, acc_4, acc_5, acc_6;
    if constexpr (RM > 1) acc_1 = CLEAR ? L::zero(vl) : L::load(C + 1 * N, vl);
    if constexpr (RM > 2) acc_2 = CLEAR ? L::zero(vl) : L::load(C + 2 * N, vl);
    if constexpr (RM > 3) acc_3 = CLEAR ? L::zero(vl) : L::load(C + 3 * N, vl);
    if constexpr (RM > 4) acc_4 = CLEAR ? L::zero(vl) : L::load(C + 4 * N, vl);
    if constexpr (RM > 5) acc_5 = CLEAR ? L::zero(vl) : L::load(C + 5 * N, vl);
    if constexpr (RM > 6) acc_6 = CLEAR ? L::zero(vl) : L::load(C + 6 * N, vl);

    for (int kk = 0; kk < K; kk++) {
        vf b_0 = L::load(B + kk * N, vl);

        acc_0 = L::fma(acc_0, A[0 * K + kk], b_0, vl);
        if constexpr (RM > 1) acc_1 = L::fma(acc_1, A[1 * K + kk], b_0, vl);
        if constexpr (RM > 2) acc_2 = L::fma(acc_2, A[2 * K + kk], b_0, vl);
        if constexpr (RM > 3) acc_3 = L::fma(acc_3, A[3 * K + kk], b_0, vl);
        if constexpr (RM > 4) acc_4 = L::fma(acc_4, A[4 * K + kk], b_0, vl);
        if constexpr (RM > 5) acc_5 = L::fma(acc_5, A[5 * K + kk], b_0, vl);
        if constexpr (RM > 6) acc_6 = L::fma(acc_6, A[6 * K + kk], b_0, vl);
    }

    L::store(C + 0 * N, acc_0, vl);
    if constexpr (RM > 1) L::store(C + 1 * N, acc_1, vl);
    if constexpr (RM > 2) L::store(C + 2 * N, acc_2, vl);
    if constexpr (RM > 3) L::store(C + 3 * N, acc_3, vl);
    if constexpr (RM > 4) L::store(C + 4 * N, acc_4, vl);
    if constexpr (RM > 5) L::store(C + 5 * N, acc_5, vl);
    if constexpr (RM > 6) L::store(C + 6 * N, acc_6, vl);
}

template <class L, int RM, bool CLEAR = false>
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
                rvv_simd_gemm_ukernel<L, RM, CLEAR>(C + jj, A, B + jj, K, N, KN);
            }
            if (jj < N) {
                rvv_simd_gemm_ukernel<L, RM, CLEAR>(C + jj, A, B + jj, K, N, N - jj);
            }
        } else {
            rvv_simd_gemm_dispatch_tail<L, RM - 1, CLEAR>(C, A, B, K, N, KN, remaining_rows);
        }
    }
}

static constexpr int GEMM_RM = 7;

// C[M x N] = A[M x K] * B[K x N], C fully overwritten (no pre-clear needed).
template <class L, bool CLEAR>
static void simd_gemm_lmul(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N, int KN)
{
    int64_t ii = 0;
    for (; ii + L::rm <= M; ii += L::rm) {
        int64_t jj = 0;
        for (; jj + KN <= N; jj += KN) {
            rvv_simd_gemm_ukernel<L, L::rm, CLEAR>(C + jj, A, B + jj, K, N, KN);
        }
        if (jj < N) {
            rvv_simd_gemm_ukernel<L, L::rm, CLEAR>(C + jj, A, B + jj, K, N, N - jj);
        }
        A += L::rm * K;
        C += L::rm * N;
    }

    int remaining_rows = M - ii;
    rvv_simd_gemm_dispatch_tail<L, L::rm - 1, CLEAR>(C, A, B, K, N, KN, remaining_rows);
}

// C[M x N] = A[M x K] * B[K x N], C fully overwritten (no pre-clear needed).
template <bool CLEAR>
static void simd_gemm_impl(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    const int KN8 = (int) __riscv_vsetvlmax_e32m8();
    const int KN4 = (int) __riscv_vlenb();

    // m8 retires twice the columns of m4 whenever N covers it, and the two are
    // bit-identical (see the note above rvv_f32m4), so take the wider group when
    // N is a multiple of it. Shapes that do not qualify run the m4 path unchanged.
    if (KN8 > KN4 && N > KN4 && (N % KN8) == 0) {
        simd_gemm_lmul<rvv_f32m8, CLEAR>(C, A, B, M, K, N, KN8);
        return;
    }
    simd_gemm_lmul<rvv_f32m4, CLEAR>(C, A, B, M, K, N, KN4);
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
}'''


def main():
    src = open(SG).read()

    if "--revert" in sys.argv:
        open(SG, "w").write(open(BAK).read())
        print("restored from %s" % BAK)
        return 0

    i = src.index(START)
    j = src.index(END) + len(END)

    # Keep the tree's current version so revert is exact rather than re-derived.
    with open(BAK, "w") as f:
        f.write(src)

    out = src[:i] + NEW + src[j:]
    open(SG, "w").write(out)
    print("m8 dispatch applied")
    return 0


sys.exit(main())
