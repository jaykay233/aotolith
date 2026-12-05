"""Measure the QK and PV GEMMs at the exact flash-attention shapes.

The 10k section timers put attention at qk 120.5 s, pv 62.2 s, softmax 45.1 s, mask 26.2 s
out of 280.8 thread-seconds. Those two GEMMs do equal MACs at the attention shapes
(M=512, K=128, N=64 for QK; M=512, K=64, N=128 for PV), and their times differ by exactly
the ratio of their K iteration counts. That says the inner loop is the whole cost, but the
rate it implies is 0.24 MAC per cycle per thread, far below what a wide vector FMA should
reach, which is too low to accept unchecked.

Two possibilities needing different work:
  - the kernel really is that slow, and the fix is in simd_gemm / simd_gemm_nc;
  - the MAC model is wrong (fewer kv tiles visited than assumed), the kernel is fine, and
    the time goes somewhere the timers do not attribute.

Single threaded, so the number is per-thread and directly comparable with the section
timers. SPACEMIT_GEMM_BENCH=1 runs it on the first MoE GEMM call; a static initialiser
would run on a core that cannot execute the vector asm.

Usage: simd_gemm_bench.py [--revert]
"""
import sys

SG = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/simd-gemm.h"

FWD = """// SGBENCH_FWD_BEGIN (see simd_gemm_bench.py)
namespace sgbench {
void maybe_run();
}
// SGBENCH_FWD_END

// C[M x N] += A[M x K] * B[K x N]
static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    sgbench::maybe_run();
    simd_gemm_impl<false>(C, A, B, M, K, N);
}"""

ANCHOR = """// C[M x N] += A[M x K] * B[K x N]
static void simd_gemm(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    simd_gemm_impl<false>(C, A, B, M, K, N);
}"""

NC_ANCHOR = """// C[M x N] = A[M x K] * B[K x N], for a C whose previous contents do not matter.
static void simd_gemm_nc(
    float       * GGML_RESTRICT C,
    const float * GGML_RESTRICT A,
    const float * GGML_RESTRICT B,
    int M, int K, int N)
{
    simd_gemm_impl<true>(C, A, B, M, K, N);
}"""

BODY = NC_ANCHOR + r"""

// SGBENCH_BEGIN (see simd_gemm_bench.py)
namespace sgbench {

inline double now_s() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

template <bool NC>
void run_one(const char * label, int M, int K, int N, int iters) {
    std::vector<float> a((size_t) M * K, 0.0f), b((size_t) K * N, 0.0f), c((size_t) M * N, 0.0f);
    for (size_t i = 0; i < a.size(); ++i) a[i] = (float) ((int) (i % 17) - 8) * 1e-3f;
    for (size_t i = 0; i < b.size(); ++i) b[i] = (float) ((int) (i % 13) - 6) * 1e-3f;

    for (int i = 0; i < 3; ++i) {
        if (NC) simd_gemm_nc(c.data(), a.data(), b.data(), M, K, N);
        else    simd_gemm(c.data(), a.data(), b.data(), M, K, N);
    }

    const double t0 = now_s();
    for (int i = 0; i < iters; ++i) {
        if (NC) simd_gemm_nc(c.data(), a.data(), b.data(), M, K, N);
        else    simd_gemm(c.data(), a.data(), b.data(), M, K, N);
    }
    const double dt = now_s() - t0;

    const double macs = (double) M * (double) K * (double) N * (double) iters;
    fprintf(stderr, "GEMM_BENCH %-14s M=%4d K=%4d N=%4d %9.2f GMAC/s %8.3f ms/call vlenb=%d\n", label, M, K, N,
            macs / dt * 1e-9, dt / iters * 1e3, (int) __riscv_vlenb());
}

bool ran = false;

void maybe_run() {
    static const bool on = [] {
        const char * s = getenv("SPACEMIT_GEMM_BENCH");
        return s != nullptr && atoi(s) != 0;
    }();
    if (!on || ran) {
        return;
    }
    ran = true;

    fprintf(stderr, "GEMM_BENCH single thread, f32\n");
    run_one<true>("QK nc",           512, 128,   64, 20000);
    run_one<true>("QK nc bigN",      512, 128, 1024, 2000);
    run_one<false>("PV accum",       512,  64,  128, 20000);
    run_one<false>("PV accum bigN",  512,  64, 1024, 2000);
    run_one<true>("tail M=32",        32, 128,   64, 50000);
    fflush(stderr);
    _Exit(0);
}

}  // namespace sgbench
// SGBENCH_END"""

HDR_ANCHOR = '#include "ggml-impl.h"\n'


def main():
    src = open(SG).read()
    if "--revert" in sys.argv:
        if "SGBENCH_BEGIN" in src:
            i = src.index("// SGBENCH_BEGIN")
            j = src.index("// SGBENCH_END") + len("// SGBENCH_END")
            src = src[:i] + src[j:]
        src = src.replace(FWD, ANCHOR, 1)
        src = src.replace("// SGBENCH_HDR\n#include <cstdlib>\n#include <cstdio>\n#include <ctime>\n#include <vector>\n#include <unistd.h>\n", "", 1)
        open(SG, "w").write(src)
        print("gemm bench removed")
        return 0

    if "SGBENCH_BEGIN" in src:
        print("already applied")
        return 0
    if src.count(ANCHOR) != 1 or src.count(NC_ANCHOR) != 1:
        print("anchors %d %d" % (src.count(ANCHOR), src.count(NC_ANCHOR)))
        return 1

    src = ("// SGBENCH_HDR\n#include <cstdlib>\n#include <cstdio>\n#include <ctime>\n#include <vector>\n#include <unistd.h>\n"
           + src)
    src = src.replace(ANCHOR, FWD, 1)
    src = src.replace(NC_ANCHOR, BODY, 1)
    open(SG, "w").write(src)
    print("gemm bench applied")
    return 0


sys.exit(main())
