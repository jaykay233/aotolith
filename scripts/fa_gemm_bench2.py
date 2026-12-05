"""Compare the QK GEMM at N=64 against N=128 inside the process.

Section 51 falsified the width theory on PV, whose N is 256 and which is therefore
already full width. QK is the other case: N = DK = 64 against an f32 m4 group that is
`__riscv_vlenb()` = 128 lanes wide, so 64 of the 128 lanes it reserves are dead. Section
49 timed QK at 0.645 ms per tile, which for 149504 instructions is 9.5 cycles each, and
that is the number a half-width argument would explain.

PV cannot settle it because widening already-full-width work shows nothing. The only
clean question is whether doubling N at constant MAC halves the time, and the only place
that question can be asked at the right width is inside the process, where `csrr vlenb`
reads 128.

This registers the same GEMM four ways:

    N = 64,  twice      two calls, each  M=512 K=256 N=64
    N = 128, once       one call,        M=512 K=256 N=128
    N = 32,  4x         four calls,      M=512 K=256 N=32
    N = 256, once       one call,        M=512 K=256 N=256   (control, full width)

The first three do an identical number of MACs. If QK is half-width and the hardware
charges for the reserved lanes, N=128 takes close to the time of a single N=64 call, i.e.
half the pair. If it charges only for live lanes, all of them take the same total time and
there is nothing to win.

Runs at model load when GGML_FA_GEMM_BENCH=1, prints to stderr, exits.

Usage: fa_gemm_bench2.py [--revert]
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"
BAK = "/tmp/ops.cpp.gemmbench2"

ANCHOR = "static void ggml_compute_forward_flash_attn_ext_tiled(\n"

BENCH = r'''// FA_GEMM_BENCH_BEGIN (see scripts/fa_gemm_bench2.py)
static void ggml_fa_gemm_bench() {
    const int M = 512, K = 256;
    float * A = (float *) aligned_alloc(64, (size_t) M * (K + 256) * sizeof(float));
    float * B = (float *) aligned_alloc(64, (size_t) M * (K + 256) * sizeof(float));
    float * C = (float *) aligned_alloc(64, (size_t) M * 256 * sizeof(float));
    for (size_t i = 0; i < (size_t) M * (K + 256); i++) {
        A[i] = (float) (i % 17) * 0.01f;
        B[i] = (float) (i % 13) * 0.02f;
    }

    const int reps = 40;
    struct cfg_t { int n; int calls; const char * name; };
    cfg_t cfg[] = {
        {  64, 2, "N=64  x2" },
        { 128, 1, "N=128 x1" },
        {  32, 4, "N=32  x4" },
        { 256, 1, "N=256 x1" },
    };

    fprintf(stderr, "FA_GEMM_BENCH vlenb=%d e32m4=%d M=%d K=%d reps=%d\n",
            (int) __riscv_vlenb(), (int) __riscv_vsetvlmax_e32m4(), M, K, reps);
    for (int ci = 0; ci < 4; ci++) {
        const int n = cfg[ci].n, calls = cfg[ci].calls;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < calls; j++) simd_gemm_nc(C, A, B, M, K, n);
        }
        timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < reps; i++) {
            for (int j = 0; j < calls; j++) simd_gemm_nc(C, A, B, M, K, n);
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ms = ((double) (t1.tv_sec - t0.tv_sec) * 1e3 +
                     (double) (t1.tv_nsec - t0.tv_nsec) / 1e6) / reps;
        double macs = (double) M * K * 64 * n / 64;
        double per_call = ms / calls;
        fprintf(stderr, "  %s  %8.4f ms/call  %8.4f ms total  %7.3f GMAC/s\n",
                cfg[ci].name, per_call, ms, macs / (ms / 1e3) / 1e9);
    }
    fflush(stderr);
    free(A); free(B); free(C);
}
// FA_GEMM_BENCH_END

'''

CALL = """    // FA_GEMM_BENCH_CALL_BEGIN
    {
        static const bool on = getenv("GGML_FA_GEMM_BENCH") != nullptr;
        if (on) { ggml_fa_gemm_bench(); exit(0); }
    }
    // FA_GEMM_BENCH_CALL_END

"""


def main():
    src = open(OPS).read()
    if "--revert" in sys.argv:
        open(OPS, "w").write(open(BAK).read())
        print("restored from %s" % BAK)
        return 0

    with open(BAK, "w") as f:
        f.write(src)

    i = src.index(ANCHOR)
    src = src[:i] + BENCH + src[i:]
    j = src.index(ANCHOR) + len(BENCH) + len(ANCHOR)
    j = src.index("\n", j) + 1
    src = src[:j] + CALL + src[j:]
    open(OPS, "w").write(src)
    print("gemm bench applied")
    return 0


sys.exit(main())
