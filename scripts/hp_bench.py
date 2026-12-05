"""Measure the hp m1 kernel's own roofline, without a model.

Section 44 attributed `MUL_MAT_ID`'s 125.6 GMAC/s (against 338 GMAC/s peak) to B weights
being re-streamed from L2 at 63 GB/s, and projected that batching four rows - which divides
that traffic by four - brings the op towards 17 s. An earlier experiment (reusing B panels
inside the op) found the opposite: restructuring to reuse B gained nothing. The two cannot
both be right, and the disagreement decides whether a four-row kernel is worth building,
so this measures the kernel itself.

`gemm_kernel_i8i4_hp_m1` runs on synthetic A and B at two shapes:

  1. `count_n = 32`, `k_blks = 8` - one N32 tile, B is 36 KB and fits L1.
  2. `count_n = 2048`, `k_blks = 8` - B is 2.36 MB and does not.

Both do the same MACs per A byte. A bandwidth bound kernel loses speed at shape 2; an issue
bound one does not. The ratio is the ceiling on any B-traffic saving, and shape 2's per-core
GMAC/s is what a batching change has to beat.

Single threaded on purpose: the op runs 8 threads on different experts, so per-core rate
times 8 is the aggregate, and per-core rate is also the rate one expert's B stream must be
served at.

The benchmark is triggered from the kernel itself rather than from a static initialiser.
The hp asm uses SpacemiT dot instructions that exist only on the cores that run it; at
library-load time the thread sits on a different core and the first such instruction is an
illegal instruction trap.

`SPACEMIT_HP_BENCH=1` runs it on the first kernel call and exits.

Usage: hp_bench.py [--revert]
"""
import sys

IMK = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime2_kernels.cpp"
IMH = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/ime_kernels.h"

HDR_ANCHOR = """size_t gemm_kernel_i8i4_hp(size_t          blk_len,
                           const uint8_t * quant_a_ptr,
                           const uint8_t * quant_b_data,
                           const uint8_t * quant_b_zp,
                           float *         c_ptr,
                           size_t          count_m,
                           size_t          count_n,
                           size_t          k_blks,
                           size_t          ldc);"""

HDR_ADD = HDR_ANCHOR + """

// HP_BENCH_BEGIN (see hp_bench.py)
void hp_m1_microbench();
// HP_BENCH_END"""

DISPATCH_ANCHOR = """    if (count_m >= 4) {
#if 0"""
DISPATCH_NEW = """    if (hp_bench_should_run()) {
        hp_m1_microbench();
    }
    if (count_m >= 4) {
#if 0"""

BENCH = r"""
// HP_BENCH_BEGIN (see hp_bench.py)
namespace {

// Payload bytes are read as signed nibbles either way, so any pattern is valid. The scale
// fields have to be finite fp16, so those are written by type.
struct hp_synth {
    std::vector<uint8_t> a;
    std::vector<uint8_t> b;

    static void put_f16(std::vector<uint8_t> & v, size_t off, _Float16 x) {
        memcpy(v.data() + off, &x, 2);
    }

    hp_synth(size_t a_blks, size_t n_tiles, size_t k_blks) {
        // A: 8 x (2 B fp16 scale + 32 B payload), then 8 x fp16 sums, then fp16 average
        a.assign(a_blks * 290, 0);
        for (size_t blk = 0; blk < a_blks; ++blk) {
            for (size_t sb = 0; sb < 8; ++sb) {
                const size_t sb_off = blk * 290 + sb * 34;
                put_f16(a, sb_off, (_Float16) 0.05f);
                for (size_t i = 0; i < 32; ++i) {
                    a[sb_off + 2 + i] = (uint8_t) ((blk * 7 + sb * 13 + i * 5) & 0xFF);
                }
                put_f16(a, blk * 290 + 272 + sb * 2, (_Float16) 0.25f);
            }
            put_f16(a, blk * 290 + 288, (_Float16) 0.01f);
        }

        // B: tile order is b + (ni / 32) * k_blks * 4608, then k_blks superblocks of
        // 8 x (64 B fp16 scales + 512 B payload)
        b.assign(n_tiles * k_blks * 8 * 576, 0);
        for (size_t ni = 0; ni < n_tiles; ++ni) {
            for (size_t ki = 0; ki < k_blks; ++ki) {
                const size_t tile_off = (ni * k_blks + ki) * 8 * 576;
                for (size_t sb = 0; sb < 8; ++sb) {
                    const size_t sb_off = tile_off + sb * 576;
                    for (size_t c = 0; c < 32; ++c) {
                        put_f16(b, sb_off + c * 2, (_Float16) 0.01f);
                    }
                    for (size_t i = 0; i < 512; ++i) {
                        b[sb_off + 64 + i] = (uint8_t) ((ni * 3 + ki * 11 + sb * 7 + i * 3) & 0xFF);
                    }
                }
            }
        }
    }
};

double hp_now() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

void hp_run_one(const char * label, size_t n_tiles, size_t k_blks, int iters) {
    hp_synth s(k_blks, n_tiles, k_blks);

    const size_t         count_n = n_tiles * 32;
    std::vector<float>   c(count_n);
    std::vector<uint8_t> a_copy(k_blks * 290);

    const double macs  = (double) count_n * (double) k_blks * 256.0;
    const double bytes = (double) s.b.size() + (double) a_copy.size();

    for (int i = 0; i < 3; ++i) {
        memcpy(a_copy.data(), s.a.data(), a_copy.size());
        if (gemm_kernel_i8i4_hp(256, a_copy.data(), s.b.data(), nullptr, c.data(), 1, count_n, k_blks, count_n) != 1) {
            fprintf(stderr, "HP_BENCH %s: unexpected rows handled\n", label);
            return;
        }
    }

    const double t0 = hp_now();
    for (int i = 0; i < iters; ++i) {
        memcpy(a_copy.data(), s.a.data(), a_copy.size());
        if (gemm_kernel_i8i4_hp(256, a_copy.data(), s.b.data(), nullptr, c.data(), 1, count_n, k_blks, count_n) != 1) {
            fprintf(stderr, "HP_BENCH %s: unexpected rows handled\n", label);
            return;
        }
    }
    const double dt = hp_now() - t0;

    fprintf(stderr, "HP_BENCH %-18s n=%4zu K=%5zu B=%6.2fMB %7.1f GMAC/s %6.1f GB/s %7.3f ms/call\n", label, count_n,
            k_blks * 256, (double) s.b.size() / 1e6, macs * iters / dt * 1e-9, bytes * iters / dt * 1e-9,
            dt / iters * 1e3);
}

// The four-row path: A is the 1160 B sub-block-interleaved layout, and `hp_m4` reads only
// row 0's scales, so the packed numbers are meaningless - this measures throughput only.
void hp_run_m4(const char * label, size_t n_tiles, size_t k_blks, int iters) {
    hp_synth s(k_blks, n_tiles, k_blks);

    std::vector<uint8_t> a4(k_blks * 1160, 0);
    for (size_t blk = 0; blk < k_blks; ++blk) {
        for (size_t sb = 0; sb < 8; ++sb) {
            const size_t sb_off = blk * 1160 + sb * 136;
            for (size_t r = 0; r < 4; ++r) {
                hp_synth::put_f16(a4, sb_off + r * 2, (_Float16) 0.05f);
            }
            for (size_t i = 0; i < 128; ++i) {
                a4[sb_off + 8 + i] = (uint8_t) ((blk * 7 + sb * 13 + i * 5) & 0xFF);
            }
        }
        for (size_t r = 0; r < 4; ++r) {
            for (size_t k = 0; k < 8; ++k) {
                hp_synth::put_f16(a4, blk * 1160 + 1088 + r * 16 + k * 2, (_Float16) 0.25f);
            }
            hp_synth::put_f16(a4, blk * 1160 + 1152 + r * 2, (_Float16) 0.01f);
        }
    }

    const size_t count_n = n_tiles * 32;
    std::vector<float> c(4 * count_n);

    const double macs  = 4.0 * (double) count_n * (double) k_blks * 256.0;
    const double bytes = (double) s.b.size() + (double) a4.size();

    for (int i = 0; i < 3; ++i) {
        gemm_kernel_i8i4_hp(256, a4.data(), s.b.data(), nullptr, c.data(), 4, count_n, k_blks, count_n);
    }

    const double t0 = hp_now();
    for (int i = 0; i < iters; ++i) {
        gemm_kernel_i8i4_hp(256, a4.data(), s.b.data(), nullptr, c.data(), 4, count_n, k_blks, count_n);
    }
    const double dt = hp_now() - t0;

    fprintf(stderr, "HP_BENCH %-18s n=%4zu K=%5zu B=%6.2fMB %7.1f GMAC/s %6.1f GB/s %7.3f ms/call (4 rows)\n", label,
            count_n, k_blks * 256, (double) s.b.size() / 1e6, macs * iters / dt * 1e-9, bytes * iters / dt * 1e-9,
            dt / iters * 1e3);
}

bool hp_bench_ran = false;

}  // namespace

bool hp_bench_should_run() {
    static const bool enabled = [] {
        const char * s = getenv("SPACEMIT_HP_BENCH");
        return s != nullptr && atoi(s) != 0;
    }();
    if (!enabled || hp_bench_ran) {
        return false;
    }
    hp_bench_ran = true;
    return true;
}

void hp_m1_microbench() {
    fprintf(stderr, "HP_BENCH single thread, hp m1, blk_len=256\n");
    hp_run_one("L1-resident B", 1, 8, 2000);
    hp_run_one("L2-resident B", 64, 8, 200);
    hp_run_one("L2-resident B big", 256, 8, 60);
    hp_run_m4("4 rows m4", 64, 8, 200);
    hp_run_m4("4 rows m4 big", 256, 8, 60);
    fflush(stderr);
    _Exit(0);
}

// HP_BENCH_END
"""


def main():
    imk = open(IMK).read()
    imh = open(IMH).read()

    if "--revert" in sys.argv:
        if "HP_BENCH_BEGIN" in imk:
            imk = imk.replace(DISPATCH_NEW, DISPATCH_ANCHOR, 1)
            i = imk.index("\n// HP_BENCH_BEGIN")
            j = imk.index("// HP_BENCH_END\n") + len("// HP_BENCH_END\n")
            imk = imk[:i] + imk[j:]
            imk = imk.replace("#include <algorithm>\n#include <cstdlib>\n#include <time.h>\n#include <vector>\n",
                              "#include <algorithm>\n", 1)
            open(IMK, "w").write(imk)
        if "HP_BENCH_BEGIN" in imh:
            imh = imh.replace(HDR_ADD, HDR_ANCHOR, 1)
            open(IMH, "w").write(imh)
        print("bench removed")
        return 0

    if "HP_BENCH_BEGIN" in imk:
        print("already applied")
        return 0
    if imh.count(HDR_ANCHOR) != 1:
        print("header anchor %d" % imh.count(HDR_ANCHOR))
        return 1

    dispatch_at = imk.find("size_t gemm_kernel_i8i4_hp(size_t          blk_len,")
    if dispatch_at < 0:
        print("dispatch not found")
        return 1

    imh = imh.replace(HDR_ANCHOR, HDR_ADD, 1)
    imk = imk[:dispatch_at] + BENCH.strip("\n") + "\n\n" + imk[dispatch_at:]

    # The same opening appears in several kernels, so hook the one that follows the hp
    # dispatch rather than the first in the file.
    fn_at = imk.find("size_t gemm_kernel_i8i4_hp(size_t          blk_len,")
    hook_at = imk.find(DISPATCH_ANCHOR, fn_at)
    if fn_at < 0 or hook_at < 0:
        print("hook not found")
        return 1
    imk = imk[:hook_at] + DISPATCH_NEW + imk[hook_at + len(DISPATCH_ANCHOR):]

    if "#include <time.h>" not in imk:
        imk = imk.replace("#include <algorithm>\n",
                          "#include <algorithm>\n#include <cstdlib>\n#include <time.h>\n#include <vector>\n", 1)

    open(IMH, "w").write(imh)
    open(IMK, "w").write(imk)
    print("bench applied")
    return 0


sys.exit(main())
