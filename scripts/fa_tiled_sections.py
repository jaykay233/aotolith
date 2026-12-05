"""Attribute the tiled flash attention at the current Q_TILE by section.

`scripts/fa_sections.py` instruments the older scalar path (`rvv_qk_dot_tile`,
`rvv_transposed_s16_mn_to_nm`), which the current dispatch no longer reaches: prefill now
runs `ggml_compute_forward_flash_attn_ext_tiled` in `ops.cpp` with `simd_gemm_nc`. That
makes the 34.1% K-repack share recorded in §28.1 stale twice over - once because §28.3
raised Q_TILE, which cuts the repack count, and once because the code moved.

Section 47 measured attention at 4.1 GMAC/s, 1.2% of peak, while moving 1.2% of the MACs.
This breaks that op down so the next change is aimed at the part that costs, not at the
part that looks expensive. Seven timers, all `clock_gettime(CLOCK_MONOTONIC)`.

`rdcycle` is the obvious choice here and it does not work: it raises an illegal instruction
in user space on this kernel (mcounteren/scounteren do not enable CY), which was verified
with a two-line program as well as by the build dying the moment the timers were switched
on. `clock_gettime` is vDSO-backed and costs 45 ns a call, measured, so the roughly 380k
calls a 10k prefill makes add 17 ms to a 316 s run - a measurement that does not move what
it measures:

    0 mask     fa_mask_tile / scalar mask pack, including the all-masked tile test
    1 kpack    K tile transposed into K_f32
    2 qk       simd_gemm_nc, the QK^T product
    3 post     scale, -inf padding of a partial tile, softcap, mask add
    4 softmax  per-row max, rescale of the running state, exp-sum
    5 vpack    V tile widened to f32
    6 pv       simd_gemm, the P*V product

Accumulated into process-wide counters and printed from thread 0 at the end of each tiled
call, so the last line of output is the whole op. `GGML_FA_TILED_SECTIONS=1` enables it;
with the variable unset the timers are read but nothing is accumulated.

Times are summed across threads, so compare them against the op's reported thread-seconds,
not wall time.

Usage: fa_tiled_sections.py [--revert]
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

HELPER_ANCHOR = "static void ggml_compute_forward_flash_attn_ext_tiled(\n"

HELPER = """// FA_TILED_SEC_BEGIN (see fa_tiled_sections.py)
namespace {

const bool g_fa_tiled_sec_on = [] {
    const char * s = getenv("GGML_FA_TILED_SECTIONS");
    return s != nullptr && atoi(s) != 0;
}();

unsigned long long g_fa_tiled_sec[7] = { 0, 0, 0, 0, 0, 0, 0 };
unsigned long long g_fa_tiled_tiles = 0;

inline unsigned long long fa_tiled_cycles() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long) ts.tv_sec * 1000000000ull + (unsigned long long) ts.tv_nsec;
}

inline void fa_tiled_add(int slot, unsigned long long t0) {
    if (g_fa_tiled_sec_on) {
        __atomic_fetch_add(&g_fa_tiled_sec[slot], fa_tiled_cycles() - t0, __ATOMIC_RELAXED);
    }
}

const char * const g_fa_tiled_names[7] = { "mask", "kpack", "qk", "post", "softmax", "vpack", "pv" };

void fa_tiled_report(int ith) {
    if (!g_fa_tiled_sec_on || ith != 0) {
        return;
    }
    unsigned long long tot = 0;
    for (int i = 0; i < 7; ++i) {
        tot += g_fa_tiled_sec[i];
    }
    if (tot == 0) {
        return;
    }
    fprintf(stderr, "FA_TILED (seconds, summed over threads, cumulative) kv_tiles=%llu\\n", g_fa_tiled_tiles);
    for (int i = 0; i < 7; ++i) {
        fprintf(stderr, "  FA_T %-8s %9.3f s  %5.1f%%\\n", g_fa_tiled_names[i],
                (double) g_fa_tiled_sec[i] / 1e9, 100.0 * (double) g_fa_tiled_sec[i] / (double) tot);
    }
    fprintf(stderr, "  FA_T %-8s %9.3f s  %8.3f ms/tile\\n", "total", (double) tot / 1e9,
            g_fa_tiled_tiles ? (double) tot / 1e6 / (double) g_fa_tiled_tiles : 0.0);
}

}  // namespace
// FA_TILED_SEC_END

static void ggml_compute_forward_flash_attn_ext_tiled(
"""

# 0: mask
MASK_OLD = """                can_skip = spacemit_kernels::rvv::fa_mask_tile(
                        (const uint16_t *) mrow0, (int64_t) mask->nb[1], ic,
                        tile_rows, kv_tile, KV_TILE_SZ, slope, mask32);"""
MASK_NEW = """                const unsigned long long fa_c_mask = fa_tiled_cycles();
                can_skip = spacemit_kernels::rvv::fa_mask_tile(
                        (const uint16_t *) mrow0, (int64_t) mask->nb[1], ic,
                        tile_rows, kv_tile, KV_TILE_SZ, slope, mask32);
                fa_tiled_add(0, fa_c_mask); __atomic_fetch_add(&g_fa_tiled_tiles, 1, __ATOMIC_RELAXED);"""

# 1: kpack (f16 fast path; also clock the scalar fallback by covering the whole pack block)
KPACK_OLD = """            if (kv_type == GGML_TYPE_F16) {
                spacemit_kernels::rvv::fa_k_pack_transposed(
                        (const uint16_t *) ((const char *)k->data + ic*nbk1 + ik2*nbk2 + ik3*nbk3),
                        (int64_t) nbk1, kv_tile, DK, KV_TILE_SZ, K_f32);
            } else"""
KPACK_NEW = """            const unsigned long long fa_c_kpack = fa_tiled_cycles();
            if (kv_type == GGML_TYPE_F16) {
                spacemit_kernels::rvv::fa_k_pack_transposed(
                        (const uint16_t *) ((const char *)k->data + ic*nbk1 + ik2*nbk2 + ik3*nbk3),
                        (int64_t) nbk1, kv_tile, DK, KV_TILE_SZ, K_f32);
            } else"""
KPACK_END_OLD = """            // No clear: simd_gemm_nc seeds its accumulators at zero, which is the
            // same bits as loading a zeroed tile. See FA_DROP_KQ_CLEAR.
            simd_gemm_nc(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);
            ggml_vec_scale_f32(Q_TILE_SZ * KV_TILE_SZ, KQ, scale);"""
KPACK_END_NEW = """            fa_tiled_add(1, fa_c_kpack);

            // No clear: simd_gemm_nc seeds its accumulators at zero, which is the
            // same bits as loading a zeroed tile. See FA_DROP_KQ_CLEAR.
            const unsigned long long fa_c_qk = fa_tiled_cycles();
            simd_gemm_nc(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);
            fa_tiled_add(2, fa_c_qk);

            const unsigned long long fa_c_post = fa_tiled_cycles();
            ggml_vec_scale_f32(Q_TILE_SZ * KV_TILE_SZ, KQ, scale);"""

# 3/4: post ends where the per-row loop starts; softmax ends before V packing
POST_OLD = """            bool skip[Q_TILE_SZ] = {};

            for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                float * kq_row = KQ + tq * KV_TILE_SZ;"""
POST_NEW = """            fa_tiled_add(3, fa_c_post);
            const unsigned long long fa_c_sm = fa_tiled_cycles();

            bool skip[Q_TILE_SZ] = {};

            for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                float * kq_row = KQ + tq * KV_TILE_SZ;"""

SM_OLD = """            // V accumulation: VKQ32 += softmax(KQ) * V
            // Pack V tile to contiguous F32, zero-padded
            for (int tk = 0; tk < kv_tile; tk++) {"""
SM_NEW = """            fa_tiled_add(4, fa_c_sm);
            const unsigned long long fa_c_vpack = fa_tiled_cycles();

            // V accumulation: VKQ32 += softmax(KQ) * V
            // Pack V tile to contiguous F32, zero-padded
            for (int tk = 0; tk < kv_tile; tk++) {"""

VPACK_OLD = """            for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                if (skip[tq]) {
                    memset(KQ + tq * KV_TILE_SZ, 0, KV_TILE_SZ * sizeof(float));
                }
            }
            simd_gemm(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);"""
VPACK_NEW = """            for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                if (skip[tq]) {
                    memset(KQ + tq * KV_TILE_SZ, 0, KV_TILE_SZ * sizeof(float));
                }
            }
            fa_tiled_add(5, fa_c_vpack);

            const unsigned long long fa_c_pv = fa_tiled_cycles();
            simd_gemm(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);
            fa_tiled_add(6, fa_c_pv);"""

TAIL_OLD = """        ir += tile_rows;
    }
}

// Reduction function: combines partial results across KV chunks"""
TAIL_NEW = """        ir += tile_rows;
    }

    fa_tiled_report(ith);
}

// Reduction function: combines partial results across KV chunks"""

EDITS = [
    (MASK_OLD, MASK_NEW),
    (KPACK_OLD, KPACK_NEW),
    (KPACK_END_OLD, KPACK_END_NEW),
    (POST_OLD, POST_NEW),
    (SM_OLD, SM_NEW),
    (VPACK_OLD, VPACK_NEW),
    (TAIL_OLD, TAIL_NEW),
]


def main():
    src = open(OPS).read()
    if "--revert" in sys.argv:
        if "FA_TILED_SEC_BEGIN" in src:
            i = src.index("// FA_TILED_SEC_BEGIN")
            j = src.index("// FA_TILED_SEC_END\n\n") + len("// FA_TILED_SEC_END\n\n")
            src = src[:i] + src[j:]
            src = src.replace("static void ggml_compute_forward_flash_attn_ext_tiled(\n",
                              HELPER_ANCHOR, 1)
        for new, old in reversed(EDITS):
            if new not in src:
                print("revert anchor missing:\n%s" % new[:60])
                return 1
            src = src.replace(new, old, 1)
        open(OPS, "w").write(src)
        print("fa tiled sections removed")
        return 0

    if "FA_TILED_SEC_BEGIN" in src:
        print("already applied")
        return 0
    if src.count(HELPER_ANCHOR) != 1:
        print("helper anchor %d" % src.count(HELPER_ANCHOR))
        return 1
    for old, _ in EDITS:
        if src.count(old) != 1:
            print("anchor count %d for:\n%s" % (src.count(old), old[:70]))
            return 1

    src = src.replace(HELPER_ANCHOR, HELPER, 1)
    for old, new in EDITS:
        src = src.replace(old, new, 1)

    if "#include <ctime>" not in src:
        src = src.replace("#include <cmath>\n", "#include <cmath>\n#include <cstdlib>\n#include <ctime>\n", 1)

    open(OPS, "w").write(src)
    print("fa tiled sections applied")
    return 0


sys.exit(main())
