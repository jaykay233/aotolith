#!/usr/bin/env python3
"""Re-add the attention section timers that §28 used, at the current Q_TILE.

§28.1 split `FLASH_ATTN_EXT` at 10k when `Q_TILE` was 64 and found `k_repack` at
34.1% of thread-seconds. §28.3 then raised `Q_TILE` to 256, which cuts the number
of times a K tile is transposed by 8511/256 / (8511/64) = 4, so the 34.1% share no
longer describes the current build. This reinstates the two timers that the
decision actually depends on - the K transpose and the QK dot loop - and leaves the
rest to be taken as the difference against the op total.

Guarded at runtime by `GGML_FA_SECTIONS=1` so the uninstrumented build is
unaffected: the timers are read but not accumulated when the variable is unset.

Usage: fa_sections.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp"

HELPER_ANCHOR = "namespace spacemit_kernels::rvv {\n"
HELPER = """namespace spacemit_kernels::rvv {

// Lightweight attention section timers. `rdcycle` is a single CSR read, so this
// costs a few cycles per section instead of the ~30 us a clock_gettime path cost
// here (which perturbed 10k prefill by 45 s). Enabled by GGML_FA_SECTIONS=1.
static unsigned long long ggml_fa_sec_cyc[2] = { 0, 0 };
static bool               ggml_fa_sec_on     = (getenv("GGML_FA_SECTIONS") != nullptr);

static inline unsigned long long ggml_fa_sec_cycles() {
    unsigned long long c;
    __asm__ volatile("rdcycle %0" : "=r"(c));
    return c;
}

static inline void ggml_fa_sec_add(int slot, unsigned long long t0) {
    if (ggml_fa_sec_on) {
        const unsigned long long dt = ggml_fa_sec_cycles() - t0;
        __atomic_fetch_add(&ggml_fa_sec_cyc[slot], dt, __ATOMIC_RELAXED);
    }
}

static void ggml_fa_sec_report() {
    const char * names[2] = { "k_repack", "qk_gemm" };
    const unsigned long long total = ggml_fa_sec_cyc[0] + ggml_fa_sec_cyc[1];
    if (total == 0) {
        return;
    }
    fprintf(stderr, "FA_SECTIONS (thread-s at 2.2 GHz, summed over threads)\\n");
    for (int i = 0; i < 2; ++i) {
        fprintf(stderr, "  FA_SEC %-10s %9.2f s\\n", names[i], (double) ggml_fa_sec_cyc[i] / 2.2e9);
    }
    fprintf(stderr, "  FA_SEC %-10s %9.2f s\\n", "k_repack+qk", (double) total / 2.2e9);
}

static int ggml_fa_sec_reg = (std::atexit(ggml_fa_sec_report), 0);

"""

# --- f16 branch: time the transpose, then start the QK clock -------------------
F16_REP_OLD = """                rvv_transposed_s16_mn_to_nm((int8_t *) K_f16, KV_TILE_SZ * sizeof(_Float16),
                                            (int8_t *) k->data + ic * nbk1 + ik2 * nbk2 + ik3 * nbk3, nbk1, kv_tile,
                                            DK);
"""
F16_REP_NEW = """                const unsigned long long fa_t_rep = ggml_fa_sec_cycles();
                rvv_transposed_s16_mn_to_nm((int8_t *) K_f16, KV_TILE_SZ * sizeof(_Float16),
                                            (int8_t *) k->data + ic * nbk1 + ik2 * nbk2 + ik3 * nbk3, nbk1, kv_tile,
                                            DK);
                ggml_fa_sec_add(0, fa_t_rep);
                const unsigned long long fa_t_qk = ggml_fa_sec_cycles();
"""

# --- f32 branch: same, around the scalar transpose ----------------------------
F32_REP_OLD = """                for (int tk = 0; tk < kv_tile; tk++) {
                    const char *  k_data = (const char *) k->data + (ic + tk) * nbk1 + ik2 * nbk2 + ik3 * nbk3;
                    float *       k_col  = K_f32 + tk;
                    const float * k_src  = (const float *) k_data;
                    for (int64_t dk = 0; dk < DK; ++dk) {
                        k_col[dk * KV_TILE_SZ] = k_src[dk];
                    }
                }
"""
F32_REP_NEW = """                const unsigned long long fa_t_rep = ggml_fa_sec_cycles();
                for (int tk = 0; tk < kv_tile; tk++) {
                    const char *  k_data = (const char *) k->data + (ic + tk) * nbk1 + ik2 * nbk2 + ik3 * nbk3;
                    float *       k_col  = K_f32 + tk;
                    const float * k_src  = (const float *) k_data;
                    for (int64_t dk = 0; dk < DK; ++dk) {
                        k_col[dk * KV_TILE_SZ] = k_src[dk];
                    }
                }
                ggml_fa_sec_add(0, fa_t_rep);
                const unsigned long long fa_t_qk = ggml_fa_sec_cycles();
"""

# --- QK loop ends (one per branch) -------------------------------------------
F16_QK_OLD = """                for (; tq < tile_rows; ++tq) {
                    rvv_qk_dot_tile_f16_x1(KQ + tq * KV_TILE_SZ, Q_f16 + tq * DK, K_f16, DK, kv_tile);
                }
"""
F16_QK_NEW = """                for (; tq < tile_rows; ++tq) {
                    rvv_qk_dot_tile_f16_x1(KQ + tq * KV_TILE_SZ, Q_f16 + tq * DK, K_f16, DK, kv_tile);
                }
                ggml_fa_sec_add(1, fa_t_qk);
"""

F32_QK_OLD = """                for (int tq = 0; tq < tile_rows; ++tq) {
                    rvv_qk_dot_tile(KQ + tq * KV_TILE_SZ, Q_f32 + tq * DK, K_f32, DK, KV_TILE_SZ, scale);
                }
"""
F32_QK_NEW = """                for (int tq = 0; tq < tile_rows; ++tq) {
                    rvv_qk_dot_tile(KQ + tq * KV_TILE_SZ, Q_f32 + tq * DK, K_f32, DK, KV_TILE_SZ, scale);
                }
                ggml_fa_sec_add(1, fa_t_qk);
"""

EDITS = [
    (F16_REP_OLD, F16_REP_NEW),
    (F32_REP_OLD, F32_REP_NEW),
    (F16_QK_OLD, F16_QK_NEW),
    (F32_QK_OLD, F32_QK_NEW),
]

HELPER_FIX = (HELPER_ANCHOR, HELPER)


def main():
    src = open(SRC).read()
    revert = "--revert" in sys.argv

    if revert:
        if HELPER not in src:
            print("helper missing")
            return 1
        src = src.replace(HELPER, HELPER_ANCHOR, 1)
        for new, old in EDITS:
            if new not in src:
                print("missing anchor:\n%s" % new[:70])
                return 1
            src = src.replace(new, old, 1)
        open(SRC, "w").write(src)
        print("fa sections removed")
        return 0

    if HELPER in src:
        print("already applied")
        return 0
    if src.count(HELPER_ANCHOR) != 1:
        print("helper anchor count %d" % src.count(HELPER_ANCHOR))
        return 1
    src = src.replace(HELPER_ANCHOR, HELPER, 1)

    for old, new in EDITS:
        if src.count(old) != 1:
            print("anchor count %d for:\n%s" % (src.count(old), old[:70]))
            return 1
        src = src.replace(old, new, 1)

    if "time.h" not in src and "ctime" not in src:
        src = src.replace("#include <cstdint>\n", "#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n#include <ctime>\n", 1)

    open(SRC, "w").write(src)
    print("fa sections applied")
    return 0


sys.exit(main())
