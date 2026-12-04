#!/usr/bin/env python3
"""Cost attribution for the rest of the tiled attention (throwaway measurement build).

After §33 measured both repacks at 8.8% of `FLASH_ATTN_EXT` combined, ~72 s of the
79 s is unaccounted for. This ablates the three remaining stages one at a time so the
next piece of work is chosen from a number instead of from §28.1's shares, which do
not reconcile with the op total.

`GGML_FA_NO_QK=1`      writes zeros into `KQ` instead of running the QK dot loop.
`GGML_FA_NO_SOFTMAX=1` skips the max/exp/renormalise block.
`GGML_FA_NO_PV=1`      skips the PV accumulate calls.

Every switch leaves the buffer contents finite and same-shaped, so the following
stages keep their real cost. The output is wrong, which is the point; this is a
timing build and must not be committed as an option.

Usage: fa_stage_ablate.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp"

FLAGS_ANCHOR = """    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;"""

FLAGS = """    // Measurement-only stage ablation; see fa_stage_ablate.py.
    static const bool fa_no_qk      = (getenv("GGML_FA_NO_QK") != nullptr);
    static const bool fa_no_softmax = (getenv("GGML_FA_NO_SOFTMAX") != nullptr);
    static const bool fa_no_pv      = (getenv("GGML_FA_NO_PV") != nullptr);

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;"""

# QK: guard both the x4 and x1 tails plus the f32 variant.
QK_F16_OLD = """                int tq = 0;
                for (; tq + 3 < tile_rows; tq += 4) {
                    rvv_qk_dot_tile_f16_x4(KQ + (tq + 0) * KV_TILE_SZ, KQ + (tq + 1) * KV_TILE_SZ,
                                           KQ + (tq + 2) * KV_TILE_SZ, KQ + (tq + 3) * KV_TILE_SZ,
                                           Q_f16 + (tq + 0) * DK, Q_f16 + (tq + 1) * DK, Q_f16 + (tq + 2) * DK,
                                           Q_f16 + (tq + 3) * DK, K_f16, DK, kv_tile);
                }
                for (; tq < tile_rows; ++tq) {
                    rvv_qk_dot_tile_f16_x1(KQ + tq * KV_TILE_SZ, Q_f16 + tq * DK, K_f16, DK, kv_tile);
                }
"""
QK_F16_NEW = """                if (fa_no_qk) {
                    rvv_zero_f32(KQ, tile_rows * KV_TILE_SZ);
                } else {
                    int tq = 0;
                    for (; tq + 3 < tile_rows; tq += 4) {
                        rvv_qk_dot_tile_f16_x4(KQ + (tq + 0) * KV_TILE_SZ, KQ + (tq + 1) * KV_TILE_SZ,
                                               KQ + (tq + 2) * KV_TILE_SZ, KQ + (tq + 3) * KV_TILE_SZ,
                                               Q_f16 + (tq + 0) * DK, Q_f16 + (tq + 1) * DK, Q_f16 + (tq + 2) * DK,
                                               Q_f16 + (tq + 3) * DK, K_f16, DK, kv_tile);
                    }
                    for (; tq < tile_rows; ++tq) {
                        rvv_qk_dot_tile_f16_x1(KQ + tq * KV_TILE_SZ, Q_f16 + tq * DK, K_f16, DK, kv_tile);
                    }
                }
"""

# Softmax / online-rescale block.
SM_OLD = """            for (int tq = 0; tq < tile_rows; tq++) {
                float * kq_row = KQ + tq * KV_TILE_SZ;

                const float tile_max = rvv_max_f32(kq_row, KV_TILE_SZ);

                if (tile_max == -INFINITY) {
                    skip[tq] = true;
                    continue;
                }
"""
SM_NEW = """            for (int tq = 0; tq < tile_rows && !fa_no_softmax; tq++) {
                float * kq_row = KQ + tq * KV_TILE_SZ;

                const float tile_max = rvv_max_f32(kq_row, KV_TILE_SZ);

                if (tile_max == -INFINITY) {
                    skip[tq] = true;
                    continue;
                }
"""

# PV: both the f16 and f32 variants.
PV_F16_OLD = """                int tq = 0;
                for (; tq + 3 < tile_rows; tq += 4) {
                    if (skip[tq + 0] || skip[tq + 1] || skip[tq + 2] || skip[tq + 3]) {"""
PV_F16_NEW = """                int tq = 0;
                for (; tq + 3 < tile_rows && !fa_no_pv; tq += 4) {
                    if (skip[tq + 0] || skip[tq + 1] || skip[tq + 2] || skip[tq + 3]) {"""

PV_F16_TAIL_OLD = """                for (; tq < tile_rows; ++tq) {
                    if (!skip[tq]) {
                        rvv_pv_accumulate_f16_x1(VKQ32 + tq * DV, KQ + tq * KV_TILE_SZ, V_f16, KV_TILE_SZ, DV);
                    }
                }
"""
PV_F16_TAIL_NEW = """                for (; tq < tile_rows && !fa_no_pv; ++tq) {
                    if (!skip[tq]) {
                        rvv_pv_accumulate_f16_x1(VKQ32 + tq * DV, KQ + tq * KV_TILE_SZ, V_f16, KV_TILE_SZ, DV);
                    }
                }
"""

EDITS = [
    (FLAGS_ANCHOR, FLAGS),
    (QK_F16_OLD, QK_F16_NEW),
    (SM_OLD, SM_NEW),
    (PV_F16_OLD, PV_F16_NEW),
    (PV_F16_TAIL_OLD, PV_F16_TAIL_NEW),
]


def main():
    src = open(SRC).read()
    if "--revert" in sys.argv:
        for new, old in EDITS:
            if new not in src:
                print("missing anchor:\n%s" % new[:70])
                return 1
            src = src.replace(new, old, 1)
        open(SRC, "w").write(src)
        print("stage ablation removed")
        return 0

    if FLAGS in src:
        print("already applied")
        return 0
    for old, new in EDITS:
        if src.count(old) != 1:
            print("anchor count %d for:\n%s" % (src.count(old), old[:70]))
            return 1
        src = src.replace(old, new, 1)
    if "#include <cstdlib>" not in src:
        src = src.replace("#include <cstdint>\n", "#include <cstdint>\n#include <cstdlib>\n", 1)

    open(SRC, "w").write(src)
    print("stage ablation applied")
    return 0


sys.exit(main())
