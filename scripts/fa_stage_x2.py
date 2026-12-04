#!/usr/bin/env python3
"""Attribute the rest of tiled attention by doubling each stage (measurement build).

The first attempt at this ablated stages by *removing* them, and two of the three
switches were invalid: `KQ` zeroed, or softmax skipped, both defeat the causal tile
skip, because `skip[tq]` is derived from `tile_max == -INFINITY` after the mask is
applied. `GGML_FA_NO_QK` therefore made attention slower (75.60 -> 93.22 s) by
running softmax and PV for fully-masked tiles that are normally dropped.

This version runs a stage twice instead. Every stage here is a pure function of its
inputs, so the second pass recomputes identical values: `QK` overwrites `KQ` from a
zeroed accumulator, and `VKQ32` is only accumulated, so control flow and the tile
skip are untouched. The delta against a same-batch baseline is then exactly one
pass of that stage.

    GGML_FA_QK_X2  run the QK dot block twice
    GGML_FA_PV_X2  run the PV accumulate block twice

Softmax is deliberately not switched: it mutates `S` and `M` in place, so doubling it
would change the result and the skip decision. It is taken as the residual instead
(`FA` minus QK, PV, both repacks from §33 and the Q pack).

Usage: fa_stage_x2.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp"

FLAGS_ANCHOR = """    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;"""

FLAGS = """    // Measurement-only stage doubling; see fa_stage_x2.py.
    static const bool fa_qk_x2 = (getenv("GGML_FA_QK_X2") != nullptr);
    static const bool fa_pv_x2 = (getenv("GGML_FA_PV_X2") != nullptr);

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;"""

# QK: wrap the f16 x4/x1 block in a two-iteration loop. Overwriting KQ from a zeroed
# accumulator makes the second pass produce identical values.
QK_OLD = """                int tq = 0;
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
QK_NEW = """                for (int qk_pass = 0; qk_pass < (fa_qk_x2 ? 2 : 1); ++qk_pass) {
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

# PV: VKQ32 is accumulated, so a second pass doubles the output but leaves control
# flow alone; the delta is one PV pass.
PV_OLD = """                int tq = 0;
                for (; tq + 3 < tile_rows; tq += 4) {
                    if (skip[tq + 0] || skip[tq + 1] || skip[tq + 2] || skip[tq + 3]) {
                        for (int i = 0; i < 4; ++i) {
                            if (!skip[tq + i]) {
                                rvv_pv_accumulate_f16_x1(VKQ32 + (tq + i) * DV, KQ + (tq + i) * KV_TILE_SZ, V_f16,
                                                         KV_TILE_SZ, DV);
                            }
                        }
                        continue;
                    }
"""
PV_NEW = """                int tq = 0;
                for (; tq + 3 < tile_rows; tq += 4) {
                    if (skip[tq + 0] || skip[tq + 1] || skip[tq + 2] || skip[tq + 3]) {
                        for (int i = 0; i < 4; ++i) {
                            if (!skip[tq + i]) {
                                rvv_pv_accumulate_f16_x1(VKQ32 + (tq + i) * DV, KQ + (tq + i) * KV_TILE_SZ, V_f16,
                                                         KV_TILE_SZ, DV);
                            }
                        }
                        continue;
                    }
"""

EDITS = [(FLAGS_ANCHOR, FLAGS), (QK_OLD, QK_NEW)]

# The PV double pass wraps the whole f16 branch body, which is simpler than editing
# each of the three call groups.
PV_BRANCH_OLD = """            if (kv_type == GGML_TYPE_F16) {
                const char * v_data = (const char *) v->data + ic * nbv1 + iv2 * nbv2 + iv3 * nbv3;
                memcpy2d(V_f16, DV * sizeof(_Float16), v_data, nbv1, kv_tile, DV * sizeof(_Float16));

                int tq = 0;"""
PV_BRANCH_NEW = """            if (kv_type == GGML_TYPE_F16) {
                const char * v_data = (const char *) v->data + ic * nbv1 + iv2 * nbv2 + iv3 * nbv3;
                memcpy2d(V_f16, DV * sizeof(_Float16), v_data, nbv1, kv_tile, DV * sizeof(_Float16));

                for (int pv_pass = 0; pv_pass < (fa_pv_x2 ? 2 : 1); ++pv_pass) {
                int tq = 0;"""

PV_TAIL_OLD = """                for (; tq < tile_rows; ++tq) {
                    if (!skip[tq]) {
                        rvv_pv_accumulate_f16_x1(VKQ32 + tq * DV, KQ + tq * KV_TILE_SZ, V_f16, KV_TILE_SZ, DV);
                    }
                }
            } else {"""
PV_TAIL_NEW = """                for (; tq < tile_rows; ++tq) {
                    if (!skip[tq]) {
                        rvv_pv_accumulate_f16_x1(VKQ32 + tq * DV, KQ + tq * KV_TILE_SZ, V_f16, KV_TILE_SZ, DV);
                    }
                }
                }
            } else {"""

EDITS += [(PV_BRANCH_OLD, PV_BRANCH_NEW), (PV_TAIL_OLD, PV_TAIL_NEW)]


def main():
    src = open(SRC).read()
    if "--revert" in sys.argv:
        for new, old in EDITS:
            if new not in src:
                print("missing anchor:\n%s" % new[:70])
                return 1
            src = src.replace(new, old, 1)
        open(SRC, "w").write(src)
        print("stage x2 removed")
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
    print("stage x2 applied")
    return 0


sys.exit(main())
