#!/usr/bin/env python3
"""Cost attribution for the tiled attention repacks (throwaway measurement build).

The Q_TILE sweep (§32) says the K transpose cannot be a large share any more:
256 -> 512 halves both the transpose count and the K/V re-read traffic and only
took 2.5% off `FLASH_ATTN_EXT`. That inference decides whether inverting the loop
nest is worth doing, so this measures the share directly instead.

`GGML_FA_NO_KREPACK=1` runs the K transpose only on the first kv tile and reuses
that tile for the rest. The numbers fed to the softmax stay finite and same-shaped,
so softmax and the GEMMs keep their real cost; only the results are wrong, which is
fine for a timing build and is why this is not committed as an option.

`GGML_FA_NO_VREPACK=1` does the same for the V pack.

Usage: fa_repack_ablate.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp"

FLAGS_ANCHOR = """    int ith = params->ith;

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;"""

FLAGS = """    int ith = params->ith;

    // Measurement-only ablation switches; see fa_repack_ablate.py.
    static const bool fa_no_krepack = (getenv("GGML_FA_NO_KREPACK") != nullptr);
    static const bool fa_no_vrepack = (getenv("GGML_FA_NO_VREPACK") != nullptr);

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;"""

K_OLD = """            if (kv_type == GGML_TYPE_F16) {
                rvv_transposed_s16_mn_to_nm((int8_t *) K_f16, KV_TILE_SZ * sizeof(_Float16),
                                            (int8_t *) k->data + ic * nbk1 + ik2 * nbk2 + ik3 * nbk3, nbk1, kv_tile,
                                            DK);
"""
K_NEW = """            if (kv_type == GGML_TYPE_F16) {
                if (!fa_no_krepack || ic == 0) {
                    rvv_transposed_s16_mn_to_nm((int8_t *) K_f16, KV_TILE_SZ * sizeof(_Float16),
                                                (int8_t *) k->data + ic * nbk1 + ik2 * nbk2 + ik3 * nbk3, nbk1,
                                                kv_tile, DK);
                }
"""

V_OLD = """                const char * v_data = (const char *) v->data + ic * nbv1 + iv2 * nbv2 + iv3 * nbv3;
                memcpy2d(V_f16, DV * sizeof(_Float16), v_data, nbv1, kv_tile, DV * sizeof(_Float16));
"""
V_NEW = """                const char * v_data = (const char *) v->data + ic * nbv1 + iv2 * nbv2 + iv3 * nbv3;
                if (!fa_no_vrepack || ic == 0) {
                    memcpy2d(V_f16, DV * sizeof(_Float16), v_data, nbv1, kv_tile, DV * sizeof(_Float16));
                }
"""

EDITS = [(FLAGS_ANCHOR, FLAGS), (K_OLD, K_NEW), (V_OLD, V_NEW)]


def main():
    src = open(SRC).read()
    if "--revert" in sys.argv:
        for new, old in EDITS:
            if new not in src:
                print("missing anchor:\n%s" % new[:70])
                return 1
            src = src.replace(new, old, 1)
        open(SRC, "w").write(src)
        print("ablation removed")
        return 0

    if FLAGS in src:
        print("already applied")
        return 0
    for old, new in EDITS:
        if src.count(old) != 1:
            print("anchor count %d for:\n%s" % (src.count(old), old[:70]))
            return 1
        src = src.replace(old, new, 1)
    open(SRC, "w").write(src)
    print("ablation applied")
    return 0


sys.exit(main())
