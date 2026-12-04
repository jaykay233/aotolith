#!/usr/bin/env python3
"""Attribute tiled attention by doubling each component, in the kernel that runs.

The earlier attempts patched `spacemit_kernels::rvv::forward_flash_attn_ext_tiled`
in `spacemit/rvv_kernels.cpp`. That function is never called: the dispatch in
`GGML_OP_FLASH_ATTN_EXT` goes to `ggml_compute_forward_flash_attn_ext_tiled`, a
`static` function at `ggml/src/ggml-cpu/ops.cpp:8557`. Everything measured against
the rvv_kernels copy was measuring an unmodified binary, which is why doubling the
QK dot appeared to cost 0.55 s of a 77 s op.

Doubling rather than removing keeps control flow intact. `skip[tq]` is derived from
`tile_max == -INFINITY` after the mask is applied, so any ablation that changes what
reaches the softmax also changes which tiles are dropped and invalidates the number.

    GGML_FA_KPACK_X2  pack the K tile twice (writes, so idempotent)
    GGML_FA_QK_X2     run the QK GEMM twice (`simd_gemm_nc` zero-seeds, so idempotent)
    GGML_FA_PV_X2     run the PV GEMM twice (`simd_gemm` accumulates; doubles the
                      output but does not touch the skip decision)
    GGML_FA_SCALE_X2  apply the per-tile `scale` pass twice (KQ *= scale twice; the
                      values change but stay finite and keep their -inf pattern, so
                      the skip decision is unchanged)

Usage: fa_ops_ablate.py [--revert]
"""
import sys

SRC = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

EDITS = [
    # 0. flags
    ("""    int ith = params->ith;

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;""",
     """    int ith = params->ith;

    // Measurement-only component doubling; see fa_ops_ablate.py.
    static const bool fa_kpack_x2 = (getenv("GGML_FA_KPACK_X2") != nullptr);
    static const bool fa_qk_x2    = (getenv("GGML_FA_QK_X2")    != nullptr);
    static const bool fa_pv_x2    = (getenv("GGML_FA_PV_X2")    != nullptr);
    static const bool fa_scale_x2 = (getenv("GGML_FA_SCALE_X2") != nullptr);

    static constexpr int Q_TILE_SZ  = ggml_fa_tile_config::Q;"""),

    # 1. K pack
    ("""            for (int tk = 0; tk < kv_tile; tk++) {
                const char * k_data = (const char *)k->data + (ic + tk)*nbk1 + ik2*nbk2 + ik3*nbk3;
                if (kv_type == GGML_TYPE_F16) {""",
     """            for (int kp = 0; kp < (fa_kpack_x2 ? 2 : 1); ++kp)
            for (int tk = 0; tk < kv_tile; tk++) {
                const char * k_data = (const char *)k->data + (ic + tk)*nbk1 + ik2*nbk2 + ik3*nbk3;
                if (kv_type == GGML_TYPE_F16) {"""),

    # 2. QK GEMM
    ("""            simd_gemm_nc(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);""",
     """            for (int qp = 0; qp < (fa_qk_x2 ? 2 : 1); ++qp)
            simd_gemm_nc(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);"""),

    # 3. per-tile scale pass
    ("""            ggml_vec_scale_f32(Q_TILE_SZ * KV_TILE_SZ, KQ, scale);""",
     """            for (int sp = 0; sp < (fa_scale_x2 ? 2 : 1); ++sp)
            ggml_vec_scale_f32(Q_TILE_SZ * KV_TILE_SZ, KQ, scale);"""),

    # 4. PV GEMM
    ("""            simd_gemm(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);""",
     """            for (int pp = 0; pp < (fa_pv_x2 ? 2 : 1); ++pp)
            simd_gemm(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);"""),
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
        print("ops ablation removed")
        return 0

    if "GGML_FA_KPACK_X2" in src:
        print("already applied")
        return 0
    for old, new in EDITS:
        if src.count(old) != 1:
            print("anchor count %d for:\n%s" % (src.count(old), old[:70]))
            return 1
        src = src.replace(old, new, 1)
    open(SRC, "w").write(src)
    print("ops ablation applied")
    return 0


sys.exit(main())
