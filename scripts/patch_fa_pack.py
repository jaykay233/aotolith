#!/usr/bin/env python3
"""Vectorise the mask and V packing loops inside tiled flash attention.

Cycle accounting at 4k context (20 FA calls, summed over 8 threads) puts the
tiled path at 370 thread-seconds, of which only 129 s is the two `simd_gemm`
calls. Those run at 5.7 and 11 MAC/cycle, so there is nothing to win there. The
rest is packing written as scalar fp16 -> fp32 loops:

    mask conversion   99.7 s (26.9%)   118 us/tile   29 ns/element
    K transpose       95.1 s (25.7%)   113 us/tile   28 ns/element
    softmax           22.8 s  (6.2%)
    V pack            24.0 s  (6.5%)    28 us/tile    7 ns/element

Two replacements, both pure conversions and therefore bit-exact by construction:

  fa_mask_tile        scans the F16 tile for any entry that is not -inf with a
                      vector compare first, and only widens, scales and stores
                      when the tile is used. Measured 99.7 -> 15.9 s (6.3x).
  fa_f16_to_f32_row   widening copy for one V row.

The K transpose is deliberately left alone. It looks like the same kind of
scalar conversion, but the destination is strided by KV_TILE_SZ*4 = 256 bytes,
so a widening vector store with `vsse32` serialises one store per lane and lands
on a different cache line each time. Measured 95.1 -> 125.1 s, 1.3x slower than
the scalar loop. See FINDINGS_V47.md section 22.

Usage: patch_fa_pack.py [--revert]
"""
import sys

OPS = "/home/bianbu/workspace/llama.cpp-omni/ggml/src/ggml-cpu/ops.cpp"

DECL_ANCHOR = "static void ggml_compute_forward_flash_attn_ext_tiled(\n"

DECL_NEW = """#if defined(GGML_USE_CPU_RISCV64_SPACEMIT) && defined(__riscv_v_intrinsic)
namespace spacemit_kernels::rvv {
// Tiled flash attention packing helpers (see FINDINGS_V47.md section 22).
// Both only convert and copy, so their output is bit-identical to the scalar
// loops they replace.
bool fa_mask_tile(const uint16_t * mask_row0, int64_t row_stride_bytes, int64_t col_offset,
                  int tile_rows, int kv_tile, int kv_tile_sz, float slope, float * dst);
void fa_f16_to_f32_row(const uint16_t * src, int64_t n, float * dst);
}
#endif

static void ggml_compute_forward_flash_attn_ext_tiled(
"""

MASK_ANCHOR = """            // skip the tile entirely if all the masks are -inf
            if (mask) {
                bool can_skip = true;
                for (int tq = 0; tq < tile_rows; tq++) {
                    const ggml_fp16_t * mp_row = (const ggml_fp16_t *)((const char *) mask->data + (iq1 + tq)*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3]);
                    for (int tk = 0; tk < kv_tile; tk++) {
                        mask32[tq * KV_TILE_SZ + tk] = slope * GGML_CPU_FP16_TO_FP32(mp_row[ic + tk]);
                        if (mask32[tq * KV_TILE_SZ + tk] != -INFINITY) {
                            can_skip = false;
                        }
                    }
                    // Pad remaining mask entries with -inf
                    for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                        mask32[tq * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }

                if (can_skip) {
                    continue;
                }
            }
"""

MASK_NEW = """            // skip the tile entirely if all the masks are -inf
            if (mask) {
                const char * mrow0 = (const char *) mask->data + iq1*mask->nb[1] + (iq2%mask->ne[2])*mask->nb[2] + (iq3%mask->ne[3])*mask->nb[3];

                bool can_skip = true;
#if defined(GGML_USE_CPU_RISCV64_SPACEMIT) && defined(__riscv_v_intrinsic)
                can_skip = spacemit_kernels::rvv::fa_mask_tile(
                        (const uint16_t *) mrow0, (int64_t) mask->nb[1], ic,
                        tile_rows, kv_tile, KV_TILE_SZ, slope, mask32);
#else
                for (int tq = 0; tq < tile_rows; tq++) {
                    const ggml_fp16_t * mp_row = (const ggml_fp16_t *)(mrow0 + tq*mask->nb[1]);
                    for (int tk = 0; tk < kv_tile; tk++) {
                        mask32[tq * KV_TILE_SZ + tk] = slope * GGML_CPU_FP16_TO_FP32(mp_row[ic + tk]);
                        if (mask32[tq * KV_TILE_SZ + tk] != -INFINITY) {
                            can_skip = false;
                        }
                    }
                    // Pad remaining mask entries with -inf
                    for (int tk = kv_tile; tk < KV_TILE_SZ; tk++) {
                        mask32[tq * KV_TILE_SZ + tk] = -INFINITY;
                    }
                }
#endif

                if (can_skip) {
                    continue;
                }
            }
"""

VREPACK_ANCHOR = """                    ggml_fp16_to_fp32_row((const ggml_fp16_t *)v_data, V32 + tk * DV, DV);
"""

VREPACK_NEW = """#if defined(GGML_USE_CPU_RISCV64_SPACEMIT) && defined(__riscv_v_intrinsic)
                    spacemit_kernels::rvv::fa_f16_to_f32_row((const uint16_t *) v_data, DV, V32 + tk * DV);
#else
                    ggml_fp16_to_fp32_row((const ggml_fp16_t *)v_data, V32 + tk * DV, DV);
#endif
"""


def main():
    src = open(OPS).read()

    if "--revert" in sys.argv:
        changed = False
        for new, old in ((DECL_NEW, DECL_ANCHOR), (MASK_NEW, MASK_ANCHOR),
                         (VREPACK_NEW, VREPACK_ANCHOR)):
            if new in src:
                src = src.replace(new, old, 1)
                changed = True
        open(OPS, "w").write(src)
        print("reverted" if changed else "no fast path")
        return 0

    if MASK_NEW in src:
        print("already applied")
        return 0
    for name, anchor in (("decl", DECL_ANCHOR), ("mask", MASK_ANCHOR),
                         ("vrepack", VREPACK_ANCHOR)):
        if src.count(anchor) != 1:
            print("%s anchor count %d" % (name, src.count(anchor)))
            return 1

    src = src.replace(DECL_ANCHOR, DECL_NEW, 1)
    src = src.replace(MASK_ANCHOR, MASK_NEW, 1)
    src = src.replace(VREPACK_ANCHOR, VREPACK_NEW, 1)
    open(OPS, "w").write(src)
    print("fa packing kernels wired")
    return 0


sys.exit(main())
