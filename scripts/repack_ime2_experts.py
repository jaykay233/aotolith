#!/usr/bin/env python3
"""Convert LES expert slice files from plain Q4_0 layout to SpacemiT IME2
q4_0 32x256 interleaved layout.

The transform is a pure permutation of bytes: 589824 bytes per expert-family
block in, 589824 bytes out. That keeps LES's expert_stride (1769472) and slot
geometry untouched; only the byte order inside each expert changes.

Mirrors ggml/src/ggml-cpu/spacemit/repack.cpp:
  repack_q4_0_to_q4_0_256_32_bl_ref() + make_block_q4_0x32()

Per expert-family tensor (ne0, ne1):
  nrow   = ne1              (ggml_nrows, ne2 == 1 here)
  nblocks = ne0 / 32
  src  [row][blk] of 18 bytes  (d:2 | qs:16)
  dst  for b in 0..nrow/32, for x in 0..nblocks/8:
         dst_tmp[i] = src[b*32+i][x*8+j]   for j in 0..7
         block_q4_0x32{d[32] (64B) | qs[32*16]}   where
           qs[i*16 + jj]      = qs_in[i][2jj]   & 0x0F | (qs_in[i][2jj+1] & 0x0F) << 4   (jj<8)
           qs[i*16 + 8 + jj]  = qs_in[i][2jj]  >> 4   | (qs_in[i][2jj+1] & 0xF0)          (jj<8)

Usage:
  repack_ime2_experts.py <layer_XXX.bin> [--verify] [--verify-only]
"""

import argparse
import os
import sys

import numpy as np

QK4_0 = 32
BLOCK_BYTES = 18          # ggml_half d + uint8 qs[16]
INTERLEAVE_ROWS = 32      # nrows_interleaved
INTERLEAVE_BLKS = 8       # blocks per block_q4_0x32x256
INTERLEAVED_BLK = 576     # sizeof(block_q4_0x32)

# (name, ne0, ne1, byte offset inside one expert stride)
FAMILIES = (
    ("gate", 2048, 512, 0),
    ("up",   2048, 512, 589824),
    ("down", 512,  2048, 1179648),
)
EXPERT_STRIDE = 1769472
N_EXPERTS = 256


def _layout(nrow: int, nblocks: int):
    """Return the (b, x, j, i) index arrays that map dst -> src row/block."""
    rows = np.arange(nrow).reshape(nrow // INTERLEAVE_ROWS, INTERLEAVE_ROWS)
    blks = np.arange(nblocks).reshape(nblocks // INTERLEAVE_BLKS, INTERLEAVE_BLKS)
    # src[b*32+i][x*8+j]  ->  axes (b, x, j, i)
    return rows, blks


def repack_family(buf: np.ndarray, ne0: int, ne1: int) -> np.ndarray:
    nblocks = ne0 // QK4_0
    nrow = ne1
    assert nblocks % INTERLEAVE_BLKS == 0, "ne0 must be a multiple of 256"
    assert nrow % INTERLEAVE_ROWS == 0, "ne1 must be a multiple of 32"
    assert buf.size == nrow * nblocks * BLOCK_BYTES

    src = buf.reshape(nrow // INTERLEAVE_ROWS, INTERLEAVE_ROWS,
                      nblocks // INTERLEAVE_BLKS, INTERLEAVE_BLKS, BLOCK_BYTES)
    src = src.transpose(0, 2, 3, 1, 4)          # (b, x, j, i, 18)

    d = src[..., 0:2]                            # (b, x, j, 32, 2)
    qs = src[..., 2:18]                          # (b, x, j, 32, 16)

    lo = qs[..., 0::2] & 0x0F                    # (b, x, j, 32, 8)
    hi = qs[..., 1::2] & 0x0F
    q_lo = (lo | (hi << 4)).astype(np.uint8)

    lo2 = (qs[..., 0::2] & 0xF0) >> 4
    hi2 = qs[..., 1::2] & 0xF0
    q_hi = (lo2 | hi2).astype(np.uint8)

    # qs rows are [q_lo(8) | q_hi(8)] per i, then d[32] comes first
    qs_out = np.concatenate([q_lo, q_hi], axis=-1).reshape(*d.shape[:-2], 512)
    d_out = d.reshape(*d.shape[:-2], 64)
    out = np.concatenate([d_out, qs_out], axis=-1)   # (b, x, j, 576)
    return np.ascontiguousarray(out).reshape(-1)


def repack_expert(expert: np.ndarray) -> np.ndarray:
    assert expert.size == EXPERT_STRIDE
    out = np.empty_like(expert)
    for _name, ne0, ne1, off in FAMILIES:
        n = ne0 * ne1 * BLOCK_BYTES // QK4_0
        out[off:off + n] = repack_family(expert[off:off + n], ne0, ne1)
    return out


def inverse_family(dst: np.ndarray, ne0: int, ne1: int) -> np.ndarray:
    """--verify only: invert repack_family to prove the permutation is bijective."""
    nblocks = ne0 // QK4_0
    nrow = ne1
    blk = dst.reshape(nrow // INTERLEAVE_ROWS, nblocks // INTERLEAVE_BLKS,
                      INTERLEAVE_BLKS, INTERLEAVED_BLK)

    d_out = blk[..., 0:64]                       # (b, x, j, 64)
    qs_out = blk[..., 64:576]                    # (b, x, j, 512)

    d = d_out.reshape(*d_out.shape[:-1], 32, 2)
    qs = qs_out.reshape(*qs_out.shape[:-1], 32, 16)
    q_lo = qs[..., 0:8]
    q_hi = qs[..., 8:16]

    qs_in = np.empty((*qs.shape[:-1], 16), dtype=np.uint8)
    qs_in[..., 0::2] = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4)
    qs_in[..., 1::2] = ((q_lo & 0xF0) << 4) | (q_hi & 0xF0)

    rec = np.concatenate([d, qs_in], axis=-1).reshape(*d_out.shape[:-1], 32, 18)
    rec = rec.transpose(0, 3, 1, 2, 4).reshape(nrow, nblocks, BLOCK_BYTES)
    return np.ascontiguousarray(rec).reshape(-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--experts", type=int, default=N_EXPERTS)
    args = ap.parse_args()

    size = os.path.getsize(args.path)
    expect = EXPERT_STRIDE * args.experts
    if size != expect:
        print(f"unexpected file size {size} != {expect}", file=sys.stderr)
        return 2

    data = np.memmap(args.path, dtype=np.uint8, mode="r+", shape=(size,)) if not args.verify_only \
        else np.memmap(args.path, dtype=np.uint8, mode="r", shape=(size,))

    if args.verify or args.verify_only:
        e0 = np.array(data[0:EXPERT_STRIDE])
        rp = repack_expert(e0)
        if rp.size != EXPERT_STRIDE:
            print(f"size changed {rp.size}", file=sys.stderr)
            return 1
        for name, ne0, ne1, off in FAMILIES:
            n = ne0 * ne1 * BLOCK_BYTES // QK4_0
            back = inverse_family(rp[off:off + n], ne0, ne1)
            if not np.array_equal(back, e0[off:off + n]):
                bad = int(np.count_nonzero(back != e0[off:off + n]))
                print(f"VERIFY FAILED in {name}: {bad} bytes differ", file=sys.stderr)
                return 1
        print("verify ok: bijective permutation, size preserved (589824 per family)")
        if args.verify_only:
            return 0

    for e in range(args.experts):
        lo = e * EXPERT_STRIDE
        hi = lo + EXPERT_STRIDE
        data[lo:hi] = repack_expert(np.array(data[lo:hi]))
        if e % 64 == 0:
            data.flush()
            print(f"  expert {e}/{args.experts}", flush=True)

    data.flush()
    print(f"done: {args.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
