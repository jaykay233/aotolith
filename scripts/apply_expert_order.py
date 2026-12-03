#!/usr/bin/env python3
"""Re-order the experts inside each LES layer file, and the router with them.

Why both sides move
-------------------
`readv_span` computes a layer file offset as `base + expert * stride`, using the
router's expert id directly.  There is no id->slot table to edit.  So instead of
teaching the engine a remap, permute the two things that define an expert:

  * the expert's weight block inside `layer_XXX.bin`
  * the expert's row of `blk.N.ffn_gate_inp.weight`

Slot `s` then holds the weights that used to live at `perm[s]`, and the router's
logit for slot `s` is the old logit of `perm[s]`.  Selection therefore resolves
to the same actual expert weights, and the model is bit-for-bit equivalent.

What it buys
------------
`accumulate_runs` merges consecutive expert ids into one `preadv`.  With hot
co-requested experts adjacent, avg_run rises and the syscall count falls, at
identical byte volume.  See scripts/derive_expert_order.py for the objective.

Usage
-----
    apply_expert_order.py --experts experts-q4-real --core les-core-real.gguf \\
                          --order expert_order.bin [--revert] [--dry-run]
"""
import argparse
import os
import struct
import sys

import numpy as np

MAGIC = 0x48505845  # "EXPO"
QK4_0 = 32
EXPERT_STRIDE = 1769472  # 3 x 589824 B families, IME2 q4_0 32x256
ALIGN = 32


def read_order(path):
    with open(path, "rb") as f:
        magic, nl, ne = struct.unpack("<iii", f.read(12))
        if magic != MAGIC:
            raise SystemExit(f"{path}: bad magic {magic:#x}")
        perm = np.frombuffer(f.read(), dtype=np.int16).reshape(nl, ne)
    return perm


def tensor_offsets(core_path):
    """-> (data_start, {layer: absolute offset of ffn_gate_inp.weight})"""
    f = open(core_path, "rb")
    if f.read(4) != b"GGUF":
        raise SystemExit("not a GGUF file")
    ver, = struct.unpack("<I", f.read(4))
    nt, nkv = struct.unpack("<QQ", f.read(16))
    scalars = {1: (4, "<I"), 2: (1, "b"), 3: (2, "<H"), 4: (4, "<I"), 5: (4, "<i"),
               6: (4, "<f"), 7: (1, "?"), 10: (8, "<Q"), 11: (8, "<q"), 12: (8, "<d")}

    def rstr():
        n, = struct.unpack("<Q", f.read(8))
        return f.read(n)

    def rval(t):
        if t in scalars:
            s, fm = scalars[t]
            return struct.unpack(fm, f.read(s))[0]
        if t == 8:
            return rstr()
        if t == 9:
            at, = struct.unpack("<I", f.read(4))
            c, = struct.unpack("<Q", f.read(8))
            return [rval(at) for _ in range(c)]
        raise ValueError(t)

    alignment = ALIGN
    for _ in range(nkv):
        k = rstr().decode()
        t, = struct.unpack("<I", f.read(4))
        v = rval(t)
        if k == "general.alignment":
            alignment = int(v)

    gate = {}
    for _ in range(nt):
        nm = rstr().decode()
        nd, = struct.unpack("<I", f.read(4))
        ne = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        tt, = struct.unpack("<I", f.read(4))
        off, = struct.unpack("<Q", f.read(8))
        if nm.endswith("ffn_gate_inp.weight"):
            layer = int(nm.split(".")[1])
            gate[layer] = (off, ne, tt)
    header_end = f.tell()
    f.close()
    data_start = ((header_end + alignment - 1) // alignment) * alignment
    return data_start, gate


def permute_expert_file(path, perm, stride, dry):
    size = os.path.getsize(path)
    if size != len(perm) * stride:
        raise SystemExit(f"{path}: size {size} != {len(perm)} x {stride}")
    if dry:
        return
    with open(path, "rb") as f:
        buf = f.read()
    out = bytearray(len(buf))
    for slot in range(len(perm)):
        src = int(perm[slot])
        out[slot * stride:(slot + 1) * stride] = buf[src * stride:(src + 1) * stride]
    tmp = path + ".reorder"
    with open(tmp, "wb") as f:
        f.write(out)
    os.replace(tmp, path)


def permute_gate(fh, base_off, perm, ne, dry):
    """ffn_gate_inp.weight is F32 (ne0=hidden, ne1=experts): one contiguous row per expert."""
    if len(ne) < 2:
        raise SystemExit("gate tensor is not 2-D")
    row_bytes = int(ne[0]) * 4
    n_exp = int(ne[1])
    if n_exp != len(perm):
        raise SystemExit(f"gate has {n_exp} experts, order has {len(perm)}")
    if dry:
        return
    fh.seek(base_off)
    buf = fh.read(row_bytes * n_exp)
    if len(buf) != row_bytes * n_exp:
        raise SystemExit("short read on gate tensor")
    out = bytearray(len(buf))
    for slot in range(n_exp):
        src = int(perm[slot])
        out[slot * row_bytes:(slot + 1) * row_bytes] = buf[src * row_bytes:(src + 1) * row_bytes]
    fh.seek(base_off)
    fh.write(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", required=True)
    ap.add_argument("--core", required=True)
    ap.add_argument("--order", required=True)
    ap.add_argument("--revert", action="store_true", help="apply the inverse permutation")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    perm = read_order(args.order)
    if args.revert:
        perm = np.argsort(perm, axis=1).astype(np.int16)
    n_layers, n_expert = perm.shape

    data_start, gate = tensor_offsets(args.core)
    missing = [l for l in range(n_layers) if l not in gate]
    if missing:
        raise SystemExit(f"no ffn_gate_inp.weight for layers {missing[:5]}")
    print(f"core data_start={data_start} gate layers={len(gate)} "
          f"perm={n_layers}x{n_expert} revert={args.revert} dry={args.dry_run}")

    for layer in range(n_layers):
        p = os.path.join(args.experts, f"layer_{layer:03d}.bin")
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
        permute_expert_file(p, perm[layer], EXPERT_STRIDE, args.dry_run)
        off, ne, tt = gate[layer]
        if tt != 0:
            raise SystemExit(f"layer {layer}: gate type {tt} is not F32")
        permute_gate(open(args.core, "r+b"), data_start + off, perm[layer], ne, args.dry_run)
        if layer % 10 == 0 or layer == n_layers - 1:
            print(f"  layer {layer:2d} done")

    print("ok")


if __name__ == "__main__":
    main()
