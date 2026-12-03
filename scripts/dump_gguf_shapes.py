import struct, sys

path = sys.argv[1]
f = open(path, "rb")
assert f.read(4) == b"GGUF"
ver, = struct.unpack("<I", f.read(4))
nt, nkv = struct.unpack("<QQ", f.read(16))
T = {1: (4, "<I"), 2: (1, "b"), 3: (2, "<H"), 4: (4, "<I"), 5: (4, "<i"),
     6: (4, "<f"), 7: (1, "?"), 10: (8, "<Q"), 11: (8, "<q"), 12: (8, "<d")}


def rs():
    n, = struct.unpack("<Q", f.read(8))
    return f.read(n)


def rv(t):
    if t in T:
        s, fm = T[t]
        return struct.unpack(fm, f.read(s))[0]
    if t == 8:
        return rs()
    if t == 9:
        at, = struct.unpack("<I", f.read(4))
        c, = struct.unpack("<Q", f.read(8))
        return [rv(at) for _ in range(c)]
    raise ValueError(t)


meta = {}
for _ in range(nkv):
    k = rs().decode()
    t, = struct.unpack("<I", f.read(4))
    meta[k] = rv(t)

TN = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 12: "Q4_K", 14: "Q6_K"}

print("full_attention_interval:", meta.get("qwen35moe.full_attention_interval"))
print("recurrent_layers:", len(meta.get("qwen35moe.attention.recurrent_layers", [])))
print("ssm inner/state/group/conv:", meta.get("qwen35moe.ssm.inner_size"),
      meta.get("qwen35moe.ssm.state_size"), meta.get("qwen35moe.ssm.group_count"),
      meta.get("qwen35moe.ssm.conv_kernel"))
print()
print("tensor".ljust(38), "shape".ljust(26), "type")
for _ in range(nt):
    nm = rs().decode()
    nd, = struct.unpack("<I", f.read(4))
    ne = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
    tt, = struct.unpack("<I", f.read(4))
    off, = struct.unpack("<Q", f.read(8))
    if nm.startswith("blk.0.") or nm in ("output.weight", "token_embd.weight"):
        print(nm.ljust(38), str(ne).ljust(26), TN.get(tt, tt))
