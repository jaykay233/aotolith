"""Per-batch I/O accounting from the [moe-ssd] prefill lines.

The decode question is arithmetic: N bytes per token divided by the measured
device ceiling is the floor on seconds per token. The prefill lines already
report bytes, unique experts per layer and wall time per batch, so the floor can
be computed from the run instead of from a weight-size estimate.

Usage: spec_io.py /tmp/sw_d4.out ...
"""
import re
import sys

PAT = re.compile(
    r"prefill #(\d+) tok=(\d+) used=(\d+) layers=(\d+) unique/l=(\d+) "
    r"miss=(\d+) hit=(\d+) pack=(\S+) nth=(\d+) pread_wall=(\d+)ms "
    r"pread_sum=(\d+)ms bytes=(\d+)MiB par=([0-9.]+)"
)


def parse(path):
    raw = open(path, "rb").read().decode("utf-8", "replace")
    txt = re.sub(r"\x1b\[[0-9;]*m", "", raw).replace("\r", "\n")
    rows = []
    for m in PAT.finditer(txt):
        g = m.groups()
        rows.append(dict(step=int(g[0]), tok=int(g[1]), unique=int(g[4]),
                         miss=int(g[5]), hit=int(g[6]), wall=int(g[9]),
                         bytes=int(g[11])))
    gen = re.findall(r"Generation:\s*([0-9.]+) t/s", txt)
    return rows, (gen[-1] if gen else "-")


for path in sys.argv[1:]:
    rows, gen = parse(path)
    if not rows:
        print("%-22s no batches" % path.split("/")[-1])
        continue

    print("=== %s  (reported %s tok/s)" % (path.split("/")[-1], gen))
    print("  step tok unique/l   MiB   wall_ms  MiB/tok  MiB/s")
    for r in rows:
        mib_tok = r["bytes"] / r["tok"]
        mibs = r["bytes"] / r["wall"] * 1000.0 if r["wall"] else 0.0
        print("  %4d %3d %8d %5d %8d %8.0f %7.0f"
              % (r["step"], r["tok"], r["unique"], r["bytes"],
                 r["wall"], mib_tok, mibs))

    # Steady-state decode batches only: drop the prompt passes, which are the
    # first ones and carry tok counts unrelated to drafting.
    dec = rows[1:] if len(rows) > 1 else rows
    tot_tok = sum(r["tok"] for r in dec)
    tot_bytes = sum(r["bytes"] for r in dec)
    tot_wall = sum(r["wall"] for r in dec)
    if tot_tok and tot_wall:
        print("  decode: %d tok, %d MiB, %.0f MiB/tok, wall %d ms, %.0f MiB/s"
              % (tot_tok, tot_bytes, tot_bytes / tot_tok, tot_wall,
                 tot_bytes / tot_wall * 1000.0))
        print("  floor at 1024 MiB/s: %.0f ms/tok = %.2f tok/s"
              % (tot_bytes / tot_tok / 1024.0 * 1000.0,
                 1024.0 / (tot_bytes / tot_tok)))
