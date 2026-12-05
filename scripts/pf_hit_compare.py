"""Compare miss/hit per decode step between prefetch off and on.

The lookahead report prints `armed=382 hits=0`, but n_hits is only incremented on
the non-window (ping-pong) path; in window mode the worker publishes straight
into the target window and the main path finds the expert via expert_to_slot,
counting it as an ordinary hit. So the question "did the prefetch land where the
main path could use it" has to be answered from the per-step miss/hit fields, and
`pfpub` is the counter that reflects worker output in window mode.
"""
import re
import sys

PAT = re.compile(
    r"decode #(\d+) tok=(\d+) used=(\d+) layers=(\d+) unique/l=(\d+) "
    r"miss=(\d+) hit=(\d+)"
)
PF = re.compile(r"pfpub=(\d+) pfhit=(\d+)")

for path in sys.argv[1:]:
    raw = open(path, "rb").read().decode("utf-8", "replace")
    txt = re.sub(r"\x1b\[[0-9;]*m", "", raw).replace("\r", "\n")
    ms = re.findall(r"eval time\s*=.*\(\s*([0-9.]+) ms per token", txt)
    rows = [(int(m.group(6)), int(m.group(7))) for m in PAT.finditer(txt)]
    pub = sum(int(m.group(1)) for m in PF.finditer(txt))
    if not rows:
        print("%-24s no decode steps" % path.split("/")[-1])
        continue
    # Exclude step 1, which follows the prompt pass and is still warming.
    body = rows[1:] if len(rows) > 1 else rows
    miss = sum(r[0] for r in body) / len(body)
    hit = sum(r[1] for r in body) / len(body)
    print("%-24s %7s ms/tok  miss/step=%5.1f hit/step=%5.1f  hit share=%5.1f%%  pfpub=%d"
          % (path.split("/")[-1], ms[-1] if ms else "-", miss, hit,
             100.0 * hit / (miss + hit) if (miss + hit) else 0.0, pub))
