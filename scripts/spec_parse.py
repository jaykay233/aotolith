import re
import sys

for label in ("base", "d2", "d4", "d8"):
    p = "/tmp/sw_%s.out" % label
    try:
        raw = open(p, "rb").read().decode("utf-8", "replace")
    except FileNotFoundError:
        continue
    txt = re.sub(r"\x1b\[[0-9;]*m", "", raw).replace("\r", "\n")
    gen = re.findall(r"Generation:\s*([0-9.]+) t/s", txt)
    prm = re.findall(r"Prompt:\s*([0-9.]+) t/s", txt)
    # Count verification batches: each "prefill #n tok=K" line shows how many
    # tokens a single forward pass verified.
    batches = [int(x) for x in re.findall(r"prefill #\d+ tok=(\d+)", txt)]
    text = ""
    m = re.search(r"France is(.{0,200})", txt, re.S)
    if m:
        text = m.group(1).split("\n")[0][:80]
    print("%-5s gen=%-6s prompt=%-6s batches=%2d tok_list=%s"
          % (label, gen[-1] if gen else "-", prm[-1] if prm else "-",
             len(batches), batches[:12]))
    if text:
        print("      out: %r" % text)
