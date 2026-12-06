#!/usr/bin/env python3
"""Steady-state decode attribution by differencing two whole-run op profiles.

GGML_OP_PROFILE accumulates from process start, and decode's first ~200 tokens include the
expert-window warmup (install 158 ms/token at #32 decaying to 7 ms at #256). So a single
profile of a short run reports the warmup, not the steady state. Running the same setup at two
lengths and differencing gives the marginal cost of the extra tokens, which is the steady-state
budget.
"""
import re
import sys


def parse(path):
    total = 0.0
    barrier = 0.0
    ops = {}
    for line in open(path, errors="ignore"):
        m = re.match(r"op-profile: total=([\d.]+)ms barrier=([\d.]+)ms", line.strip())
        if m:
            total = float(m.group(1))
            barrier = float(m.group(2))
        m = re.match(r"\s+([A-Z_0-9]+)\s+calls=\s*(\d+)\s+([\d.]+)ms", line)
        if m:
            ops[m.group(1)] = (int(m.group(2)), float(m.group(3)))
    return total, barrier, ops


def main():
    t96, b96, o96 = parse("/tmp/pd_96.log")
    t320, b320, o320 = parse("/tmp/pd_320.log")
    n = 320 - 96

    print("total  96=%8.0fms  320=%8.0fms  delta=%8.0fms  -> %6.1f ms/token"
          % (t96, t320, t320 - t96, (t320 - t96) / n))
    print("barrier 96=%7.0fms  320=%8.0fms  -> %6.1f ms/token" % (b96, b320, (b320 - b96) / n))

    rows = []
    for k, (c, ms) in o320.items():
        c0, ms0 = o96.get(k, (0, 0.0))
        rows.append((ms - ms0, k, c - c0))
    rows.sort(reverse=True)
    s = sum(r[0] for r in rows)

    print()
    print("%-16s %10s %11s %8s" % ("op", "ms/token", "calls/tok", "share"))
    for d, k, dc in rows:
        if d / n < 0.05:
            continue
        print("%-16s %10.2f %11.1f %7.1f%%" % (k, d / n, dc / n, d / s * 100))
    print("%-16s %10.2f %11s %7.0f%%" % ("profiled sum", s / n, "", 100))
    return 0


if __name__ == "__main__":
    sys.exit(main())
