#!/usr/bin/env python3
"""Derive a per-layer expert permutation that maximises merge-scan run length.

Why this objective is exact
---------------------------
`accumulate_runs` in `src/llama-moe-slot.cpp` sorts the pending installs by
expert id and merges while ids are consecutive.  For one requested set S the
number of runs is

    runs(S) = |S| - #{k : perm[k] and perm[k+1] are both in S}

because a run of length m contributes one run and m-1 adjacencies.  Summed over
all requests, the |S| term is a constant, so

    minimise sum_S runs(S)  ==  maximise sum_k w(perm[k], perm[k+1])

where w(i, j) = number of requests containing both i and j.  That is a
maximum-weight Hamiltonian path over the 256 experts of one layer.

Pairing this permutation with the same row permutation of `ffn_gate_inp.weight`
keeps the model function identical: slot s then holds the weights of old expert
perm[s] and the router's logit for slot s is the old logit of perm[s].
"""
import sys
from collections import defaultdict

import numpy as np


def parse(path):
    """-> {(layer, step): set(experts)} for decode lines only."""
    req = defaultdict(set)
    step = 0
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            if line.startswith("L"):
                layer = int(line[1:line.index(" ")])
                body = line.split("E:", 1)[1].split(" P:", 1)[0].strip()
                if not body:
                    continue
                req[(layer, step)] = {int(x) for x in body.split(",") if x}
                if layer == 39:
                    step += 1
    return req


def cooccurrence(req, n_expert):
    w = np.zeros((n_expert, n_expert), dtype=np.float64)
    for S in req:
        if len(S) < 2:
            continue
        idx = sorted(S)
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                w[idx[a], idx[b]] += 1.0
                w[idx[b], idx[a]] += 1.0
    return w


def count_runs(req, perm):
    """perm[slot] = expert; returns (total_experts, total_runs)."""
    te = 0
    tr = 0
    for S in req:
        slots = sorted(perm.index(e) for e in S)
        te += len(slots)
        runs = 1
        for a, b in zip(slots, slots[1:]):
            if b != a + 1:
                runs += 1
        tr += runs
    return te, tr


def greedy_path(w, n_expert):
    order = []
    unvisited = set(range(n_expert))
    cur = int(np.argmax(w.sum(axis=1)))
    order.append(cur)
    unvisited.discard(cur)
    while unvisited:
        cand = max(unvisited, key=lambda v: (w[cur, v], -v))
        order.append(cand)
        unvisited.discard(cand)
        cur = cand
    return order


def path_weight(w, order):
    return sum(w[order[k], order[k + 1]] for k in range(len(order) - 1))


def improve(w, order, rounds=200):
    """Relocate + 2-opt local search, evaluated by delta so each candidate is O(1)."""
    order = list(order)
    n = len(order)
    best = path_weight(w, order)
    for _ in range(rounds):
        improved = False
        # ---- relocate one node: delta is local to the two seams ----
        for i in range(n):
            node = order[i]
            prev_i = order[i - 1] if i > 0 else None
            next_i = order[i + 1] if i + 1 < n else None
            # weight lost by cutting the node out
            loss = 0.0
            if prev_i is not None:
                loss += w[prev_i, node]
            if next_i is not None:
                loss += w[node, next_i]
            gain_close = w[prev_i, next_i] if (prev_i is not None and next_i is not None) else 0.0

            for j in range(n):
                if j == i:
                    continue
                a = order[j]
                b = order[j + 1] if j + 1 < n else None
                # inserting between a and b: if b is next_i we would recreate the cut edge
                add = w[a, node] + (w[node, b] if b is not None else 0.0)
                cut = w[a, b] if b is not None else 0.0
                delta = add - cut - loss + gain_close
                # guard degenerate seams (inserting next to its own old position)
                if abs(delta) < 1e-9:
                    continue
                if delta > 1e-9:
                    rest = order[:i] + order[i + 1:]
                    pos = j if j < i else j - 1
                    order = rest[:pos + 1] + [node] + rest[pos + 1:]
                    best = path_weight(w, order)
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue
        # ---- 2-opt: reverse a segment ----
        for i in range(n - 1):
            for j in range(i + 2, n):
                a, b = order[i], order[i + 1]
                c, d = order[j], order[j + 1] if j + 1 < n else None
                old = w[a, b] + (w[c, d] if d is not None else 0.0)
                new = w[a, c] + (w[b, d] if d is not None else 0.0)
                if new > old + 1e-9:
                    order[i + 1:j + 1] = order[i + 1:j + 1][::-1]
                    best = path_weight(w, order)
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break
    return order, best


def main():
    sweep = sys.argv[1] if len(sys.argv) > 1 else "/tmp/sweep.txt"
    out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/expert_order.bin"
    n_expert = 256
    n_layers = 40

    by_layer = defaultdict(list)
    req = parse(sweep)
    steps = max(s for _, s in req) + 1
    print(f"parsed {len(req)} requests, {steps} decode steps, "
          f"{len({l for l, _ in req})} layers")

    for (layer, _step), S in req.items():
        by_layer[layer].append(S)

    perm_all = np.zeros((n_layers, n_expert), dtype=np.int16)
    print(f"{'layer':>5} {'requests':>9} {'avg_run now':>12} {'freq':>7} {'greedy':>7} {'tuned':>7}")
    tot_now = tot_new = tot_exp = 0
    for layer in range(n_layers):
        sets = by_layer[layer]
        w = cooccurrence(sets, n_expert)

        te, tr_now = count_runs(sets, list(range(n_expert)))
        now = te / tr_now

        # frequency-only ordering, as a cheap baseline
        freq = np.zeros(n_expert)
        for S in sets:
            for e in S:
                freq[e] += 1
        f_order = list(np.argsort(-freq, kind="stable"))
        _, tr_f = count_runs(sets, f_order)
        f_run = te / tr_f

        g_order = greedy_path(w, n_expert)
        _, tr_g = count_runs(sets, g_order)
        g_run = te / tr_g

        t_order, _ = improve(w, g_order, rounds=40)
        _, tr_t = count_runs(sets, t_order)
        t_run = te / tr_t

        perm_all[layer] = np.array(t_order, dtype=np.int16)
        tot_now += tr_now
        tot_new += tr_t
        tot_exp += te
        print(f"{layer:>5} {len(sets):>9} {now:>12.3f} {f_run:>7.3f} {g_run:>7.3f} {t_run:>7.3f}")

    header = np.array([0x48505845], dtype=np.int32)  # "EXPO"
    with open(out, "wb") as f:
        f.write(header.tobytes())
        f.write(np.array([n_layers, n_expert], dtype=np.int32).tobytes())
        f.write(perm_all.astype(np.int16).tobytes())

    print()
    print(f"total requests experts : {tot_exp}")
    print(f"total runs now         : {tot_now}  (avg_run {tot_exp / tot_now:.3f})")
    print(f"total runs after       : {tot_new}  (avg_run {tot_exp / tot_new:.3f})")
    print(f"syscalls                 : {100.0 * tot_new / tot_now:.1f}% of current")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
