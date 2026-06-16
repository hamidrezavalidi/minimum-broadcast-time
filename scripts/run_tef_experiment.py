#!/usr/bin/env python3
"""
Reproduce the TEF vs JDD / JDD+ / d+ / IHTV_LP comparison on the
426-instance bottleneck-tree set (the full sweep of scripts/search_jdd_gap.py)
using Gurobi.

Usage:
    PYTHONPATH=. python scripts/run_tef_experiment.py
    PYTHONPATH=. python scripts/run_tef_experiment.py --limit 30   # debug

Writes results_tef/tef_compare.csv and prints a summary. Exact tau is taken
from the polynomial tree-broadcast DP on trees and from the integer TEF model
on the (cyclic) tadpoles.
"""
import os, sys, csv, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt.graphs import adjacency, is_connected
from mbt.bounds import eccentricity_bound, d_plus_bound, ihtv_bound
from mbt.jdd import compute_ihtv_lp, compute_jdd, compute_jdd_plus
from mbt.tef import compute_tef, compute_tef_exact
from scripts.search_jdd_gap import (
    caterpillar, spider, double_broom, tadpole, lobster, tree_with_two_hubs,
)


def is_tree(V, E):
    return len(E) == len(V) - 1 and is_connected(V, E, V[0])


def tree_tau(V, E, source):
    """Exact minimum broadcast time from source in a tree (poly time)."""
    N = adjacency(V, E)
    sys.setrecursionlimit(10000)
    def b(node, parent):
        cts = sorted((b(c, node) for c in N[node] if c != parent), reverse=True)
        return max([(i + 1) + ct for i, ct in enumerate(cts)], default=0)
    return b(source, None)


def instance_set():
    out = []
    for sp in range(3, 12):
        for lv in range(2, 7):
            V, E = caterpillar(sp, lv); out.append((f"Cat({sp},{lv})", V, E, 0))
    for ar in range(3, 8):
        for ln in range(2, 6):
            V, E, s = spider(ar, ln); out.append((f"Spider({ar},{ln})", V, E, s))
    for p in range(2, 6):
        for m1 in range(2, 5):
            for g in range(1, 4):
                for m2 in range(2, 5):
                    V, E = double_broom(p, m1, g, 0, m2)
                    out.append((f"DblBroom({p},{m1},{g},{m2})", V, E, 0))
    for c in range(4, 9):
        for t in range(2, 6):
            for l in range(0, 5):
                V, E, s = tadpole(c, t, l); out.append((f"Tadpole({c},{t},{l})", V, E, s))
    for sp in range(3, 8):
        for br in range(1, 4):
            for lv in range(1, 4):
                V, E = lobster(sp, br, lv); out.append((f"Lobster({sp},{br},{lv})", V, E, 0))
    for p in range(2, 6):
        for m1 in range(3, 6):
            for g in range(1, 4):
                for m2 in range(3, 6):
                    V, E = tree_with_two_hubs(p, m1, g, m2)
                    out.append((f"TwoHub({p},{m1},{g},{m2})", V, E, 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(REPO, "results_tef", "tef_compare.csv"))
    ap.add_argument("--time-limit", type=float, default=60)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    insts = instance_set()
    if args.limit:
        insts = insts[:args.limit]
    print(f"Instances: {len(insts)}")

    rows, t0 = [], time.time()
    for idx, (name, V, E, s) in enumerate(insts):
        if not is_connected(V, E, s):
            continue
        ecc = eccentricity_bound(V, E, s)
        dp = d_plus_bound(V, E, s)
        ihtv = ihtv_bound(V, E, s) or 0
        lb0 = max(ecc, dp, ihtv)
        tau = tree_tau(V, E, s) if is_tree(V, E) else \
            compute_tef_exact(V, E, s, lb=lb0, ub=lb0 + 6, time_limit=args.time_limit)
        ub = tau + 2
        il = compute_ihtv_lp(V, E, s, lb=1, ub=ub, time_limit=args.time_limit)
        jdd = compute_jdd(V, E, s, lb=lb0, ub=ub, time_limit=args.time_limit)
        jddp = compute_jdd_plus(V, E, s, lb=lb0, ub=ub, time_limit=args.time_limit)
        tef = compute_tef(V, E, s, lb=lb0, ub=ub, time_limit=args.time_limit)
        mc = max(dp, il)
        rows.append(dict(name=name, n=len(V), m=len(E), tau=tau, ecc=ecc, dp=dp,
            ihtv=ihtv, ihtv_lp=il, jdd=jdd, jddp=jddp, tef=tef, max_cl=mc,
            jdd_gap=jdd - mc, tef_gap=tef - mc, tef_vs_jdd=tef - jdd,
            tef_vs_jddp=tef - jddp, tef_to_tau=tau - tef))
        if (idx + 1) % 20 == 0:
            print(f"  [{idx+1}/{len(insts)}] {name} tau={tau} jdd={jdd} "
                  f"jdd+={jddp} tef={tef}  ({time.time()-t0:.0f}s)", flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    n = len(rows); c = lambda p: sum(1 for r in rows if p(r))
    print("\n" + "=" * 60)
    print(f"SUMMARY ({n} instances, {time.time()-t0:.0f}s)  ->  {args.out}")
    print("=" * 60)
    print(f"strict over max(d+,IHTV_LP):  JDD {c(lambda r:r['jdd_gap']>0)}   "
          f"TEF {c(lambda r:r['tef_gap']>0)}")
    print(f"exact (== tau):  JDD {c(lambda r:r['jdd']==r['tau'])}   "
          f"JDD+ {c(lambda r:r['jddp']==r['tau'])}   "
          f"TEF {c(lambda r:r['tef']==r['tau'])}   (of {n})")
    print(f"TEF > JDD:  {c(lambda r:r['tef_vs_jdd']>0)}    "
          f"TEF > JDD+: {c(lambda r:r['tef_vs_jddp']>0)}")
    print(f"dominance violations  TEF<JDD: {c(lambda r:r['tef_vs_jdd']<0)}   "
          f"TEF<JDD+: {c(lambda r:r['tef_vs_jddp']<0)}   "
          f"validity TEF>tau: {c(lambda r:r['tef_to_tau']<0)}")


if __name__ == "__main__":
    main()
