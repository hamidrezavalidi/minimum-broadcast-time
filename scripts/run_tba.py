"""
Upper bounds of the tree-based algorithm of Harutyunyan and Shao (2006) on the
non-tree instances: one run, and the best of 16 runs with random tie-breaking
(the same number of restarts as the adaptive forest heuristic). Every schedule is
verified. Resumable.

    python scripts/run_tba.py --out results_final/tba.csv
"""

import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt import graphs                                              # noqa: E402
from mbt.heuristics_lit import verify_broadcast_schedule            # noqa: E402
from mbt.tba import tba                                             # noqa: E402

FIELDS = ["set", "instance", "n", "m", "ub_tba", "t_tba", "ub_tba16", "t_tba16"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sets", nargs="+", default=["interconnect", "hard", "rgg",
                                                 "additional", "literature"])
    p.add_argument("--out", default=os.path.join(REPO, "results_final", "tba.csv"))
    p.add_argument("--budget", type=float, default=0, help="stop after this many s")
    args = p.parse_args()
    done = set()
    if os.path.exists(args.out):
        with open(args.out, newline="") as f:
            done = {r["instance"] for r in csv.DictReader(f)}
    else:
        with open(args.out, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    items = []
    for sset in args.sets:
        folder = os.path.join(REPO, "instances", sset)
        for fn in os.listdir(folder):
            if fn.endswith(".txt") and fn[:-4] not in done:
                items.append((os.path.getsize(os.path.join(folder, fn)), sset, fn[:-4]))
    t_start = time.time()
    for _, sset, name in sorted(items):
        if args.budget and time.time() - t_start > args.budget:
            print("budget reached")
            return
        path = os.path.join(REPO, "instances", sset, name)
        V, E = graphs.load_edge_list(path + ".txt")
        if len(E) == len(V) - 1:
            continue
        with open(path + ".src") as f:
            s = int(f.read())
        row = {"set": sset, "instance": name, "n": len(V), "m": len(E)}
        for iters, key in ((1, "tba"), (16, "tba16")):
            t0 = time.time()
            mk, calls = tba(V, E, s, iters=iters)
            ok, mk2, why = verify_broadcast_schedule(V, E, s, calls)
            assert ok and mk2 == mk, (name, why)
            row["ub_" + key] = mk
            row["t_" + key] = round(time.time() - t0, 3)
        with open(args.out, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(row)
        print(f"  {name:26s} {row['ub_tba']:4d} {row['ub_tba16']:4d} "
              f"{row['t_tba16']:8.1f}s", flush=True)
    print("done")


if __name__ == "__main__":
    main()
