"""
Run the upper-bound heuristics on a benchmark folder and report, for each
instance, the makespan found by each heuristic together with a PROOF that the
schedule is feasible (every reported bound is checked by
``mbt.heuristics_lit.verify_broadcast_schedule`` -- a bound is written to the CSV
only if its schedule passes the telephone-model verifier).

Heuristics compared (all constructive upper bounds on tau):
  SPT       shortest-path (BFS) tree + optimal tree schedule (Slater 1981)
  MM        maximum-cardinality matching per round (Ivanova 2025, Alg. 3, kappa=1)
  TreeBlock biconnected-block routing (de Sousa et al. 2018)
  Ours      graph-greedy multistart

No solver dependency (pure Python).

Usage:
  python scripts/run_heuristics.py --bench-dir instances/rgg --out results_strengthened/heuristics_rgg.csv
"""

import argparse
import csv
import glob
import os
import time

from mbt.heuristics_lit import HEURISTICS, verify_broadcast_schedule


def load(txt):
    V, E = set(), []
    for ln in open(txt):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        p = ln.split()
        if len(p) < 2:
            V.add(int(p[0])); continue
        a, b = int(p[0]), int(p[1])
        E.append((a, b)); V.add(a); V.add(b)
    s = 0
    src = txt[:-4] + ".src"
    if os.path.exists(src):
        tok = open(src).read().split()
        if tok:
            s = int(tok[0])
    return sorted(V | {s}), E, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-n", type=int, default=None)
    args = ap.parse_args()

    names = list(HEURISTICS)
    files = sorted(glob.glob(os.path.join(args.bench_dir, "*.txt")))
    print(f"=== upper-bound heuristics on {args.bench_dir} ===")
    header = f"{'instance':20s}{'n':>6s}{'m':>8s}" + "".join(f"{nm:>9s}" for nm in names)
    print(header + "   all feasible?")
    print("-" * len(header))

    rows = []
    n_infeasible = 0
    for txt in files:
        name = os.path.basename(txt)[:-4]
        try:
            V, E, s = load(txt)
        except Exception as ex:
            print(f"  SKIP {name}: {ex!r}"); continue
        if s not in set(V):
            print(f"  SKIP {name}: source not in graph"); continue
        n = len(V)
        if args.max_n and n > args.max_n:
            continue
        row = dict(name=name, n=n, m=len(E))
        cells = []
        all_ok = True
        for nm in names:
            fn = HEURISTICS[nm]
            t0 = time.time()
            mk, calls = fn(V, E, s)
            dt = time.time() - t0
            if mk is None:
                row[nm] = ""; row[f"{nm}_feasible"] = "disconnected"
                row[f"{nm}_t"] = round(dt, 3); cells.append("DC"); all_ok = False
                continue
            ok, vmk, reason = verify_broadcast_schedule(V, E, s, calls)
            if not ok:
                # Never report an unverified bound: blank it and flag.
                row[nm] = ""; row[f"{nm}_feasible"] = f"INFEASIBLE:{reason}"
                row[f"{nm}_t"] = round(dt, 3); cells.append("BAD"); all_ok = False
                n_infeasible += 1
                continue
            row[nm] = vmk                      # report the VERIFIED makespan
            row[f"{nm}_feasible"] = True
            row[f"{nm}_t"] = round(dt, 3)
            cells.append(str(vmk))
        print(f"{name:20s}{n:6d}{len(E):8d}" + "".join(f"{c:>9s}" for c in cells)
              + ("   yes" if all_ok else "   NO <-- check"), flush=True)
        rows.append(row)

    if n_infeasible:
        print(f"\n!! {n_infeasible} heuristic outputs FAILED verification (blanked in CSV)")
    else:
        print("\nAll reported bounds verified feasible.")

    if args.out and rows:
        # stable column order: name,n,m then per-heuristic value/feasible/time
        cols = ["name", "n", "m"]
        for nm in names:
            cols += [nm, f"{nm}_feasible", f"{nm}_t"]
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.out} ({len(rows)} instances)")


if __name__ == "__main__":
    main()
