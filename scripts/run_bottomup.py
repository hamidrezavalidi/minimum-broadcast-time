"""
Run ONLY the bottom-up CP-SAT feasibility solver on a benchmark folder.

For each instance it starts at the combinatorial lower bound and increases the
horizon by 1 until the first feasible one (= optimal tau), reporting:
  name, n, m, lb, tau, status, proven, tries, time

status = 'optimal'  : tau certified (feasible horizon found, all lower ones
                      proven infeasible).
status = 'timelimit': a horizon ended UNKNOWN within --time-per-round; the
                      proven bracket [lb_proven, ub] is reported and proven=False.
                      (A timeout is never silently treated as infeasible.)

Requires: pip install ortools
Usage:
  python scripts/run_bottomup.py --bench-dir instances/hard --time-per-round 60 --out results_strengthened/bottomup_hard.csv
"""

import argparse
import csv
import glob
import os
import sys

# make the repo root importable when run directly (the .bat sets PYTHONPATH; this
# covers `python scripts\run_bottomup.py ...` without it)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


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
    ap.add_argument("--engine",
                    choices=["cpsat", "gurobi", "hybrid", "hybridcpsat",
                             "binarysearch", "mw"],
                    default="cpsat")
    ap.add_argument("--time-per-round", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-n", type=int, default=None)
    ap.add_argument("--verbose", action="store_true",
                    help="print per-iteration M_w vs Haugland variable counts (mw engine)")
    ap.add_argument("--finder", choices=["gurobi", "cpsat"], default="gurobi",
                    help="Phase-2 feasibility finder for the mw engine "
                         "(Phase-1 LP oracle is always Gurobi)")
    ap.add_argument("--cap-indegree", type=int, default=None,
                    help="mw+gurobi: cap each vertex's in-arcs to its k closest-to-"
                         "source neighbours (sound: full-arc fallback if infeasible)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.engine == "cpsat":
        from mbt.bottomup_cpsat import solve_bottom_up
        def solve(V, E, s):
            return solve_bottom_up(V, E, s, time_per_round=args.time_per_round,
                                   workers=args.workers)
    elif args.engine == "gurobi":
        from mbt.bottomup_gurobi import solve_bottom_up_gurobi
        def solve(V, E, s):
            return solve_bottom_up_gurobi(V, E, s, time_per_round=args.time_per_round)
    elif args.engine == "binarysearch":
        from mbt.binary_search import solve_binary_search
        def solve(V, E, s):
            return solve_binary_search(V, E, s, time_per_round=args.time_per_round)
    elif args.engine == "mw":
        from mbt.bottomup_mw import solve_mw
        def solve(V, E, s):
            return solve_mw(V, E, s, time_per_round=args.time_per_round,
                            verbose=args.verbose, finder=args.finder,
                            workers=args.workers, cap_indegree=args.cap_indegree)
    else:  # hybrid (LP sweep) + gurobi/cpsat feasibility finder
        from mbt.bottomup_hybrid import solve_hybrid
        fe = "cpsat" if args.engine == "hybridcpsat" else "gurobi"
        def solve(V, E, s):
            return solve_hybrid(V, E, s, feas_engine=fe,
                                time_per_round=args.time_per_round,
                                workers=args.workers)

    files = sorted(glob.glob(os.path.join(args.bench_dir, "*.txt")))
    print(f"=== bottom-up [{args.engine}] on {args.bench_dir} ===")
    print(f"{'instance':20s}{'n':>6s}{'m':>7s}{'lb':>4s}{'tau':>5s}"
          f"{'tries':>6s}{'time':>9s}  status")
    print("-" * 72)
    rows = []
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
        res = solve(V, E, s)
        cell = str(res.tau) if res.proven else f"[{res.ub_bracket[0]}-{res.ub_bracket[1]}]"
        print(f"{name:20s}{n:6d}{len(E):7d}{res.lb:4d}{cell:>5s}"
              f"{res.tries:6d}{res.time:9.2f}  {res.status}", flush=True)
        rows.append(dict(name=name, n=n, m=len(E), lb=res.lb,
                         lp_threshold=getattr(res, "lp_threshold", ""),
                         tau=(res.tau if res.proven else ""),
                         lb_bracket=res.ub_bracket[0], ub_bracket=res.ub_bracket[1],
                         status=res.status, proven=res.proven,
                         n_lp=getattr(res, "n_lp", ""), n_feas=getattr(res, "n_feas", ""),
                         tries=res.tries, time=round(res.time, 2),
                         finder=getattr(res, "finder", ""),
                         is_tree=getattr(res, "is_tree", ""),
                         mw_var_peak=getattr(res, "mw_var_peak", ""),
                         haug_var_peak=getattr(res, "haug_var_peak", ""),
                         mw_var_total=getattr(res, "mw_var_total", ""),
                         haug_var_total=getattr(res, "haug_var_total", ""),
                         var_detail=getattr(res, "var_detail", "")))
    if args.out and rows:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"\nwrote {args.out} ({len(rows)} instances)")


if __name__ == "__main__":
    main()
