#!/usr/bin/env python3
"""
Driver / test harness for the strengthened MBT solver (requires Gurobi).

Modes
-----
  --test        Correctness suite: run solve_strengthened on instances whose
                tau is known independently (tree DP / small graphs) and assert
                the strengthened solver returns the correct tau; also compare
                against the baseline mbt.solver.solve (must agree).
  --benchmark   Run the 24-instance benchmark with a time limit and record, per
                instance: tau (or proven bracket), proven?, total time, IP time,
                #symmetry constraints, #precedence constraints, #clique cuts,
                status. Writes results_strengthened/bench.csv. Use this to pick a
                30- vs 60-minute IP time limit from real data.

Usage
-----
  PYTHONPATH=. python scripts/run_strengthened.py --test
  PYTHONPATH=. python scripts/run_strengthened.py --benchmark --time-limit 1800
"""
import os, sys, csv, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt import graphs
from mbt.graphs import adjacency
from mbt.strengthened import solve_strengthened
from mbt.solver import solve as solve_baseline


# --------------------------------------------------------------------------
# Independent ground truth: exact broadcast time on a TREE (poly-time DP).
# --------------------------------------------------------------------------

def tree_tau(V, E, source):
    N = adjacency(V, E)
    sys.setrecursionlimit(100000)
    def b(node, parent):
        cs = sorted((b(c, node) for c in N[node] if c != parent), reverse=True)
        return max([(i + 1) + ct for i, ct in enumerate(cs)], default=0)
    return b(source, None)


def _broom(p, m):
    V = list(range(p + 1 + m)); E = [(i, i + 1) for i in range(p)]
    for j in range(m): E.append((p, p + 1 + j))
    return V, E

def _star(m):
    return list(range(m + 1)), [(0, j) for j in range(1, m + 1)]

def _kary(h, k):
    V = [0]; E = []; fr = [0]; nid = 1
    for _ in range(h):
        nf = []
        for u in fr:
            for _ in range(k):
                V.append(nid); E.append((u, nid)); nf.append(nid); nid += 1
        fr = nf
    return V, E


def run_tests():
    print("=" * 70)
    print("CORRECTNESS SUITE  (strengthened tau must equal ground truth & baseline)")
    print("=" * 70)
    cases = []
    # trees: ground truth via tree DP
    cases.append(("path P6", list(range(6)), [(i, i + 1) for i in range(5)], 0))
    cases.append(("star m=6", *_star(6), 0))
    cases.append(("broom B(3,4)", *_broom(3, 4), 0))
    cases.append(("broom B(2,5)", *_broom(2, 5), 0))
    cases.append(("bin tree h3", *_kary(3, 2), 0))
    cases.append(("ternary h2", *_kary(2, 3), 0))
    cases.append(("caterpillar", list(range(8)),
                  [(0,1),(1,2),(2,3),(1,4),(2,5),(1,6),(2,7)], 0))
    # non-trees: ground truth via baseline solver
    cases.append(("K4", list(range(4)), [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)], 0))
    cases.append(("C5", list(range(5)), [(i,(i+1)%5) for i in range(5)], 0))
    cases.append(("Q3", list(range(8)),
                  [(0,1),(0,2),(0,4),(1,3),(1,5),(2,3),(2,6),(4,5),(4,6),(3,7),(5,7),(6,7)], 0))

    npass = 0
    for name, V, E, s in cases:
        is_tree = len(E) == len(V) - 1
        gt = tree_tau(V, E, s) if is_tree else None
        r_str = solve_strengthened(V, E, s, ip_time_limit=120, silent=True)
        r_base = solve_baseline(V, E, s, ip_time_limit=120, silent=True)
        tau_s = r_str.tau
        tau_b = r_base.tau
        ok = (tau_s is not None) and (tau_s == tau_b) and (gt is None or tau_s == gt)
        npass += ok
        gtxt = f" gt={gt}" if gt is not None else ""
        extra = (f" [orbits={getattr(r_str,'sym_orbits',None)} "
                 f"n_sym={getattr(r_str,'n_sym',0)} n_prec={getattr(r_str,'n_prec',0)} "
                 f"cuts={r_str.callback_stats.get('total_cuts','?')}]")
        print(f"  {'PASS' if ok else 'FAIL'}  {name:16s} strengthened={tau_s} "
              f"baseline={tau_b}{gtxt}{extra}")

    # ---- forced-IP path: turn screening OFF so the binary-search IP actually
    #      runs, exercising symmetry-breaking + precedence + clique cuts and
    #      confirming they do not change the optimum. ----
    print("\n  --- forced-IP path (disjunctive screening off; IP must run) ---")
    # all three have a real combinatorial gap (lb < ub), so the IP runs:
    #   ternary h2 / bin tree h3 -> source has >=2 symmetric children
    #     (exercises symmetry + precedence + clique callback);
    #   broom B(2,5) -> source has a single neighbour (plain IP path).
    ip_cases = [("ternary h2", *_kary(2, 3), 0, 6),
                ("bin tree h3", *_kary(3, 2), 0, 6),
                ("broom B(2,5)", *_broom(2, 5), 0, 7)]
    extra_total = len(ip_cases)
    for name, V, E, s, gt in ip_cases:
        r = solve_strengthened(V, E, s, use_disjunctive=False,
                               ip_time_limit=120, silent=True)
        ran_ip = (getattr(r, "n_sym", 0) + getattr(r, "n_prec", 0) > 0
                  or r.callback_stats.get("total_cuts", 0) > 0
                  or len(r.binary_search_path) > 0)
        ok = (r.tau == gt) and ran_ip
        npass += ok
        print(f"  {'PASS' if ok else 'FAIL'}  {name:16s} tau={r.tau} (gt={gt}) "
              f"IP-ran={ran_ip} n_sym={getattr(r,'n_sym',0)} "
              f"n_prec={getattr(r,'n_prec',0)} "
              f"clique_cuts={r.callback_stats.get('total_cuts',0)} "
              f"search={r.binary_search_path}")

    total = len(cases) + extra_total
    print(f"\n{npass}/{total} passed")
    return npass == total


def run_benchmark(bench_dir, out_csv, time_limit, verbose=False, log_dir=None):
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(bench_dir) if f.endswith(".txt"))
    rows = []
    for fn in files:
        name = fn[:-4]
        try:
            V, E = graphs.load_edge_list(os.path.join(bench_dir, fn))
        except Exception as ex:
            print(f"  SKIP {name}: cannot load ({ex})")
            continue
        if not V or not E:
            print(f"  SKIP {name}: empty instance")
            continue
        # read source (default to the first vertex), tolerate missing/tuple .src
        srcf = os.path.join(bench_dir, name + ".src")
        src = V[0]
        if os.path.exists(srcf):
            txt = open(srcf).read().strip()
            tok = txt.split()[0] if txt else ""
            if tok.lstrip("-").isdigit():
                src = int(tok)
        if src not in set(V):
            print(f"  SKIP {name}: source {src} not in graph")
            continue
        try:
            if verbose:
                print(f"\n----- {name} (n={len(V)}) -----")
            # per-instance Gurobi log file (fresh each run); console stays quiet
            lf = None
            if log_dir:
                lf = os.path.join(log_dir, name + ".log")
                if os.path.exists(lf):
                    os.remove(lf)
            t0 = time.time()
            r = solve_strengthened(V, E, src, ip_time_limit=time_limit,
                                   silent=not verbose, verbose=verbose, log_file=lf)
            dt = time.time() - t0
        except Exception as ex:
            print(f"  ERROR {name}: {ex!r}")
            continue
        row = dict(name=name, n=len(V), m=len(E),
                   tau=r.tau, proven=getattr(r, "proven", None),
                   lb=getattr(r, "lb_final", r.lb_combinatorial),
                   ub=getattr(r, "ub_final", r.ub_greedy),
                   timed_out=getattr(r, "timed_out", False),
                   time_total=round(dt, 1),
                   time_bounds=round(r.time_bounds, 1),
                   time_disjunctive=round(r.time_disjunctive, 1),
                   time_ip=round(r.time_ip, 1),
                   n_sym=getattr(r, "n_sym", 0), n_prec=getattr(r, "n_prec", 0),
                   clique_cuts=r.callback_stats.get("total_cuts", 0),
                   notes=r.notes)
        rows.append(row)
        print(f"  {name:14s} n={len(V):4d} tau={r.tau} proven={row['proven']} "
              f"[{row['lb']},{row['ub']}] t={row['time_total']}s "
              f"(scr={row['time_disjunctive']}s ip={row['time_ip']}s) "
              f"sym={row['n_sym']} prec={row['n_prec']} cuts={row['clique_cuts']}")
    if not rows:
        print("\nNo instances were solved (all skipped). Check the --bench-dir.")
        return
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    n_to = sum(1 for r in rows if r["timed_out"])
    n_ip = sum(1 for r in rows if r["time_ip"] > 0)
    print(f"\nwrote {out_csv}  ({len(rows)} instances; {n_ip} needed the IP; "
          f"{n_to} hit the time limit)")
    print("Use the time_ip column to choose 30 vs 60 min "
          "(0 = closed by bounds, no IP).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--bench-dir", default=os.path.join(REPO, "instances", "benchmark"))
    ap.add_argument("--out", default=os.path.join(REPO, "results_strengthened", "bench.csv"))
    ap.add_argument("--time-limit", type=float, default=1800)
    ap.add_argument("--verbose", action="store_true",
                    help="ALSO echo the Gurobi log to the console")
    ap.add_argument("--log-dir", default=os.path.join(REPO, "results_strengthened", "logs"),
                    help="directory for per-instance Gurobi B&B logs "
                         "(default on; pass empty to disable)")
    args = ap.parse_args()
    if args.test or not args.benchmark:
        ok = run_tests()
        if not ok:
            sys.exit(1)
    if args.benchmark:
        run_benchmark(args.bench_dir, args.out, args.time_limit,
                      verbose=args.verbose, log_dir=(args.log_dir or None))


if __name__ == "__main__":
    main()
