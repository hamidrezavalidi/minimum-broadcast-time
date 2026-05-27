#!/usr/bin/env python3
"""
Run on genuinely hard instances (n=1000+) to test whether the disjunctive
screening and callback make a measurable timing difference.

Usage:
    python scripts/run_large.py                  # default: WS n=1000, k=4,6
    python scripts/run_large.py --quick          # just 2 instances
    python scripts/run_large.py --time-limit 600 # 10 min per IP

Outputs to results_large/.
"""
import os
import sys
import time
import csv
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt.graphs import watts_strogatz, random_geometric, is_connected
from mbt.bounds import eccentricity_bound, log_bound, ihtv_bound, d_plus_bound
from mbt.solver import solve

CONFIGS = [
    ("bare",      dict(use_disjunctive=False, use_facet_callback=False)),
    ("+disj",     dict(use_disjunctive=True,  use_facet_callback=False)),
    ("+callback", dict(use_disjunctive=False, use_facet_callback=True)),
    ("full",      dict(use_disjunctive=True,  use_facet_callback=True)),
]


def build_large_instances(quick=False):
    """Yield (name, V, E, source) for large instances."""

    # Watts-Strogatz with rewiring (most likely to have gaps)
    if quick:
        ws_params = [
            (200, 4, 0.1, 1),
            (500, 4, 0.1, 1),
        ]
    else:
        ws_params = [
            (200, 4, 0.1, 1),
            (200, 4, 0.2, 1),
            (300, 4, 0.1, 1),
            (500, 4, 0.1, 1),
            (500, 4, 0.2, 1),
            (500, 6, 0.1, 1),
            (750, 4, 0.1, 1),
            (1000, 4, 0.1, 1),
            (1000, 4, 0.2, 1),
            (1000, 6, 0.1, 1),
        ]
    for n, k, beta, seed in ws_params:
        V, E = watts_strogatz(n, k, beta=beta, seed=seed)
        if is_connected(V, E, 0):
            yield (f"WS_{n}_{k}_b{beta}_s{seed}", V, E, 0)

    # Larger RGGs
    if quick:
        rgg_params = [(200, 42)]
    else:
        rgg_params = [(200, 42), (300, 42), (400, 42), (500, 42)]
    for n, seed in rgg_params:
        V, E = random_geometric(n, seed=seed)
        if is_connected(V, E, 0):
            yield (f"RGG_{n}_s{seed}", V, E, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--time-limit", type=int, default=300,
                    help="IP time limit per r (seconds)")
    ap.add_argument("--output", default="results_large")
    ap.add_argument("--skip-ablation", action="store_true",
                    help="Skip the 4-way comparison")
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    instances = list(build_large_instances(args.quick))

    print(f"\n{'='*65}")
    print(f"  Large-Instance Experiments")
    print(f"  {len(instances)} instances, time_limit={args.time_limit}s")
    print(f"{'='*65}\n")

    # --- Experiment 1: Full pipeline ---
    print("[Experiment 1] Full pipeline (disjunctive + callback)")
    out1 = os.path.join(args.output, "01_large_benchmark.csv")
    with open(out1, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "instance", "n", "m", "tau",
            "lb_ecc", "lb_log", "lb_ihtv", "lb_dplus", "lb_comb",
            "lb_disj", "ub_greedy",
            "time_bounds", "time_disj", "time_ip", "time_total",
            "callback_calls", "callback_cuts", "ip_status", "notes",
        ])
        for i, (name, V, E, source) in enumerate(instances):
            n, m = len(V), len(E)
            print(f"  [{i+1}/{len(instances)}] {name} (n={n}, m={m}) ...",
                  end=" ", flush=True)
            t0 = time.time()
            try:
                r = solve(V, E, source, ip_time_limit=args.time_limit)
                elapsed = time.time() - t0
                w.writerow([
                    name, r.n, r.m, r.tau,
                    r.lb_ecc, r.lb_log, r.lb_ihtv, r.lb_dplus,
                    r.lb_combinatorial, r.lb_disjunctive, r.ub_greedy,
                    f"{r.time_bounds:.3f}", f"{r.time_disjunctive:.3f}",
                    f"{r.time_ip:.3f}", f"{r.time_total:.3f}",
                    r.callback_stats.get("total_calls", 0),
                    r.callback_stats.get("total_cuts", 0),
                    r.ip_status, r.notes,
                ])
                f.flush()
                status = r.notes if r.notes else "OK"
                print(f"tau={r.tau} lb={r.lb_combinatorial} disj={r.lb_disjunctive} "
                      f"ub={r.ub_greedy} ({r.time_total:.1f}s) [{status}]")
            except Exception as e:
                elapsed = time.time() - t0
                w.writerow([name, n, m, "ERR",
                            "", "", "", "", "", "", "",
                            "", "", "", f"{elapsed:.1f}",
                            "", "", "", str(e)])
                f.flush()
                print(f"ERROR ({elapsed:.1f}s): {e}")
    print()

    # --- Experiment 2: 4-way ablation on solvable instances ---
    if not args.skip_ablation:
        print("[Experiment 2] 4-way ablation")
        out2 = os.path.join(args.output, "02_large_ablation.csv")
        with open(out2, "w", newline="") as f:
            w = csv.writer(f)
            header = ["instance", "n", "m", "tau"]
            for cname, _ in CONFIGS:
                header += [f"time_{cname}", f"ip_solves_{cname}",
                           f"cuts_{cname}"]
            w.writerow(header)
            for i, (name, V, E, source) in enumerate(instances):
                n, m = len(V), len(E)
                print(f"  [{i+1}/{len(instances)}] {name} ...",
                      end=" ", flush=True)
                row = [name, n, m]
                tau = None
                for cname, cfg in CONFIGS:
                    try:
                        r = solve(V, E, source,
                                  ip_time_limit=args.time_limit, **cfg)
                        if tau is None:
                            tau = r.tau
                        row += [f"{r.time_total:.3f}",
                                len(r.binary_search_path) if r.binary_search_path else 0,
                                r.callback_stats.get("total_cuts", 0)]
                    except Exception as e:
                        row += ["ERR", "", ""]
                row.insert(3, tau)
                w.writerow(row)
                f.flush()
                print(f"tau={tau}")
        print()
    else:
        print("[Experiment 2] Skipped (--skip-ablation)\n")

    print("Done.")


if __name__ == "__main__":
    main()
