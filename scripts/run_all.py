#!/usr/bin/env python3
"""Master runner for the full computational study.

Usage (from the mbt-haugland/ directory):

    python scripts/run_all.py                  # full run (may take 30-60 min)
    python scripts/run_all.py --quick          # smoke test (3 smallest instances)
    python scripts/run_all.py --limit 6        # first 6 instances only

Outputs (all written to results/):
    01_main_benchmark.csv      - Haugland IP: tau, bounds, timings, callback stats
    02_jdd_comparison.csv      - JDD/JDD+/IHTV_LP vs d+/IHTV, strict-improvement check
    03_ablation.csv            - 4-way solver config comparison (bare/+disj/+callback/full)
    summary.txt                - human-readable summary answering the 3 referee questions

Prerequisites:
    pip install gurobipy numpy networkx
    (Gurobi license -- academic or WLS)
"""
import os
import sys
import time
import csv
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt.graphs import load_edge_list, broom
from mbt.bounds import (eccentricity_bound, log_bound, ihtv_bound,
                        d_plus_bound, best_bound)
from mbt.jdd import (compute_ihtv_lp, compute_jdd, compute_jdd_plus,
                      ihtv_lp_feasible, jdd_feasible)
from mbt.solver import solve
from instances.generate import build_24_benchmark


CONFIGS = [
    ("bare",      dict(use_disjunctive=False, use_facet_callback=False)),
    ("+disj",     dict(use_disjunctive=True,  use_facet_callback=False)),
    ("+callback", dict(use_disjunctive=False, use_facet_callback=True)),
    ("full",      dict(use_disjunctive=True,  use_facet_callback=True)),
]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# ---------------------------------------------------------------
# Experiment 1: Main benchmark (Haugland IP with full pipeline)
# ---------------------------------------------------------------
def run_main_benchmark(instances, out_path, time_limit):
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "instance", "n", "m", "tau",
            "lb_ecc", "lb_log", "lb_ihtv", "lb_dplus", "lb_comb",
            "lb_disj", "ub_greedy",
            "time_bounds", "time_disj", "time_ip", "time_total",
            "callback_calls", "callback_cuts", "ip_status",
        ])
        results = []
        for i, (name, V, E, source) in enumerate(instances):
            print(f"  [{i+1}] {name} (n={len(V)}, m={len(E)}) ...", end=" ", flush=True)
            r = solve(V, E, source, ip_time_limit=time_limit)
            w.writerow([
                name, r.n, r.m, r.tau,
                r.lb_ecc, r.lb_log, r.lb_ihtv, r.lb_dplus,
                r.lb_combinatorial, r.lb_disjunctive, r.ub_greedy,
                f"{r.time_bounds:.3f}", f"{r.time_disjunctive:.3f}",
                f"{r.time_ip:.3f}", f"{r.time_total:.3f}",
                r.callback_stats.get("total_calls", 0),
                r.callback_stats.get("total_cuts", 0),
                r.ip_status,
            ])
            f.flush()
            results.append((name, r))
            print(f"tau={r.tau}  ({r.time_total:.1f}s)")
    return results


# ---------------------------------------------------------------
# Experiment 2: JDD bound comparison
# ---------------------------------------------------------------
def run_jdd_comparison(instances, out_path, time_limit):
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "instance", "n", "m", "tau",
            "ecc", "log", "dplus", "ihtv", "ihtv_lp", "jdd", "jdd_plus",
            "max_classical", "jdd_gap", "jdd_plus_gap",
        ])
        results = []
        for i, (name, V, E, source) in enumerate(instances):
            print(f"  [{i+1}] {name} ...", end=" ", flush=True)
            t0 = time.time()

            ecc = eccentricity_bound(V, E, source)
            logb = log_bound(V, E, source)
            ihtv = ihtv_bound(V, E, source) or 0
            dp = d_plus_bound(V, E, source)

            r = solve(V, E, source, ip_time_limit=time_limit)
            tau = r.tau
            ub = tau + 2

            ihtv_lp = compute_ihtv_lp(V, E, source, lb=1, ub=ub,
                                       time_limit=time_limit)
            jdd = compute_jdd(V, E, source,
                              lb=max(ecc, dp, ihtv), ub=ub,
                              time_limit=time_limit)
            jdd_plus = compute_jdd_plus(V, E, source,
                                         lb=jdd, ub=ub,
                                         time_limit=time_limit)

            max_cl = max(dp, ihtv_lp)
            jdd_gap = jdd - max_cl
            jdd_plus_gap = jdd_plus - max_cl

            w.writerow([
                name, len(V), len(E), tau,
                ecc, logb, dp, ihtv, ihtv_lp, jdd, jdd_plus,
                max_cl, jdd_gap, jdd_plus_gap,
            ])
            f.flush()
            elapsed = time.time() - t0
            results.append(dict(name=name, tau=tau, ecc=ecc, dp=dp,
                                ihtv=ihtv, ihtv_lp=ihtv_lp,
                                jdd=jdd, jdd_plus=jdd_plus,
                                max_cl=max_cl, jdd_gap=jdd_gap,
                                jdd_plus_gap=jdd_plus_gap))
            markers = []
            if jdd_gap > 0:  markers.append(f"JDD strict (+{jdd_gap})")
            if jdd_plus_gap > jdd_gap: markers.append(f"JDD+ strict (+{jdd_plus_gap})")
            tag = f"  {'  '.join(markers)}" if markers else ""
            print(f"d+={dp} IHTV_LP={ihtv_lp} JDD={jdd} JDD+={jdd_plus} "
                  f"tau={tau}{tag}  ({elapsed:.1f}s)")
    return results


# ---------------------------------------------------------------
# Experiment 3: Ablation (4-way config comparison)
# ---------------------------------------------------------------
def run_ablation(instances, out_path, time_limit):
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        header = ["instance", "n", "m", "tau"]
        for cname, _ in CONFIGS:
            header += [f"time_{cname}", f"ip_solves_{cname}"]
        w.writerow(header)
        results = []
        for i, (name, V, E, source) in enumerate(instances):
            print(f"  [{i+1}] {name} ...", end=" ", flush=True)
            row = [name, len(V), len(E)]
            tau = None
            times = {}
            for cname, cfg in CONFIGS:
                r = solve(V, E, source, ip_time_limit=time_limit, **cfg)
                if tau is None:
                    tau = r.tau
                row_tau = r.tau
                times[cname] = r.time_total
                # Count IP solves from binary search path length
                ip_solves = len(r.binary_search_path) if r.binary_search_path else 0
            row.insert(3, tau)
            for cname, cfg in CONFIGS:
                r2 = solve(V, E, source, ip_time_limit=time_limit, **cfg)
                row += [f"{r2.time_total:.3f}",
                        len(r2.binary_search_path) if r2.binary_search_path else 0]
            w.writerow(row)
            f.flush()
            results.append((name, tau, times))
            print(f"tau={tau}")
    return results


# ---------------------------------------------------------------
# Broom family witnesses (small supplement)
# ---------------------------------------------------------------
def run_broom_witnesses(out_path, time_limit=120):
    BROOMS = [(p, m) for p in range(2, 6) for m in range(3, 7)]
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["p", "m", "n", "tau", "dplus", "ihtv", "ihtv_lp",
                     "jdd", "jdd_plus", "max_cl", "gap"])
        for p, m in BROOMS:
            V, E = broom(p, m)
            source = 0
            tau = p + m  # exact by Slater
            dp = d_plus_bound(V, E, source)
            ihtv = ihtv_bound(V, E, source) or 0
            ihtv_lp = compute_ihtv_lp(V, E, source, lb=1, ub=tau+2,
                                       time_limit=time_limit)
            jdd = compute_jdd(V, E, source, lb=max(dp, ihtv),
                              ub=tau+2, time_limit=time_limit)
            jdd_plus = compute_jdd_plus(V, E, source, lb=jdd,
                                         ub=tau+2, time_limit=time_limit)
            max_cl = max(dp, ihtv_lp)
            gap = jdd - max_cl
            w.writerow([p, m, len(V), tau, dp, ihtv, ihtv_lp,
                        jdd, jdd_plus, max_cl, gap])
            print(f"  B({p},{m}): tau={tau} d+={dp} IHTV_LP={ihtv_lp} "
                  f"JDD={jdd} gap={gap}")


# ---------------------------------------------------------------
# Summary report
# ---------------------------------------------------------------
def write_summary(results_dir, main_results, jdd_results):
    path = os.path.join(results_dir, "summary.txt")
    with open(path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("  MBT Computational Study — Summary\n")
        f.write("=" * 60 + "\n\n")

        # Q1: Branch-disjunctive effect
        f.write("Q1: Does branch-disjunctive screening improve LBs?\n")
        f.write("-" * 50 + "\n")
        if main_results:
            improved = [(n, r) for n, r in main_results
                        if r.lb_disjunctive > r.lb_combinatorial]
            f.write(f"  Instances where lb_disj > lb_comb: {len(improved)}/{len(main_results)}\n")
            for n, r in improved:
                f.write(f"    {n}: lb_comb={r.lb_combinatorial} -> lb_disj={r.lb_disjunctive}\n")
            if not improved:
                f.write("  No improvement observed (expected for symmetric instances).\n")
        f.write("\n")

        # Q2: JDD improvement
        f.write("Q2: Does JDD improve over d+/IHTV_LP beyond brooms?\n")
        f.write("-" * 50 + "\n")
        if jdd_results:
            strict = [r for r in jdd_results if r["jdd_gap"] > 0]
            f.write(f"  Instances with JDD > max(d+, IHTV_LP): {len(strict)}/{len(jdd_results)}\n")
            for r in strict:
                f.write(f"    {r['name']}: JDD={r['jdd']}, max(d+,IHTV_LP)={r['max_cl']}, gap={r['jdd_gap']}\n")
            if not strict:
                f.write("  No strict improvement on standard benchmark.\n")
                f.write("  (Broom family provides the strict-improvement witnesses.)\n")
        f.write("\n")

        # Q3: Runtime overhead
        f.write("Q3: Runtime overhead of solving deg(s) LPs per target r?\n")
        f.write("-" * 50 + "\n")
        if main_results:
            for n, r in main_results:
                pct_disj = (r.time_disjunctive / r.time_total * 100
                            if r.time_total > 0 else 0)
                f.write(f"  {n}: disj={r.time_disjunctive:.3f}s / total={r.time_total:.3f}s "
                        f"({pct_disj:.0f}%)\n")
        f.write("\n")
        f.write("=" * 60 + "\n")
        f.write("See CSV files for full data.\n")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="Smoke test: 3 smallest instances only")
    ap.add_argument("--limit", type=int, default=None,
                    help="Run only the first N instances")
    ap.add_argument("--time-limit", type=int, default=300,
                    help="IP time limit per r (seconds)")
    ap.add_argument("--results-dir", default="results",
                    help="Directory for output CSVs")
    ap.add_argument("--skip-ablation", action="store_true",
                    help="Skip the 4-way ablation (saves 3x time)")
    args = ap.parse_args()

    if args.quick:
        args.limit = 3

    ensure_dir(args.results_dir)

    # Load instances once
    all_instances = list(build_24_benchmark())
    if args.limit:
        all_instances = all_instances[:args.limit]

    print(f"\n{'='*60}")
    print(f"  MBT Computational Study")
    print(f"  {len(all_instances)} instances, time_limit={args.time_limit}s")
    print(f"{'='*60}\n")

    # Experiment 1: Main benchmark
    print(f"[Experiment 1/4] Main benchmark (Haugland IP, full pipeline)")
    main_results = run_main_benchmark(
        all_instances,
        os.path.join(args.results_dir, "01_main_benchmark.csv"),
        args.time_limit,
    )
    print()

    # Experiment 2: JDD comparison
    print(f"[Experiment 2/4] JDD bound comparison")
    jdd_results = run_jdd_comparison(
        all_instances,
        os.path.join(args.results_dir, "02_jdd_comparison.csv"),
        args.time_limit,
    )
    print()

    # Experiment 3: Ablation
    if not args.skip_ablation:
        print(f"[Experiment 3/4] 4-way ablation")
        run_ablation(
            all_instances,
            os.path.join(args.results_dir, "03_ablation.csv"),
            args.time_limit,
        )
        print()
    else:
        print(f"[Experiment 3/4] Skipped (--skip-ablation)")

    # Experiment 4: Broom witnesses
    print(f"[Experiment 4/4] Broom strict-improvement witnesses")
    run_broom_witnesses(
        os.path.join(args.results_dir, "04_broom_witnesses.csv"),
    )
    print()

    # Summary
    summary_path = write_summary(args.results_dir, main_results, jdd_results)
    print(f"Summary written to {summary_path}")
    print(f"All CSVs in {args.results_dir}/")
    print(f"\nDone.")


if __name__ == "__main__":
    main()
