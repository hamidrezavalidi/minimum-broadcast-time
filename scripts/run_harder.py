#!/usr/bin/env python3
"""
Harder-instance runner: scaled-up graph families + rewired Watts-Strogatz + larger RGGs.

Designed to fit within ~1 hour on a modern machine with an academic Gurobi license.

Usage (from the mbt-haugland/ directory):

    python scripts/run_harder.py                   # full run (~45-60 min)
    python scripts/run_harder.py --quick            # 5 smallest only (~2-5 min)
    python scripts/run_harder.py --tier 1           # tier 1 only (small-medium, ~10 min)
    python scripts/run_harder.py --tier 2           # tiers 1+2 (medium, ~30 min)
    python scripts/run_harder.py --tier 3           # all tiers (full, ~60 min)

Outputs (written to results_harder/):
    01_harder_benchmark.csv    - tau, all bounds, timings, callback stats
    02_harder_jdd.csv          - JDD/JDD+ vs d+/IHTV_LP comparison
    summary_harder.txt         - human-readable summary
"""
import os
import sys
import time
import csv
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt.graphs import (
    hypercube, de_bruijn, shuffle_exchange, harary,
    cube_connected_cycles, watts_strogatz, random_geometric,
    is_connected, adjacency,
)
from mbt.bounds import eccentricity_bound, log_bound, ihtv_bound, d_plus_bound
from mbt.jdd import compute_ihtv_lp, compute_jdd, compute_jdd_plus
from mbt.solver import solve
from instances.generate import relabel


# ---------------------------------------------------------------------------
# Instance definitions, organized by tier (easiest -> hardest)
# ---------------------------------------------------------------------------

def build_harder_instances():
    """Yield (tier, name, V, E, source) for progressively harder instances."""

    # ---------------------------------------------------------------
    # TIER 1: Scaled-up core families (n ~ 64-160)
    # These should solve in seconds to a few minutes each.
    # ---------------------------------------------------------------

    # Hypercubes Q_6, Q_7
    for d in [6, 7]:
        V, E = hypercube(d)
        yield (1, f"Q_{d}", V, E, 0)

    # De Bruijn dB(2,7), dB(2,8)
    for k in [7, 8]:
        V, E = de_bruijn(k)
        yield (1, f"dB(2,{k})", V, E, 0)

    # Shuffle-exchange SE_6, SE_7
    for k in [6, 7]:
        V, E = shuffle_exchange(k)
        yield (1, f"SE_{k}", V, E, 0)

    # Harary H_4_60, H_4_80, H_4_100
    for n in [60, 80, 100]:
        V, E = harary(4, n)
        yield (1, f"H_4_{n}", V, E, 0)

    # Cube-connected cycles CCC_5 (n = 5 * 32 = 160)
    V, E = cube_connected_cycles(5)
    V, E, src = relabel(V, E, (0, 0))
    yield (1, "CCC_5", V, E, src)

    # Watts-Strogatz ring lattices (no rewiring) - bigger
    for n, k in [(60, 4), (80, 6), (100, 4)]:
        V, E = watts_strogatz(n, k, beta=0.0)
        yield (1, f"WS_{n}_{k}", V, E, 0)

    # RGG at moderate sizes
    for n in [48, 64]:
        V, E = random_geometric(n, seed=42)
        if is_connected(V, E, 0):
            yield (1, f"RGG_{n}", V, E, 0)

    # ---------------------------------------------------------------
    # TIER 2: Rewired Watts-Strogatz (irregular, potential JDD wins)
    #         + larger RGGs + bigger Harary/CCC
    # ---------------------------------------------------------------

    # Rewired Watts-Strogatz — these break symmetry and may expose
    # gaps between d+ and JDD
    for n, k, beta, seed in [
        (40, 4, 0.1, 1), (40, 4, 0.2, 1), (40, 4, 0.3, 1),
        (60, 4, 0.1, 1), (60, 4, 0.2, 1), (60, 4, 0.3, 1),
        (60, 6, 0.1, 1), (60, 6, 0.2, 1),
        (80, 4, 0.1, 1), (80, 4, 0.2, 1),
        (80, 6, 0.1, 1), (80, 6, 0.2, 1),
        (100, 4, 0.1, 1), (100, 4, 0.2, 1),
        (100, 6, 0.1, 1),
    ]:
        V, E = watts_strogatz(n, k, beta=beta, seed=seed)
        if is_connected(V, E, 0):
            yield (2, f"WS_{n}_{k}_b{beta}_s{seed}", V, E, 0)

    # Larger RGGs
    for n, seed in [(80, 42), (100, 42), (100, 7), (128, 42)]:
        V, E = random_geometric(n, seed=seed)
        if is_connected(V, E, 0):
            yield (2, f"RGG_{n}_s{seed}", V, E, 0)

    # Harary with higher connectivity
    for k, n in [(4, 150), (4, 200), (6, 60), (6, 80), (6, 100)]:
        V, E = harary(k, n)
        yield (2, f"H_{k}_{n}", V, E, 0)

    # ---------------------------------------------------------------
    # TIER 3: Large instances (n ~ 200-500)
    # These may need full IP time limits and test scaling.
    # ---------------------------------------------------------------

    # Hypercube Q_8 (n=256)
    V, E = hypercube(8)
    yield (3, "Q_8", V, E, 0)

    # De Bruijn dB(2,9) (n=512)
    V, E = de_bruijn(9)
    yield (3, "dB(2,9)", V, E, 0)

    # SE_8 (n=256)
    V, E = shuffle_exchange(8)
    yield (3, "SE_8", V, E, 0)

    # Harary H_4_300
    V, E = harary(4, 300)
    yield (3, "H_4_300", V, E, 0)

    # Larger rewired WS
    for n, k, beta, seed in [
        (200, 4, 0.1, 1), (200, 4, 0.2, 1),
        (200, 6, 0.1, 1),
        (300, 4, 0.1, 1),
    ]:
        V, E = watts_strogatz(n, k, beta=beta, seed=seed)
        if is_connected(V, E, 0):
            yield (3, f"WS_{n}_{k}_b{beta}_s{seed}", V, E, 0)

    # Larger RGGs
    for n, seed in [(200, 42), (300, 42)]:
        V, E = random_geometric(n, seed=seed)
        if is_connected(V, E, 0):
            yield (3, f"RGG_{n}_s{seed}", V, E, 0)


# ---------------------------------------------------------------------------
# Experiment runners
# ---------------------------------------------------------------------------

def run_benchmark(instances, out_path, ip_time_limit, disj_time_limit):
    """Main benchmark: solve each instance, record tau + bounds + timing."""
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "tier", "instance", "n", "m", "tau",
            "lb_ecc", "lb_log", "lb_ihtv", "lb_dplus", "lb_comb",
            "lb_disj", "ub_greedy",
            "time_bounds", "time_disj", "time_ip", "time_total",
            "callback_calls", "callback_cuts", "ip_status", "notes",
        ])
        results = []
        for i, (tier, name, V, E, source) in enumerate(instances):
            n, m = len(V), len(E)
            print(f"  [{i+1}] {name} (n={n}, m={m}, tier={tier}) ...",
                  end=" ", flush=True)
            try:
                r = solve(V, E, source,
                          ip_time_limit=ip_time_limit,
                          disjunctive_time_limit=disj_time_limit)
                w.writerow([
                    tier, name, r.n, r.m, r.tau,
                    r.lb_ecc, r.lb_log, r.lb_ihtv, r.lb_dplus,
                    r.lb_combinatorial, r.lb_disjunctive, r.ub_greedy,
                    f"{r.time_bounds:.3f}", f"{r.time_disjunctive:.3f}",
                    f"{r.time_ip:.3f}", f"{r.time_total:.3f}",
                    r.callback_stats.get("total_calls", 0),
                    r.callback_stats.get("total_cuts", 0),
                    r.ip_status, r.notes,
                ])
                f.flush()
                results.append((tier, name, r))
                status = "OK" if r.notes == "" or "closed" in r.notes else r.notes
                print(f"tau={r.tau}  lb={r.lb_combinatorial} disj={r.lb_disjunctive} "
                      f"ub={r.ub_greedy}  ({r.time_total:.1f}s) [{status}]")
            except Exception as e:
                w.writerow([tier, name, n, m, "ERR",
                            "", "", "", "", "", "", "",
                            "", "", "", "", "", "", "", str(e)])
                f.flush()
                results.append((tier, name, None))
                print(f"ERROR: {e}")
    return results


def run_jdd_comparison(instances, out_path, ip_time_limit):
    """JDD bound comparison for each instance."""
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "tier", "instance", "n", "m", "tau",
            "ecc", "log", "dplus", "ihtv", "ihtv_lp", "jdd", "jdd_plus",
            "max_classical", "jdd_gap", "jdd_plus_gap", "time",
        ])
        results = []
        for i, (tier, name, V, E, source) in enumerate(instances):
            print(f"  [{i+1}] {name} ...", end=" ", flush=True)
            t0 = time.time()
            try:
                ecc = eccentricity_bound(V, E, source)
                logb = log_bound(V, E, source)
                ihtv = ihtv_bound(V, E, source) or 0
                dp = d_plus_bound(V, E, source)

                r = solve(V, E, source, ip_time_limit=ip_time_limit)
                tau = r.tau
                ub = tau + 2

                ihtv_lp = compute_ihtv_lp(V, E, source, lb=1, ub=ub,
                                           time_limit=ip_time_limit)
                jdd = compute_jdd(V, E, source,
                                  lb=max(ecc, dp, ihtv), ub=ub,
                                  time_limit=ip_time_limit)
                jdd_plus = compute_jdd_plus(V, E, source,
                                             lb=jdd, ub=ub,
                                             time_limit=ip_time_limit)

                max_cl = max(dp, ihtv_lp)
                jdd_gap = jdd - max_cl
                jdd_plus_gap = jdd_plus - max_cl
                elapsed = time.time() - t0

                w.writerow([
                    tier, name, len(V), len(E), tau,
                    ecc, logb, dp, ihtv, ihtv_lp, jdd, jdd_plus,
                    max_cl, jdd_gap, jdd_plus_gap, f"{elapsed:.1f}",
                ])
                f.flush()
                results.append(dict(tier=tier, name=name, tau=tau, ecc=ecc,
                                    dp=dp, ihtv=ihtv, ihtv_lp=ihtv_lp,
                                    jdd=jdd, jdd_plus=jdd_plus,
                                    max_cl=max_cl, jdd_gap=jdd_gap,
                                    jdd_plus_gap=jdd_plus_gap))
                markers = []
                if jdd_gap > 0:
                    markers.append(f"JDD STRICT (+{jdd_gap})")
                if jdd_plus_gap > jdd_gap:
                    markers.append(f"JDD+ STRICT (+{jdd_plus_gap})")
                tag = f"  *** {'  '.join(markers)} ***" if markers else ""
                print(f"d+={dp} IHTV_LP={ihtv_lp} JDD={jdd} JDD+={jdd_plus} "
                      f"tau={tau}{tag}  ({elapsed:.1f}s)")
            except Exception as e:
                elapsed = time.time() - t0
                w.writerow([tier, name, len(V), len(E), "ERR",
                            "", "", "", "", "", "", "",
                            "", "", "", f"{elapsed:.1f}"])
                f.flush()
                results.append(dict(tier=tier, name=name, error=str(e)))
                print(f"ERROR: {e}  ({elapsed:.1f}s)")
    return results


def write_summary(results_dir, bench_results, jdd_results):
    path = os.path.join(results_dir, "summary_harder.txt")
    with open(path, "w") as f:
        f.write("=" * 65 + "\n")
        f.write("  MBT Harder Instances — Summary\n")
        f.write("=" * 65 + "\n\n")

        # Benchmark overview
        f.write("BENCHMARK OVERVIEW\n")
        f.write("-" * 50 + "\n")
        solved = [(t, n, r) for t, n, r in bench_results if r is not None]
        f.write(f"  Instances attempted: {len(bench_results)}\n")
        f.write(f"  Instances solved:    {len(solved)}\n")
        if solved:
            closed_by_bounds = [(t, n, r) for t, n, r in solved
                                if r.notes and "closed" in r.notes]
            f.write(f"  Closed by bounds alone: {len(closed_by_bounds)}\n")
            disj_helped = [(t, n, r) for t, n, r in solved
                           if r.lb_disjunctive > r.lb_combinatorial]
            f.write(f"  Disjunctive cut improved LB: {len(disj_helped)}/{len(solved)}\n")
            for t, n, r in disj_helped:
                f.write(f"    {n}: lb_comb={r.lb_combinatorial} -> "
                        f"lb_disj={r.lb_disjunctive}\n")
            cb_used = [(t, n, r) for t, n, r in solved
                       if r.callback_stats.get("total_cuts", 0) > 0]
            f.write(f"  Facet callback added cuts: {len(cb_used)}/{len(solved)}\n")
            for t, n, r in cb_used:
                f.write(f"    {n}: {r.callback_stats['total_cuts']} cuts "
                        f"in {r.callback_stats['total_calls']} calls\n")
        f.write("\n")

        # JDD analysis
        f.write("JDD BOUND ANALYSIS\n")
        f.write("-" * 50 + "\n")
        if jdd_results:
            valid = [r for r in jdd_results if "error" not in r]
            strict_jdd = [r for r in valid if r.get("jdd_gap", 0) > 0]
            strict_jddp = [r for r in valid
                           if r.get("jdd_plus_gap", 0) > r.get("jdd_gap", 0)]
            f.write(f"  Instances compared: {len(valid)}\n")
            f.write(f"  JDD > max(d+, IHTV_LP): {len(strict_jdd)}/{len(valid)}\n")
            for r in strict_jdd:
                f.write(f"    {r['name']}: JDD={r['jdd']} vs "
                        f"max(d+,IHTV_LP)={r['max_cl']} "
                        f"(gap={r['jdd_gap']}, tau={r['tau']})\n")
            f.write(f"  JDD+ > JDD: {len(strict_jddp)}/{len(valid)}\n")
            for r in strict_jddp:
                f.write(f"    {r['name']}: JDD+={r['jdd_plus']} vs "
                        f"JDD={r['jdd']} (gap={r['jdd_plus_gap']})\n")

            # Where does d+ match tau?
            dp_exact = [r for r in valid if r["dp"] == r["tau"]]
            f.write(f"\n  d+ = tau (exact): {len(dp_exact)}/{len(valid)}\n")
            # Where is there a gap between lb_comb and tau?
            gap_instances = [r for r in valid
                             if max(r["ecc"], r["dp"], r.get("ihtv", 0))
                             < r["tau"]]
            f.write(f"  Instances with lb_comb < tau (gap to close): "
                    f"{len(gap_instances)}/{len(valid)}\n")
            for r in gap_instances:
                lb = max(r["ecc"], r["dp"], r.get("ihtv", 0))
                f.write(f"    {r['name']}: lb_comb={lb}, tau={r['tau']}, "
                        f"gap={r['tau'] - lb}\n")
        f.write("\n")

        # Timing summary by tier
        f.write("TIMING BY TIER\n")
        f.write("-" * 50 + "\n")
        if solved:
            for tier in [1, 2, 3]:
                tier_results = [(n, r) for t, n, r in solved if t == tier]
                if not tier_results:
                    continue
                times = [r.time_total for _, r in tier_results]
                f.write(f"  Tier {tier}: {len(tier_results)} instances, "
                        f"min={min(times):.2f}s, max={max(times):.2f}s, "
                        f"total={sum(times):.1f}s\n")
        f.write("\n" + "=" * 65 + "\n")
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--quick", action="store_true",
                    help="Run only 5 smallest instances as a sanity check")
    ap.add_argument("--tier", type=int, default=3, choices=[1, 2, 3],
                    help="Max tier to include (1=small, 2=medium, 3=all)")
    ap.add_argument("--ip-time-limit", type=int, default=180,
                    help="Per-r IP time limit in seconds (default 180)")
    ap.add_argument("--disj-time-limit", type=int, default=60,
                    help="Per-branch disjunctive LP time limit (default 60)")
    ap.add_argument("--results-dir", default="results_harder",
                    help="Output directory")
    ap.add_argument("--skip-jdd", action="store_true",
                    help="Skip JDD comparison (just do main benchmark)")
    args = ap.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    # Collect instances up to the requested tier
    all_instances = [(t, n, V, E, s)
                     for t, n, V, E, s in build_harder_instances()
                     if t <= args.tier]

    if args.quick:
        all_instances = all_instances[:5]

    print(f"\n{'='*65}")
    print(f"  MBT Harder Instances")
    print(f"  {len(all_instances)} instances, tier <= {args.tier}")
    print(f"  IP time limit = {args.ip_time_limit}s, "
          f"disj time limit = {args.disj_time_limit}s")
    print(f"{'='*65}\n")

    # Experiment 1: Main benchmark
    print("[Experiment 1] Main benchmark (full pipeline)")
    bench_results = run_benchmark(
        all_instances,
        os.path.join(args.results_dir, "01_harder_benchmark.csv"),
        args.ip_time_limit,
        args.disj_time_limit,
    )
    print()

    # Experiment 2: JDD comparison
    jdd_results = []
    if not args.skip_jdd:
        print("[Experiment 2] JDD bound comparison")
        jdd_results = run_jdd_comparison(
            all_instances,
            os.path.join(args.results_dir, "02_harder_jdd.csv"),
            args.ip_time_limit,
        )
        print()
    else:
        print("[Experiment 2] Skipped (--skip-jdd)\n")

    # Summary
    summary_path = write_summary(args.results_dir, bench_results, jdd_results)
    print(f"Summary written to {summary_path}")
    print(f"All CSVs in {args.results_dir}/")
    print(f"\nDone.")


if __name__ == "__main__":
    main()
