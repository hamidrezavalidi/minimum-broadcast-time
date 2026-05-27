"""Run the 24-instance core benchmark and write a results table."""
import os
import sys
import time
import argparse
import csv

# Allow running from repo root.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt.graphs import load_edge_list
from mbt.solver import solve
from instances.generate import build_24_benchmark


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="results_24_benchmark.csv",
                    help="output CSV path")
    ap.add_argument("--time-limit", type=int, default=600,
                    help="IP time limit per r (seconds)")
    ap.add_argument("--no-disjunctive", action="store_true",
                    help="disable disjunctive cut preprocessing")
    ap.add_argument("--no-callback", action="store_true",
                    help="disable (13a)/(13b) facet callback")
    ap.add_argument("--limit", type=int, default=None,
                    help="run only the first N instances")
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    out = open(args.output, "w", newline="")
    writer = csv.writer(out)
    writer.writerow([
        "instance", "n", "m", "tau",
        "lb_ecc", "lb_log", "lb_ihtv", "lb_dplus", "lb_comb", "lb_disj",
        "ub_greedy", "time_bounds", "time_disj", "time_ip", "time_total",
        "callback_calls", "callback_cuts", "ip_status",
    ])
    out.flush()

    total = 0
    for name, V, E, source in build_24_benchmark():
        if args.limit is not None and total >= args.limit:
            break
        total += 1
        print(f"[{total}/24] {name} ({len(V)} vertices, {len(E)} edges)")
        result = solve(
            V, E, source,
            use_disjunctive=not args.no_disjunctive,
            use_facet_callback=not args.no_callback,
            ip_time_limit=args.time_limit,
            verbose=args.verbose,
        )
        writer.writerow([
            name, result.n, result.m, result.tau,
            result.lb_ecc, result.lb_log, result.lb_ihtv,
            result.lb_dplus, result.lb_combinatorial,
            result.lb_disjunctive, result.ub_greedy,
            f"{result.time_bounds:.3f}", f"{result.time_disjunctive:.3f}",
            f"{result.time_ip:.3f}", f"{result.time_total:.3f}",
            result.callback_stats.get("total_calls", 0),
            result.callback_stats.get("total_cuts", 0),
            result.ip_status,
        ])
        out.flush()
        print(f"   -> tau = {result.tau} "
              f"(lb_comb={result.lb_combinatorial}, lb_disj={result.lb_disjunctive}, "
              f"total time={result.time_total:.2f}s)")
    out.close()
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
