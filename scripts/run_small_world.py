"""Run the small-world (Watts-Strogatz) instances of Haugland 2024.

Use ``--n 1000`` to limit to the |V|=1000 subset, which is the
fastest. ``--n 10000`` will be slow.
"""
import os
import sys
import time
import argparse
import csv

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt.solver import solve
from mbt.graphs import watts_strogatz


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, choices=[1000, 10000])
    ap.add_argument("--output", default="results_small_world.csv")
    ap.add_argument("--time-limit", type=int, default=3600)
    ap.add_argument("--no-disjunctive", action="store_true")
    ap.add_argument("--no-callback", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    out = open(args.output, "w", newline="")
    writer = csv.writer(out)
    writer.writerow([
        "instance", "n", "m", "tau",
        "lb_comb", "lb_disj", "ub_greedy",
        "time_bounds", "time_disj", "time_ip", "time_total",
        "callback_calls", "callback_cuts",
    ])
    out.flush()

    total = 0
    for k in [4, 5, 6]:
        for beta_idx, beta in enumerate([0.1, 0.2, 0.3], start=1):
            for trial in [1, 2, 3]:
                if args.limit is not None and total >= args.limit:
                    return
                total += 1
                seed = trial * 100 + beta_idx
                V, E = watts_strogatz(args.n, k, beta=beta, seed=seed)
                name = f"SW-{args.n}-{k}-{beta_idx}-trial{trial}"
                print(f"[{total}] {name} ({len(V)} vertices, {len(E)} edges)")
                result = solve(
                    V, E, 0,
                    use_disjunctive=not args.no_disjunctive,
                    use_facet_callback=not args.no_callback,
                    ip_time_limit=args.time_limit,
                )
                writer.writerow([
                    name, result.n, result.m, result.tau,
                    result.lb_combinatorial, result.lb_disjunctive,
                    result.ub_greedy,
                    f"{result.time_bounds:.3f}",
                    f"{result.time_disjunctive:.3f}",
                    f"{result.time_ip:.3f}",
                    f"{result.time_total:.3f}",
                    result.callback_stats.get("total_calls", 0),
                    result.callback_stats.get("total_cuts", 0),
                ])
                out.flush()
                print(f"   -> tau = {result.tau} (time={result.time_total:.2f}s)")
    out.close()
    print(f"Done; results in {args.output}")


if __name__ == "__main__":
    main()
