"""Compare four solver configurations on a small instance subset.

The four configurations are:
  bare        : no disjunctive, no callback
  +disj       : disjunctive cut preprocessing only
  +callback   : (13a)/(13b) facet callback only
  full        : both
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt.solver import solve
from instances.generate import build_24_benchmark


CONFIGS = [
    ("bare", dict(use_disjunctive=False, use_facet_callback=False)),
    ("+disj", dict(use_disjunctive=True, use_facet_callback=False)),
    ("+callback", dict(use_disjunctive=False, use_facet_callback=True)),
    ("full", dict(use_disjunctive=True, use_facet_callback=True)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--time-limit", type=int, default=300)
    args = ap.parse_args()

    print(f"{'instance':<14} {'n':>4} {'m':>5} {'tau':>5} "
          + " ".join(f"{name:>11}" for name, _ in CONFIGS))
    total = 0
    for name, V, E, source in build_24_benchmark():
        if args.limit is not None and total >= args.limit:
            break
        total += 1
        row_times = []
        tau = None
        for cfg_name, cfg in CONFIGS:
            r = solve(V, E, source, ip_time_limit=args.time_limit, **cfg)
            row_times.append(f"{r.time_total:>11.3f}")
            if tau is None:
                tau = r.tau
            else:
                if r.tau != tau:
                    row_times[-1] = f"!!{r.tau}"
        print(f"{name:<14} {len(V):>4} {len(E):>5} {tau:>5} " + " ".join(row_times))


if __name__ == "__main__":
    main()
