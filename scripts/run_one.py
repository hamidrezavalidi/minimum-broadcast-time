"""Solve a single instance loaded from an edge-list file."""
import os
import sys
import argparse
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from mbt.graphs import load_edge_list
from mbt.solver import solve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("edges", help="path to edge-list file")
    ap.add_argument("--source", type=int, default=None,
                    help="source vertex; default = vertex 0 or the .src file")
    ap.add_argument("--time-limit", type=int, default=300)
    ap.add_argument("--no-disjunctive", action="store_true")
    ap.add_argument("--no-callback", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    V, E = load_edge_list(args.edges)
    if args.source is None:
        src_path = os.path.splitext(args.edges)[0] + ".src"
        if os.path.exists(src_path):
            args.source = int(open(src_path).read().strip())
        else:
            args.source = V[0]

    print(f"Graph: n={len(V)}, m={len(E)}, source={args.source}")
    result = solve(
        V, E, args.source,
        use_disjunctive=not args.no_disjunctive,
        use_facet_callback=not args.no_callback,
        ip_time_limit=args.time_limit,
        verbose=args.verbose,
    )
    print(f"tau = {result.tau}")
    print(f"  lb_comb = {result.lb_combinatorial} (ecc={result.lb_ecc}, "
          f"log={result.lb_log}, ihtv={result.lb_ihtv}, d+={result.lb_dplus})")
    print(f"  lb_disj = {result.lb_disjunctive}")
    print(f"  ub_greedy = {result.ub_greedy}")
    print(f"  time: bounds={result.time_bounds:.3f}s, "
          f"disj={result.time_disjunctive:.3f}s, ip={result.time_ip:.3f}s, "
          f"total={result.time_total:.3f}s")
    print(f"  callback: {result.callback_stats}")


if __name__ == "__main__":
    main()
