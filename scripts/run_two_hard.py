#!/usr/bin/env python3
"""Re-run the two n=1000 instances that hit the 300s time limit, with 1-hour limit."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from mbt.graphs import watts_strogatz
from mbt.solver import solve

INSTANCES = [
    ("WS_1000_4_b0.2_s1", 1000, 4, 0.2, 1),
    ("WS_1000_6_b0.1_s1", 1000, 6, 0.1, 1),
]

TIME_LIMIT = 3600  # 1 hour per candidate r

for name, n, k, beta, seed in INSTANCES:
    V, E = watts_strogatz(n, k, beta=beta, seed=seed)
    print(f"\n{'='*60}")
    print(f"  {name} (n={n}, m={len(E)}, time_limit={TIME_LIMIT}s)")
    print(f"{'='*60}")

    for label, cfg in [
        ("bare",  dict(use_disjunctive=False, use_facet_callback=False)),
        ("full",  dict(use_disjunctive=True,  use_facet_callback=True)),
    ]:
        t0 = time.time()
        r = solve(V, E, 0, ip_time_limit=TIME_LIMIT, verbose=True, **cfg)
        elapsed = time.time() - t0
        print(f"\n  [{label}] tau={r.tau}  time={elapsed:.1f}s  "
              f"cuts={r.callback_stats.get('total_cuts',0)}  "
              f"status={r.ip_status}  notes={r.notes}")
    print()
