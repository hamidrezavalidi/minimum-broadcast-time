#!/usr/bin/env python3
"""
Test JDD on larger wheels W_n where the gap tau > d+ should appear.

Expected behavior (from the corrected wheel theorem):
  tau(W_n, hub) = ceil((1+sqrt(4n-3))/2)  ~ Theta(sqrt(n))
  d+(W_n, hub)  = ceil(log2(n+1))         ~ Theta(log n)

For n >= ~22 (cycle vertices), tau > d+ strictly.
Question: does JDD = tau (great!) or JDD = d+ (weak)?
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from mbt.bounds import d_plus_bound, ihtv_bound, eccentricity_bound
from mbt.jdd import compute_jdd, compute_ihtv_lp
from mbt.solver import solve


def wheel(n_cycle):
    """W_n: cycle of length n_cycle + hub (vertex 0).
    Total n_cycle + 1 vertices. Source = hub = vertex 0."""
    V = list(range(n_cycle + 1))
    E = [(0, i) for i in range(1, n_cycle + 1)]
    for i in range(1, n_cycle):
        E.append((i, i + 1))
    E.append((n_cycle, 1))
    return V, E


def predicted_tau(n_cycle):
    """Predicted broadcast time from the wheel theorem."""
    return math.ceil((1 + math.sqrt(4 * n_cycle - 3)) / 2)


def predicted_dplus(n_cycle):
    """Predicted d+ from binomial condition."""
    return math.ceil(math.log2(n_cycle + 2))  # n+1 vertices total, +1 for hub


print(f"{'n_cycle':>8} {'n':>5} {'pred_tau':>9} {'pred_d+':>9} "
      f"{'tau':>5} {'d+':>5} {'IHTV_LP':>8} {'JDD':>5} {'gap_JDD-d+':>11}")
print("-" * 80)

for n_cycle in [15, 20, 25, 30, 40, 50]:
    V, E = wheel(n_cycle)
    n = len(V)
    p_tau = predicted_tau(n_cycle)
    p_dp = predicted_dplus(n_cycle)
    r = solve(V, E, 0, ip_time_limit=3600, silent=True)
    tau = r.tau
    dp = d_plus_bound(V, E, 0)
    ihtv = ihtv_bound(V, E, 0) or 0
    ihtv_lp = compute_ihtv_lp(V, E, 0, lb=1, ub=tau + 2, time_limit=3600)
    ecc = eccentricity_bound(V, E, 0)
    jdd = compute_jdd(V, E, 0, lb=max(ecc, dp, ihtv),
                      ub=tau + 2, time_limit=3600)
    gap = jdd - dp
    print(f"W_{n_cycle:<6} {n:>5} {p_tau:>9} {p_dp:>9} "
          f"{tau:>5} {dp:>5} {ihtv_lp:>8} {jdd:>5} {gap:>11}")
