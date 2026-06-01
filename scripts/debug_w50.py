#!/usr/bin/env python3
"""
Debug the W_50 IP discrepancy.

The reviewer's theorem says tau(W_n, hub) = min{k : n <= k^2-k+1}.
For n=50, this gives tau=8 (since 43 < 50 <= 57).
But our IP returns tau=7 (claiming obj=50 at r=7).

Either:
(a) The math is wrong.
(b) The formulation is wrong (missing constraint).

This script extracts Gurobi's claimed schedule at r=7 and SIMULATES it,
checking whether it's actually a valid broadcast in W_50.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import gurobipy as gp
from gurobipy import GRB
from mbt.haugland import build_haugland_ip


def wheel(n_cycle):
    V = list(range(n_cycle + 1))
    E = [(0, i) for i in range(1, n_cycle + 1)]
    for i in range(1, n_cycle):
        E.append((i, i + 1))
    E.append((n_cycle, 1))
    return V, E


def simulate_schedule(V, E, source, schedule, r):
    """Simulate the schedule and verify it's a valid broadcast.

    schedule: list of (u, v, k) tuples meaning 'u called v at round k'.

    Returns (is_valid, informed_set, violations)
    """
    from collections import defaultdict

    # Index by round
    by_round = defaultdict(list)
    for (u, v, k) in schedule:
        by_round[k].append((u, v))

    informed = {source}
    informed_at_round = {source: 0}
    violations = []

    # Build adjacency
    N = {v: set() for v in V}
    for u, v in E:
        N[u].add(v)
        N[v].add(u)

    for k in range(1, r + 1):
        calls_this_round = by_round[k]

        # Check: each vertex calls at most one neighbor
        callers = [u for (u, v) in calls_this_round]
        for c in set(callers):
            if callers.count(c) > 1:
                violations.append(f"R{k}: vertex {c} makes {callers.count(c)} calls (max 1)")

        # Check: each callee is called at most once total (not just this round)
        # (We'll check this after the full simulation.)

        new_informed = set()
        for (u, v) in calls_this_round:
            # Check caller is informed before this round
            if u not in informed:
                violations.append(f"R{k}: {u} (uninformed) called {v}")
            elif informed_at_round.get(u, r+1) >= k:
                violations.append(f"R{k}: {u} just informed this round, can't call yet")

            # Check edge exists
            if v not in N[u]:
                violations.append(f"R{k}: edge ({u},{v}) does not exist in G")

            # Check callee not already informed
            if v in informed or v in new_informed:
                violations.append(f"R{k}: {v} called by {u} but already informed")

            new_informed.add(v)

        # Update informed set
        for v in new_informed:
            informed.add(v)
            informed_at_round[v] = k

    return len(violations) == 0, informed, violations


def main():
    n_cycle = 50
    r = 7
    V, E = wheel(n_cycle)
    source = 0

    print(f"W_{n_cycle}: n={len(V)}, m={len(E)}, source={source}")
    print(f"Solving IP at r={r}...")

    model, x, info = build_haugland_ip(V, E, source, r, integer=True, silent=False)
    model.Params.TimeLimit = 600  # 10 min should be plenty
    model.Params.MIPGap = 0  # exact
    model.optimize()

    print(f"\nIP status: {model.status}")
    if model.status != GRB.OPTIMAL:
        print("IP did not solve to optimality")
        return

    obj = model.objVal
    print(f"Objective: {obj}")
    print(f"Expected for tau<=r: {len(V) - 1} = {len(V) - 1}")

    if obj < len(V) - 1 - 0.5:
        print(f"IP says obj < n-1, so r={r} is infeasible. Mathematical formula confirmed.")
        return

    # Extract schedule
    schedule = []
    for (u, v, k), var in x.items():
        if var.X > 0.5:
            schedule.append((u, v, k))

    print(f"\nIP claims a schedule with {len(schedule)} calls completing at r={r}")
    print(f"(Expected n-1 = {len(V) - 1} calls if every vertex informed once)")

    # Sort by round and show
    print("\nSchedule (by round):")
    from collections import defaultdict
    by_round = defaultdict(list)
    for (u, v, k) in schedule:
        by_round[k].append((u, v))
    for k in sorted(by_round.keys()):
        calls = by_round[k]
        print(f"  Round {k}: {len(calls)} calls")
        if len(calls) <= 20:
            for u, v in calls:
                print(f"    {u} -> {v}")
        else:
            for u, v in calls[:5]:
                print(f"    {u} -> {v}")
            print(f"    ... ({len(calls)-5} more)")

    # Simulate
    print("\nSimulating schedule to check validity...")
    is_valid, informed, violations = simulate_schedule(V, E, source, schedule, r)

    print(f"  Total informed: {len(informed)} / {len(V)}")
    if informed != set(V):
        missing = set(V) - informed
        print(f"  Missing vertices: {sorted(missing)[:10]}{'...' if len(missing) > 10 else ''}")

    if is_valid:
        print("  VALID broadcast schedule!")
        print("\n*** CONCLUSION: The formulation is correct; the math argument is wrong.")
    else:
        print(f"  INVALID: {len(violations)} violations found")
        for v in violations[:20]:
            print(f"    {v}")
        if len(violations) > 20:
            print(f"    ... ({len(violations)-20} more)")
        print("\n*** CONCLUSION: The formulation is missing a constraint.")


if __name__ == "__main__":
    main()
