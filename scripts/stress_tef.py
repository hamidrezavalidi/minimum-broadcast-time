#!/usr/bin/env python3
"""
Dominance + validity stress test for the TEF bound (Gurobi).

Checks, on random connected graphs (trees and graphs with cycles), that
    tau >= TEF >= JDD+   and   TEF >= JDD,
i.e. that TEF is a valid lower bound and dominates JDD and JDD+. Prints the
number of violations (expected: 0).

Usage:
    PYTHONPATH=. python scripts/stress_tef.py [n_trials] [seed]
"""
import os, sys, random

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt.graphs import is_connected
from mbt.bounds import eccentricity_bound, d_plus_bound, ihtv_bound
from mbt.jdd import compute_jdd, compute_jdd_plus
from mbt.tef import compute_tef, compute_tef_exact


def random_connected(n, rng):
    V = list(range(n)); perm = V[:]; rng.shuffle(perm)
    E = [(perm[i], perm[rng.randint(0, i - 1)]) for i in range(1, n)]
    for _ in range(rng.randint(0, n)):
        a, b = rng.sample(V, 2); E.append((min(a, b), max(a, b)))
    E = sorted(set((min(u, v), max(u, v)) for u, v in E if u != v))
    return V, E


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rng = random.Random(seed)
    viol_jdd = viol_jddp = viol_valid = done = 0
    for _ in range(trials):
        n = rng.randint(5, 11)
        V, E = random_connected(n, rng)
        s = rng.choice(V)
        if not is_connected(V, E, s):
            continue
        done += 1
        lb0 = max(eccentricity_bound(V, E, s), d_plus_bound(V, E, s),
                  ihtv_bound(V, E, s) or 0)
        tau = compute_tef_exact(V, E, s, lb=lb0, ub=lb0 + 6)
        ub = tau + 1
        jdd = compute_jdd(V, E, s, lb=1, ub=ub)
        jddp = compute_jdd_plus(V, E, s, lb=1, ub=ub)
        tef = compute_tef(V, E, s, lb=1, ub=ub)
        viol_jdd += (tef < jdd)
        viol_jddp += (tef < jddp)
        viol_valid += (tef > tau)
    print(f"random trials: {done}")
    print(f"  TEF < JDD  (dominance violations): {viol_jdd}")
    print(f"  TEF < JDD+ (dominance violations): {viol_jddp}")
    print(f"  TEF > tau  (validity  violations): {viol_valid}")
    ok = (viol_jdd == viol_jddp == viol_valid == 0)
    print("  RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
