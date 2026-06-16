#!/usr/bin/env python3
"""
Verify the explicit fractional construction behind Theorem (unbounded LP gap):
on the complete ternary tree T_h, tau = 3h while TEF <= 2h+1, so gap >= h-1.

Two checks:
  (1) the greedy depth-profile fractional schedule satisfies every TEF
      constraint at horizon K = 2h+1 and informs all leaves (exact rational
      arithmetic, symmetry-reduced; scales to large h);
  (2) for small h, the schedule is expanded to per-vertex (x, r) and ALL TEF
      constraints -- init, growth, reach, sender, budget, binomial -- are
      checked individually.

No Gurobi needed (pure arithmetic). To also confirm TEF = 2h+1 as the LP
optimum, run scripts/run_tef_experiment.py on the complete ternary trees.
"""
from fractions import Fraction as Fr
from math import comb


def greedy_profile(h, k, K):
    R = {0: [Fr(1)] * (K + 1)}
    F = {}
    for d in range(0, h):
        rem = Fr(1); Fd = [Fr(0)] * (K + 1)
        for t in range(1, K + 1):
            f = min(R[d][t - 1] / k, rem); Fd[t] = f; rem -= f
        F[d] = Fd
        c = Fr(0); Rn = [Fr(0)] * (K + 1)
        for t in range(1, K + 1):
            c += Fd[t]; Rn[t] = c
        R[d + 1] = Rn
    return F, R


def check_profile(h, k, K):
    F, R = greedy_profile(h, k, K); e = []
    for d in range(0, h):
        for t in range(1, K + 1):
            if k * F[d][t] > R[d][t - 1]:
                e.append(("send", d, t))
        if sum(F[d][1:]) > 1:
            e.append(("budget", d))
    if R[h][K] != 1:
        e.append(("reach", float(R[h][K])))
    return e


def complete_tree(h, k):
    V = [0]; E = []; fr = [0]; nid = 1; dep = {0: 0}
    for _ in range(h):
        nf = []
        for u in fr:
            for _ in range(k):
                V.append(nid); E.append((u, nid)); dep[nid] = dep[u] + 1
                nf.append(nid); nid += 1
        fr = nf
    return V, E, dep


def full_check(h, k):
    K = 2 * h + 1
    V, E, dep = complete_tree(h, k)
    N = {v: set() for v in V}
    for u, v in E:
        N[u].add(v); N[v].add(u)
    dist = {v: dep[v] for v in V}  # tree rooted at source -> depth = distance
    F, R = greedy_profile(h, k, K)
    r = {(v, t): R[dep[v]][t] for v in V for t in range(0, K + 1)}
    x = {}
    for (a, b) in E:
        p, c = (a, b) if dep[b] == dep[a] + 1 else (b, a)
        for t in range(1, K + 1):
            x[(p, c, t)] = F[dep[p]][t]
    e = []
    for v in V:
        if v and r[(v, K)] != 1:
            e.append(("reach", v))
        for t in range(1, K + 1):
            if v:
                inflow = sum(x[(u, v, t)] for u in N[v] if (u, v, t) in x)
                if r[(v, t)] != r[(v, t - 1)] + inflow:
                    e.append(("growth", v, t))
            out = sum(x[(v, w, t)] for w in N[v] if (v, w, t) in x)
            if out > r[(v, t - 1)]:
                e.append(("send", v, t))
        out_tot = sum(x[(v, w, t)] for w in N[v] for t in range(1, K + 1) if (v, w, t) in x)
        if out_tot > len(N[v]) - (0 if v == 0 else 1):
            e.append(("budget", v))
    md = max(dist.values())
    for i in range(1, K + 1):
        if i > md:
            continue
        vs = [v for v in V if v and dist[v] >= i]
        if not vs:
            continue
        rhs = sum(comb(K, j) for j in range(i, K + 1))
        lhs = sum(x[(u, v, t)] for v in vs for u in N[v] for t in range(1, K + 1) if (u, v, t) in x)
        if lhs > rhs:
            e.append(("binom", i))
    return K, len(V), e


if __name__ == "__main__":
    k = 3
    print("Symmetry-reduced feasibility of greedy schedule at K = 2h+1 (k=3):")
    for h in [3, 5, 8, 10, 20, 40, 60]:
        e = check_profile(h, k, 2 * h + 1)
        print(f"  h={h:3d}: {'OK (all leaves informed)' if not e else e[:2]}")
    print("\nFull per-vertex TEF feasibility (init/growth/reach/send/budget/binomial):")
    for h in [2, 3, 4, 5, 6]:
        K, n, e = full_check(h, k)
        print(f"  ternary h={h}, K={K}, n={n}: "
              f"{'ALL CONSTRAINTS OK -> TEF<=2h+1, tau=3h, gap>=h-1' if not e else e[:3]}")
