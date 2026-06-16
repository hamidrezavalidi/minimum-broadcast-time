"""
Bottom-up CP-SAT feasibility solver for single-source MBT.

Idea
----
Solve a *feasibility* question -- "can the source inform every vertex within r
rounds?" -- not an optimisation. Start at r = lb (a valid combinatorial lower
bound) and increase r by 1 until the first feasible horizon. Since every r' < r
was proven infeasible, the first feasible r is exactly tau(G,s); we report
optimality the moment a feasible schedule is found.

Why CP-SAT
----------
The per-horizon question is a pure constraint-satisfaction / scheduling problem,
which Google OR-Tools' CP-SAT solver handles natively (AllDifferent + interval
propagation). On trees and structured graphs this is dramatically faster than the
LP/branch-and-bound stable-set model (e.g. complete 4-ary tree h=4: ~2 s here vs.
thousands of seconds for the time-indexed IHT model). On dense random graphs the
feasibility question is genuinely hard for CP-SAT and Gurobi remains preferable;
see solve() docstring and the project notes.

Model (compact, "informed-time")
---------------------------------
* t_v in [dist(s,v), r] is the round at which v is informed; t_s = 0.
* x_{u,v} = 1 iff u is the (unique) vertex that informs v.
    - exactly one parent:        sum_{u in N(v)} x_{u,v} = 1            (v != s)
    - parent informed earlier:   x_{u,v} -> t_v >= t_u + 1
    - telephone capacity:        for each u, the informed-times of u's actual
                                 children are pairwise distinct
                                 (u calls at most one neighbour per round),
                                 modelled with AddAllDifferent over channelled
                                 sentinels.
This model has O(n + |E|) variables -- far smaller than the O(|A|*r) arc-round
formulation -- and is validated to return the exact tau on all small instances
with known broadcast time.

Soundness of the bottom-up loop
-------------------------------
A horizon is skipped only when CP-SAT *proves* it INFEASIBLE. If a horizon ends
UNKNOWN (time limit), we do NOT treat it as infeasible: the solver reports the
proven bracket and proven=False, so the optimality guarantee is never violated.

Requires: pip install ortools
"""

from collections import deque
from math import comb, ceil, log2

try:
    from ortools.sat.python import cp_model
    _HAVE_ORTOOLS = True
except Exception:                                   # pragma: no cover
    _HAVE_ORTOOLS = False


# --------------------------------------------------------------------------- #
# graph helpers (pure)                                                         #
# --------------------------------------------------------------------------- #
def adjacency(V, E):
    N = {v: set() for v in V}
    for a, b in E:
        N[a].add(b); N[b].add(a)
    return {v: sorted(N[v]) for v in V}


def bfs_distance(V, E, s):
    N = adjacency(V, E); dist = {s: 0}; q = deque([s])
    while q:
        w = q.popleft()
        for u in N[w]:
            if u not in dist:
                dist[u] = dist[w] + 1; q.append(u)
    return {v: dist.get(v, 10 ** 9) for v in V}


def dplus_bound(V, E, s):
    """Haugland's d^+ lower bound (pure combinatorial)."""
    d = bfs_distance(V, E, s)
    finite = [x for x in d.values() if x < 10 ** 9]
    cnt = {}                                        # cnt[i] = |{v: dist >= i}|
    md = max(finite)
    for i in range(md + 1):
        cnt[i] = sum(1 for x in finite if x >= i)
    n = len(finite)
    k = max(1, ceil(log2(max(n, 2))))
    while True:
        ok = all(cnt.get(i, 0) <= sum(comb(k, j) for j in range(i, k + 1))
                 for i in range(0, k + 1))
        if ok:
            return k
        k += 1


def comb_lb(V, E, s):
    d = bfs_distance(V, E, s)
    ecc = max(x for x in d.values() if x < 10 ** 9)
    return max(ecc, ceil(log2(max(len(V), 2))), dplus_bound(V, E, s))


def greedy_ub(V, E, s):
    """A valid upper bound on tau: the optimal broadcast time of a BFS tree
    rooted at s (Slater's tree formula). Pure; used to bound the search."""
    N = adjacency(V, E)
    parent = {s: None}; order = [s]; q = deque([s])
    while q:
        w = q.popleft()
        for u in N[w]:
            if u not in parent:
                parent[u] = w; order.append(u); q.append(u)
    if len(order) < len(V):                          # disconnected: no finite ub
        return len(V) - 1
    children = {v: [] for v in V}
    for v in order:
        if parent[v] is not None:
            children[parent[v]].append(v)
    bt = {v: 0 for v in V}
    for v in reversed(order):                        # post-order
        b = 0
        for i, cb in enumerate(sorted((bt[c] for c in children[v]),
                                      reverse=True), start=1):
            b = max(b, i + cb)
        bt[v] = b
    return bt[s]


def graph_greedy_schedule(V, E, s, iters=64, seed=0):
    """Round-based, spread-maximizing broadcast heuristic with multistart.

    In each round every informed vertex calls one uninformed neighbor, chosen to
    keep the frontier spreading (the candidate with the most uninformed neighbors,
    or---under the 'risk' rule---the one with the fewest informed neighbors).
    Returns ``(makespan, calls)`` where ``calls`` is a list of ``(u, v, k)`` meaning
    ``u`` calls ``v`` in round ``k``. Far tighter than the BFS-tree (Slater) bound on
    dense graphs: on random geometric graphs it reaches within ~2--3 rounds of the
    optimum, versus ~7--12 for the tree bound."""
    import random
    N = adjacency(V, E)
    Vset = set(V)

    def one(rng, rule):
        informed = {s}; calls = []; rnd = 0
        while len(informed) < len(Vset):
            rnd += 1
            callers = list(informed)
            if rng is not None:
                rng.shuffle(callers)
            else:
                callers.sort(key=lambda u: sum(1 for z in N[u] if z not in informed),
                             reverse=True)
            taken = {}
            for u in callers:
                cands = [w for w in N[u] if w not in informed and w not in taken]
                if not cands:
                    continue
                if rule == "risk":
                    w = min(cands, key=lambda w: sum(1 for z in N[w] if z in informed))
                else:
                    w = max(cands, key=lambda w: sum(1 for z in N[w] if z not in informed))
                taken[w] = u
            if not taken:
                return None, None            # stuck (disconnected)
            for w, u in taken.items():
                calls.append((u, w, rnd))
            informed |= set(taken)
        return rnd, calls

    best, best_calls = None, None
    for rule in ("spread", "risk"):
        mk, c = one(None, rule)
        if mk is not None and (best is None or mk < best):
            best, best_calls = mk, c
    rng = random.Random(seed)
    for _ in range(iters):
        mk, c = one(rng, "spread" if rng.random() < 0.5 else "risk")
        if mk is not None and (best is None or mk < best):
            best, best_calls = mk, c
    return best, best_calls


def best_ub(V, E, s, iters=64):
    """Tightest constructive upper bound: the better of the BFS-tree (Slater) bound
    and the multistart graph-greedy heuristic. Returns ``(ub, calls)`` where
    ``calls`` is the broadcast schedule attaining ``ub`` (or ``None`` if the tree
    bound won), usable as a MIP warm start."""
    tub = greedy_ub(V, E, s)
    gk, calls = graph_greedy_schedule(V, E, s, iters=iters)
    if gk is not None and gk <= tub:
        return gk, calls
    return tub, None


# --------------------------------------------------------------------------- #
# CP-SAT feasibility model at a fixed horizon r                                #
# --------------------------------------------------------------------------- #
def _feasible(V, E, s, r, time_limit, workers):
    """Return one of 'feasible' / 'infeasible' / 'unknown'."""
    N = adjacency(V, E); d = bfs_distance(V, E, s)
    m = cp_model.CpModel()
    t = {v: (m.NewConstant(0) if v == s
             else m.NewIntVar(int(d[v]), r, f"t{v}")) for v in V}
    x = {}
    for v in V:
        if v == s:
            continue
        for u in N[v]:
            x[u, v] = m.NewBoolVar(f"x{u}_{v}")
        m.Add(sum(x[u, v] for u in N[v]) == 1)
        for u in N[v]:
            m.Add(t[v] >= t[u] + 1).OnlyEnforceIf(x[u, v])
            if u != s:
                m.Add(t[u] <= r - 1).OnlyEnforceIf(x[u, v])
    for u in V:                                     # telephone capacity
        kids = [v for v in N[u] if v != s]
        if len(kids) < 2:
            continue
        dd = []
        for i, v in enumerate(kids):
            dv = m.NewIntVar(1, r + 1 + i, f"d{u}_{v}")
            m.Add(dv == t[v]).OnlyEnforceIf(x[u, v])
            m.Add(dv == r + 1 + i).OnlyEnforceIf(x[u, v].Not())
            dd.append(dv)
        m.AddAllDifferent(dd)

    so = cp_model.CpSolver()
    so.parameters.num_search_workers = workers
    so.parameters.max_time_in_seconds = time_limit
    st = so.Solve(m)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "feasible"
    if st == cp_model.INFEASIBLE:
        return "infeasible"
    return "unknown"


# --------------------------------------------------------------------------- #
# bottom-up driver                                                             #
# --------------------------------------------------------------------------- #
class Result:
    def __init__(self, tau, lb, ub_bracket, status, proven, tries, t):
        self.tau = tau; self.lb = lb; self.ub_bracket = ub_bracket
        self.status = status; self.proven = proven; self.tries = tries; self.time = t

    def __repr__(self):
        return (f"Result(tau={self.tau}, lb={self.lb}, status={self.status}, "
                f"proven={self.proven}, tries={self.tries}, time={self.time:.2f})")


def solve_bottom_up(V, E, s, lb=None, ub=None,
                    time_per_round=60.0, retry_factor=1, workers=8):
    """Bottom-up feasibility search. Returns a Result.

    Starts at ``lb`` (computed if None) and increases the horizon by 1 until the
    first FEASIBLE one, which is returned as the optimal ``tau``. A horizon that
    ends UNKNOWN is retried once with ``retry_factor`` x the time; if still
    UNKNOWN the search stops and returns the proven bracket with proven=False.
    """
    import time
    if not _HAVE_ORTOOLS:
        raise RuntimeError("ortools not installed: pip install ortools")
    t0 = time.time()
    if lb is None:
        lb = comb_lb(V, E, s)
    if ub is None:
        ub = greedy_ub(V, E, s)
    tries = 0
    lb_proven = lb                                  # all r < lb_proven are infeasible
    for r in range(lb, ub + 1):
        tries += 1
        st = _feasible(V, E, s, r, time_per_round, workers)
        if st == "unknown" and retry_factor and retry_factor > 1:
            st = _feasible(V, E, s, r, time_per_round * retry_factor, workers)
        if st == "feasible":
            return Result(r, lb, (r, r), "optimal", True, tries, time.time() - t0)
        if st == "infeasible":
            lb_proven = r + 1
            continue
        # still unknown -> cannot certify; report bracket
        return Result(None, lb, (lb_proven, ub), "timelimit", False, tries,
                      time.time() - t0)
    return Result(ub, lb, (ub, ub), "optimal", True, tries, time.time() - t0)


# --------------------------------------------------------------------------- #
# self-test (in-memory graphs; no external files)                             #
# --------------------------------------------------------------------------- #
def _selftest():
    def path(n): return list(range(n)), [(i, i + 1) for i in range(n - 1)], 0
    def cycle(n): return list(range(n)), [(i, (i + 1) % n) for i in range(n)], 0
    def grid(p, q):
        V = list(range(p * q)); E = []
        for i in range(p):
            for j in range(q):
                u = i * q + j
                if j + 1 < q: E.append((u, u + 1))
                if i + 1 < p: E.append((u, u + q))
        return V, E, 0
    def kary(h, k):
        V = [0]; E = []; fr = [0]; nx = 1
        for _ in range(h):
            nf = []
            for u in fr:
                for _ in range(k):
                    V.append(nx); E.append((u, nx)); nf.append(nx); nx += 1
            fr = nf
        return V, E, 0
    cases = [("path6", path(6), 5), ("cycle6", cycle(6), 3),
             ("grid6x6", grid(6, 6), 10), ("kary_h3_k3", kary(3, 3), 9),
             ("kary_h4_k3", kary(4, 3), 12), ("kary_h4_k4", kary(4, 4), 16)]
    import time
    print(f"{'instance':12s}{'n':>5s}{'lb':>4s}{'tau':>4s}{'time':>8s}  check")
    allok = True
    for nm, (V, E, s), exp in cases:
        t0 = time.time(); res = solve_bottom_up(V, E, s, time_per_round=30)
        ok = (res.tau == exp); allok &= ok
        print(f"{nm:12s}{len(V):5d}{res.lb:4d}{str(res.tau):>4s}"
              f"{time.time() - t0:8.2f}  {'OK' if ok else f'!!exp{exp}'}")
    print("ALL OK" if allok else "FAILURES")


if __name__ == "__main__":
    _selftest()
