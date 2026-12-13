"""
Ivanova, Haugland & Tvedt (2023) decision-version ILP for MBT (their model (2)).

For a horizon ``t``, maximise the number of informed non-source nodes ``nu(t)``;
then ``tau = min { t : nu(t) = n - 1 }`` (single source), found by scanning
``t = lb, lb+1, ...`` until the first ``nu(t) = n - 1``.

    nu(t) = max sum_{v != s} sum_{u in N(v)} sum_{k>sp_u} x^k_{uv}            (2a)
    s.t.  sum_{v in N(u)} sum_{k>sp_v} x^k_{vu} <= 1            u != s         (2b)
          sum_{v} x^k_{uv} <= sum_{v: sp_v<k-1} x^{k-1}_{vu}
                              + sum_{v} x^{k-1}_{uv}            u != s, k>sp_u (2c)
          sum_{v} x^1_{sv} <= 1                                               (2d)
          sum_{v} x^k_{sv} <= sum_{v} x^{k-1}_{sv}              k >= 2         (2e)

This is the precursor to Haugland's (2024) single-source, pruned-arc model: it
uses the *full* directed edge set (no arc pruning) and the shortest-path
variable reduction ``x^k_{uv}`` defined only for ``k > sp_u``. No clique
inequalities (Haugland 2024) and none of our strengthenings are applied here.

Validated against the exact tree broadcast time; see
scripts/compare_formulations.py.
"""

import time

import gurobipy as gp
from gurobipy import GRB

from .graphs import adjacency, bfs_distance


def build_iht(V, E, source, t, silent=True):
    """Build the IHT decision model at horizon ``t``. Returns ``(model, x)``."""
    N = adjacency(V, E)
    sp = {v: int(d) for v, d in bfs_distance(V, E, source).items()}

    model = gp.Model("iht")
    if silent:
        model.Params.OutputFlag = 0

    x = {}
    for u in V:
        for v in N[u]:
            for k in range(sp[u] + 1, t + 1):
                x[u, v, k] = model.addVar(vtype=GRB.BINARY, name=f"x[{u},{v},{k}]")
    model.update()

    # (2a) maximise informed non-source nodes
    model.setObjective(
        gp.quicksum(x[u, v, k] for v in V if v != source
                    for u in N[v] for k in range(sp[u] + 1, t + 1)
                    if (u, v, k) in x), GRB.MAXIMIZE)

    # (2b) each non-source informed at most once
    for u in V:
        if u == source:
            continue
        model.addConstr(
            gp.quicksum(x[v, u, k] for v in N[u] for k in range(sp[v] + 1, t + 1)
                        if (v, u, k) in x) <= 1, name=f"recv[{u}]")

    # (2c) causality / no-idle
    for u in V:
        if u == source:
            continue
        for k in range(sp[u] + 1, t + 1):
            lhs = gp.quicksum(x[u, v, k] for v in N[u] if (u, v, k) in x)
            rhs = gp.quicksum(x[v, u, k - 1] for v in N[u]
                              if sp[v] < k - 1 and (v, u, k - 1) in x) \
                + gp.quicksum(x[u, v, k - 1] for v in N[u] if (u, v, k - 1) in x)
            model.addConstr(lhs <= rhs, name=f"caus[{u},{k}]")

    # (2d) source informs at most one neighbour at t=1
    model.addConstr(
        gp.quicksum(x[source, v, 1] for v in N[source] if (source, v, 1) in x)
        <= 1, name="src1")

    # (2e) source no-idle
    for k in range(2, t + 1):
        model.addConstr(
            gp.quicksum(x[source, v, k] for v in N[source] if (source, v, k) in x)
            <= gp.quicksum(x[source, v, k - 1] for v in N[source]
                           if (source, v, k - 1) in x), name=f"srcnoidle[{k}]")

    return model, x


def solve_iht(V, E, source, lb, ub, time_limit=1800, silent=True, deadline=None):
    """Scan ``t = lb..ub``; return ``(tau, status, lb_proven, ub_proven)``.

    ``deadline`` (optional, a ``time.time()`` value) caps the total wall-clock time
    of the scan; it only shortens the per-horizon limit and changes nothing else.

    A horizon is declared infeasible only when ``nu(t)`` is proven below
    ``n-1`` (optimal, or dual bound below ``n-1`` under the time limit); a
    horizon is feasible as soon as an incumbent reaches ``n-1``. If a horizon
    is left undecided by the time limit, the proven bracket is returned."""
    n = len(V)
    target = (n - 1) - 1e-6
    lo = lb
    for t in range(lb, ub + 1):
        if deadline is not None and time.time() >= deadline:
            return None, "timelimit-undecided", lo, ub
        model, x = build_iht(V, E, source, t, silent=silent)
        model.Params.TimeLimit = time_limit
        if deadline is not None:
            model.Params.TimeLimit = max(0.01, min(time_limit, deadline - time.time()))
        model.optimize()
        if model.status == GRB.OPTIMAL:
            if model.objVal >= target:
                return t, "optimal", t, t           # tau = t
            lo = t + 1                                # nu(t) < n-1: tau > t
        elif model.status == GRB.TIME_LIMIT:
            if model.SolCount > 0 and model.objVal >= target:
                return t, "timelimit-feasible", t, t
            if model.ObjBound < target:               # proven infeasible
                lo = t + 1
            else:                                     # undecided
                return None, "timelimit-undecided", lo, ub
        else:
            return None, "failed", lo, ub
    return ub, "ub", lo, ub
