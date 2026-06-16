r"""
de Sousa et al. (2018) time-indexed ILP for the minimum broadcast time problem
(the ``optimisation version'', minimising the makespan directly).

Reference: A. de Sousa, F. Robledo, P. Rodriguez-Bocca, P. Romero, et al.,
"Heuristics for the Minimum Broadcast Time", Electron. Notes Discrete Math.,
2018 (Section 2.1). The same model is used verbatim as the optimisation model
(1) by Ivanova, Haugland & Tvedt (2023).

    min z
    s.t.  sum_{j in N(i)} x^1_{ij} = 1 if i = source, 0 otherwise          (2)
          sum_{j in N(i)} sum_t x^t_{ji} = 1            i != source        (3)
          sum_{j in N(i)} x^t_{ij} <= 1                 i, t >= 2          (4)
          sum_{tau<t} sum_{k in N(i)\{j}} x^tau_{ki} >= x^t_{ij}  i!=src   (5)
          sum_t t x^t_{ij} <= z                         (i,j) in A         (6)

This module applies the authors' OWN enhancements and nothing of ours:
  * hop-based variable fixing: x^t_{ij} = 0 for t <= hops(source, i);
  * source-variable fixing: x^t_{0j} = 0 for t > deg(source);
  * the pi = 0 valid inequalities (9): for each hop level h,
        sum_{i: hops=h} sum_{j} x^{h+1}_{ij} <= 1.

The implementation is solver-faithful to the CBC reference that was validated
against the exact tree broadcast time; see scripts/compare_formulations.py.
"""

import gurobipy as gp
from gurobipy import GRB

from .graphs import adjacency, bfs_distance


def build_desousa(V, E, source, T, lb=0, silent=True):
    """Build the de Sousa optimisation model with horizon ``T``. Returns
    ``(model, x, z)``."""
    N = adjacency(V, E)
    h = {v: int(d) for v, d in bfs_distance(V, E, source).items()}
    deg = {v: len(N[v]) for v in V}

    model = gp.Model("desousa")
    if silent:
        model.Params.OutputFlag = 0

    x = {}
    for i in V:
        for j in N[i]:
            for t in range(1, T + 1):
                if t <= h[i]:
                    continue                       # i not informed before hop h[i]
                if i == source and t > deg[source]:
                    continue                       # source uses its first deg slots
                x[i, j, t] = model.addVar(vtype=GRB.BINARY, name=f"x[{i},{j},{t}]")
    z = model.addVar(vtype=GRB.INTEGER, lb=lb, ub=T, name="z")
    model.update()
    model.setObjective(z, GRB.MINIMIZE)

    # (2) source transmits exactly once at t=1 (non-source t=1 vars do not exist)
    src1 = gp.quicksum(x[source, j, 1] for j in N[source] if (source, j, 1) in x)
    model.addConstr(src1 == 1, name="src_once")

    # (3) each non-source receives exactly once
    for i in V:
        if i == source:
            continue
        model.addConstr(
            gp.quicksum(x[j, i, t] for j in N[i] for t in range(1, T + 1)
                        if (j, i, t) in x) == 1, name=f"recv[{i}]")

    # (4) at most one transmission per node per slot t >= 2
    for i in V:
        for t in range(2, T + 1):
            terms = [x[i, j, t] for j in N[i] if (i, j, t) in x]
            if terms:
                model.addConstr(gp.quicksum(terms) <= 1, name=f"send[{i},{t}]")

    # (5) causality
    for i in V:
        if i == source:
            continue
        for j in N[i]:
            for t in range(2, T + 1):
                if (i, j, t) not in x:
                    continue
                model.addConstr(
                    gp.quicksum(x[k, i, tau] for k in N[i] if k != j
                                for tau in range(1, t) if (k, i, tau) in x)
                    >= x[i, j, t], name=f"caus[{i},{j},{t}]")

    # (6) z >= time of any transmission
    for i in V:
        for j in N[i]:
            terms = [t * x[i, j, t] for t in range(1, T + 1) if (i, j, t) in x]
            if terms:
                model.addConstr(gp.quicksum(terms) <= z, name=f"z[{i},{j}]")

    # (9) pi = 0 valid inequalities (de Sousa's preferred setting)
    Nh = {}
    for v in V:
        Nh.setdefault(h[v], []).append(v)
    for hh in range(1, T):
        terms = [x[i, j, hh + 1] for i in Nh.get(hh, []) for j in N[i]
                 if (i, j, hh + 1) in x]
        if terms:
            model.addConstr(gp.quicksum(terms) <= 1, name=f"vi[{hh}]")

    return model, x, z


def solve_desousa(V, E, source, T=None, lb=0, time_limit=1800, silent=True):
    """Solve the de Sousa model. Returns ``(tau, status, lb_proven, ub_proven)``;
    ``tau`` is exact if proven, else ``None`` with the bracket in the bounds."""
    n = len(V)
    if T is None:
        T = n - 1
    model, x, z = build_desousa(V, E, source, T, lb=lb, silent=silent)
    model.Params.TimeLimit = time_limit
    model.optimize()
    if model.status == GRB.OPTIMAL:
        tau = int(round(z.X))
        return tau, "optimal", tau, tau
    if model.status == GRB.TIME_LIMIT and model.SolCount > 0:
        ub = int(round(z.X))
        lo = int(model.ObjBound) if model.ObjBound > -GRB.INFINITY else lb
        return None, "timelimit", lo, ub
    return None, "failed", lb, T
