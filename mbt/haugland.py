"""
Haugland 2024 stable-set IP formulation for MBT (single source).

Reference
---------
D. Haugland, "Tighter bounds on the minimum broadcast time",
Discrete Optimization, 51:100822, 2024.

For a target broadcast round ``r``, the IP is

    nu(G, S, r) = max  sum_{(u,v) in A, k = delta_{u,v}, ..., r}  x^k_{u,v}
    s.t.
        (8)   sum_v sum_k x^k_{v, u} <= 1                          u in V \\ S
        (9)   sum_v x^1_{u, v} <= 1                                u in S
        (10)  sum_v x^k_{u, v} <= sum_v x^{k-1}_{u, v}             u in S, k = 2..r
        (11)  sum_{v: delta_{u,v} <= k} x^k_{u, v}
              <= sum_{v: delta_{v,u} < k} x^{k-1}_{v, u}
                 + sum_{v: delta_{u,v} < k} x^{k-1}_{u, v}        u in V \\ S, d_u < k <= r

By Haugland's Proposition 23, ``tau(G, S) <= r`` iff ``nu(G, S, r) = |V| - |S|``.

This module exposes the arc-set construction, the IP builder, and a single
binary-search wrapper.  Disjunctive cuts and (13a)/(13b) facets live in
``mbt.disjunctive`` and ``mbt.facets`` respectively.

The IP builder attaches all per-vertex/per-edge precomputed data to the
returned Gurobi model as ``model._...`` attributes so that callbacks
do not have to recompute them.
"""

from collections import deque
import gurobipy as gp
from gurobipy import GRB

from .graphs import adjacency, bfs_distance


# ===========================================================================
# Arc set
# ===========================================================================


def build_arc_set(V, E, source):
    """Return the arc set ``A`` of Haugland 2024 (single source).

    ``(u, v) in A`` iff ``{u, v} in E``, ``v != source``, and there is a path
    from source to u in G \\ {v}.
    """
    N = adjacency(V, E)
    A = []
    for v in V:
        if v == source:
            continue
        # BFS from source on G with v removed.
        reachable = {source} if source != v else set()
        if source != v:
            queue = deque([source])
            while queue:
                w = queue.popleft()
                for u in N[w]:
                    if u != v and u not in reachable:
                        reachable.add(u)
                        queue.append(u)
        # Any neighbor u of v that is in reachable contributes an arc (u, v).
        for u in N[v]:
            if u in reachable and u != v:
                A.append((u, v))
    return A


def compute_deltas(V, E, source, A):
    """delta_{u,v} = dist(source, u) + 1 for each arc (u, v) in A."""
    d = bfs_distance(V, E, source)
    delta = {(u, v): int(d[u]) + 1 for (u, v) in A}
    return delta, {v: int(d[v]) for v in V}


# ===========================================================================
# IP builder
# ===========================================================================


def build_haugland_ip(V, E, source, r, integer=True, silent=True, arcs=None):
    """Build Haugland's stable-set IP for MBT at target round ``r``.

    If ``arcs`` is given, it is used as the arc set instead of the full pruned
    set ``build_arc_set`` (e.g. the shortest-path/forward arcs for the smaller
    dense-graph feasibility model). Passing a restricted arc set is sound for an
    upper-bound/feasibility check: if the restricted model is feasible at ``r``
    then so is the full model; infeasibility of the restricted model is not a
    certificate and must be confirmed on the full arc set.

    Parameters
    ----------
    V, E : graph (vertex list, edge list of unordered pairs)
    source : the source vertex
    r : target broadcast round (integer)
    integer : if False, builds the LP relaxation (continuous in [0,1]).
    silent : if True, suppresses Gurobi output.

    Returns
    -------
    model : a gurobipy.Model.
    x : dict ``(u, v, k) -> Var``.
    info : dict of precomputed data (A, delta, d, etc.) attached to model.

    Notes
    -----
    The model has all precomputed data attached as private attributes
    (``model._x, model._A, model._delta, ...``) so that callbacks do not
    need to recompute them.
    """
    N = adjacency(V, E)
    A = build_arc_set(V, E, source) if arcs is None else list(arcs)
    delta, du = compute_deltas(V, E, source, A)

    model = gp.Model("haugland_mbt")
    if silent:
        model.Params.OutputFlag = 0

    vt = GRB.BINARY if integer else GRB.CONTINUOUS

    # ---- variables: x^k_{u,v} for (u,v) in A, k in {delta_{u,v}, ..., r} ----
    x = {}
    for (u, v) in A:
        k_lo = delta[(u, v)]
        for k in range(k_lo, r + 1):
            x[u, v, k] = model.addVar(
                vtype=vt, lb=0.0, ub=1.0, name=f"x[{u},{v},{k}]"
            )
    model.update()

    # Index lookups for fast access during callbacks
    arcs_at_k_in = {}   # (u, k) -> list of (v, k) such that (v, u, k) exists
    arcs_at_k_out = {}  # (u, k) -> list of (v, k) such that (u, v, k) exists
    for (u, v, k) in x:
        arcs_at_k_out.setdefault((u, k), []).append((v, k))
        arcs_at_k_in.setdefault((v, k), []).append((u, k))

    # ---- objective: max sum x ----
    model.setObjective(gp.quicksum(x.values()), GRB.MAXIMIZE)

    # ---- (8) each non-source receives at most once ----
    for u in V:
        if u == source:
            continue
        expr = gp.LinExpr()
        for v in N[u]:
            if (v, u) in delta:
                for k in range(delta[(v, u)], r + 1):
                    expr += x[v, u, k]
        if expr.size() > 0:
            model.addConstr(expr <= 1, name=f"recv_once[{u}]")

    # ---- (9) source's round-1 matching ----
    if source in V:
        expr = gp.LinExpr()
        for v in N[source]:
            if (source, v) in delta and delta[(source, v)] <= 1:
                expr += x[source, v, 1]
        if expr.size() > 0:
            model.addConstr(expr <= 1, name="src_round1")

    # ---- (10) source's calls non-increasing ----
    for k in range(2, r + 1):
        lhs = gp.LinExpr()
        rhs = gp.LinExpr()
        for v in N[source]:
            if (source, v) in delta:
                if delta[(source, v)] <= k:
                    lhs += x[source, v, k]
                if delta[(source, v)] <= k - 1:
                    rhs += x[source, v, k - 1]
        if lhs.size() > 0 or rhs.size() > 0:
            model.addConstr(lhs <= rhs, name=f"src_nonidle[{k}]")

    # ---- (11) causality for non-source u, k = d_u + 1, ..., r ----
    for u in V:
        if u == source:
            continue
        for k in range(du[u] + 1, r + 1):
            lhs = gp.LinExpr()
            rhs = gp.LinExpr()
            for v in N[u]:
                if (u, v) in delta and delta[(u, v)] <= k:
                    lhs += x[u, v, k]
                if (v, u) in delta and delta[(v, u)] <= k - 1:
                    rhs += x[v, u, k - 1]
                if (u, v) in delta and delta[(u, v)] <= k - 1:
                    rhs += x[u, v, k - 1]
            if lhs.size() > 0 or rhs.size() > 0:
                model.addConstr(lhs <= rhs, name=f"causal[{u},{k}]")

    # ---- attach precomputed data to model for callbacks ----
    model._x = x
    model._V = list(V)
    model._E = list(E)
    model._source = source
    model._r = r
    model._A = A
    model._delta = delta
    model._du = du
    # Plain-dict adjacency for callback speed (avoid NetworkX inside callbacks)
    model._N = {v: tuple(sorted(N[v])) for v in V}
    # Index of (u, v, k) -> Gurobi variable, prebuilt for callback lookups
    model._var_index = x
    # Inverse: variable -> (u, v, k)
    model._var_key = {var: key for key, var in x.items()}
    # Arcs by sender (for source) and by receiver (for causality)
    by_sender = {}
    by_receiver = {}
    for (u, v, k), var in x.items():
        by_sender.setdefault(u, []).append((v, k))
        by_receiver.setdefault(v, []).append((u, k))
    model._by_sender = {u: tuple(lst) for u, lst in by_sender.items()}
    model._by_receiver = {v: tuple(lst) for v, lst in by_receiver.items()}

    model.update()
    return model, x, {
        "A": A,
        "delta": delta,
        "du": du,
        "N": model._N,
    }


# ===========================================================================
# Solve at fixed r
# ===========================================================================


def solve_at_r(V, E, source, r, integer=True, time_limit=300, silent=True,
               callback=None):
    """Solve Haugland's IP (or LP) at target ``r``.

    Returns
    -------
    (value, status) where ``value`` is the optimum objective and ``status``
    is the Gurobi status code. ``value`` is ``None`` if not optimal.
    """
    model, x, info = build_haugland_ip(V, E, source, r, integer=integer,
                                        silent=silent)
    model.Params.TimeLimit = time_limit
    # Use user cuts via MIPNODE callback when callback is set
    if callback is not None:
        model.Params.PreCrush = 1
        model.optimize(callback)
    else:
        model.optimize()

    if model.status == GRB.OPTIMAL:
        return model.objVal, model.status, model
    if model.status == GRB.TIME_LIMIT and model.SolCount > 0:
        return model.objVal, model.status, model
    return None, model.status, model
