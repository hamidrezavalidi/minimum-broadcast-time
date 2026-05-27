"""
Joint degree-distance LP-feasibility lower bound (JDD), the LP
relaxation IHTV_LP of the Ivanova-Haugland-Tvedt procedure, and
the neighborhood-aggregated strengthening JDD+.

Three LPs are implemented as Gurobi feasibility tests at fixed k,
then the bound is the smallest k for which the LP is feasible
(found by linear scan starting from a precomputed lower bound).

References
----------
- Ivanova-Haugland-Tvedt 2023 (Algorithm 2): the IHTV procedure.
- Haugland 2024 (Proposition 7): the d+ bound and binomial-depth
  structure.
"""

from math import comb
import gurobipy as gp
from gurobipy import GRB

from .graphs import adjacency, bfs_distance


# ===========================================================================
# Common helpers
# ===========================================================================


def _bfs_layers(V, E, source):
    """Return BFS layers L_0, L_1, ..., L_ecc as a dict ``ell -> list``,
    plus the dict ``dist[v] = dist(source, v)``."""
    d = bfs_distance(V, E, source)
    layers = {}
    for v in V:
        layers.setdefault(int(d[v]), []).append(v)
    return layers, {v: int(d[v]) for v in V}


def _build_common_vars(model, V, source, k):
    """Add g, r, sigma variables to the model and return the maps."""
    g = {}  # g[v, t] for v != source, t in 1..k
    r = {}  # r[v, t] for v in V, t in 0..k
    sigma = {}  # sigma[v, t] for v in V, t in 1..k
    for v in V:
        for t in range(0, k + 1):
            r[v, t] = model.addVar(lb=0.0, ub=1.0, name=f"r[{v},{t}]")
        for t in range(1, k + 1):
            sigma[v, t] = model.addVar(lb=0.0, ub=1.0, name=f"sigma[{v},{t}]")
        if v == source:
            continue
        for t in range(1, k + 1):
            g[v, t] = model.addVar(lb=0.0, ub=1.0, name=f"g[{v},{t}]")
    model.update()
    return g, r, sigma


def _add_common_constraints(model, V, E, source, k, g, r, sigma):
    """Add init, growth, source-informed, cover, info<=send,
    send-is-informed, and vertex-budget constraints (no causality,
    no binomial)."""
    N = adjacency(V, E)

    # (init)
    for v in V:
        model.addConstr(r[v, 0] == (1.0 if v == source else 0.0),
                        name=f"init[{v}]")
    # (growth) for v != source
    for v in V:
        if v == source:
            continue
        for t in range(1, k + 1):
            model.addConstr(r[v, t] == r[v, t - 1] + g[v, t],
                            name=f"grow[{v},{t}]")
    # (source informed)
    for t in range(1, k + 1):
        model.addConstr(r[source, t] == 1.0, name=f"src_inf[{t}]")
    # (cover)
    for v in V:
        if v == source:
            continue
        model.addConstr(gp.quicksum(g[v, t] for t in range(1, k + 1)) == 1.0,
                        name=f"cover[{v}]")
    # (info <= send)
    for t in range(1, k + 1):
        lhs = gp.quicksum(g[v, t] for v in V if v != source)
        rhs = gp.quicksum(sigma[v, t] for v in V)
        model.addConstr(lhs <= rhs, name=f"info_le_send[{t}]")
    # (send is informed)
    for v in V:
        for t in range(1, k + 1):
            model.addConstr(sigma[v, t] <= r[v, t - 1],
                            name=f"send_inf[{v},{t}]")
    # (vertex budget)
    for v in V:
        budget = len(N[v]) - (0 if v == source else 1)
        model.addConstr(
            gp.quicksum(sigma[v, t] for t in range(1, k + 1)) <= budget,
            name=f"budget[{v}]",
        )


def _add_causality(model, V, source, k, g, dist):
    """g[v, t] = 0 for t < dist(source, v)."""
    for v in V:
        if v == source:
            continue
        for t in range(1, min(dist[v], k + 1)):
            model.addConstr(g[v, t] == 0.0, name=f"causal[{v},{t}]")


def _add_binomial(model, V, source, k, g, dist):
    """Sum_{v: dist >= i} sum_t g[v,t] <= sum_{j=i}^k binom(k, j)."""
    max_dist = max(dist.values())
    for i in range(1, k + 1):
        if i > max_dist:
            continue
        vertices_i = [v for v in V if v != source and dist[v] >= i]
        if not vertices_i:
            continue
        lhs = gp.quicksum(g[v, t] for v in vertices_i
                          for t in range(1, k + 1))
        rhs = sum(comb(k, j) for j in range(i, k + 1))
        model.addConstr(lhs <= rhs, name=f"binom[{i}]")


def _add_nbhd(model, V, E, source, k, g, r, layers, dist):
    """Sum_{v in L_ell} g[v,t] <= sum_{u in N(L_ell)} r[u, t-1]."""
    N = adjacency(V, E)
    for ell, layer in layers.items():
        if ell == 0:
            continue  # L_0 = {source}, vacuous on g
        # Open neighborhood of L_ell in G.
        nbhd = set()
        for v in layer:
            for u in N[v]:
                nbhd.add(u)
        layer_nonsource = [v for v in layer if v != source]
        if not layer_nonsource:
            continue
        for t in range(1, k + 1):
            lhs = gp.quicksum(g[v, t] for v in layer_nonsource)
            rhs = gp.quicksum(r[u, t - 1] for u in nbhd)
            model.addConstr(lhs <= rhs, name=f"nbhd[{ell},{t}]")


# ===========================================================================
# Feasibility tests
# ===========================================================================


def _solve_feasibility(model, time_limit, silent):
    """Solve a feasibility LP. Returns True if feasible, False otherwise."""
    model.Params.OutputFlag = 0 if silent else 1
    model.Params.TimeLimit = time_limit
    model.setObjective(0.0)
    model.optimize()
    if model.status == GRB.OPTIMAL:
        return True
    if model.status == GRB.INFEASIBLE:
        return False
    if model.status == GRB.INF_OR_UNBD:
        return False
    return None  # solver failure / time limit


def ihtv_lp_feasible(V, E, source, k, time_limit=300, silent=True):
    """Feasibility of IHTV-Feas(k)."""
    model = gp.Model("ihtv_lp")
    g, r, sigma = _build_common_vars(model, V, source, k)
    _add_common_constraints(model, V, E, source, k, g, r, sigma)
    return _solve_feasibility(model, time_limit, silent)


def jdd_feasible(V, E, source, k, time_limit=300, silent=True):
    """Feasibility of Feas(k) (JDD)."""
    model = gp.Model("jdd")
    g, r, sigma = _build_common_vars(model, V, source, k)
    _add_common_constraints(model, V, E, source, k, g, r, sigma)
    _, dist = _bfs_layers(V, E, source)
    _add_causality(model, V, source, k, g, dist)
    _add_binomial(model, V, source, k, g, dist)
    return _solve_feasibility(model, time_limit, silent)


def jdd_plus_feasible(V, E, source, k, time_limit=300, silent=True):
    """Feasibility of Feas+(k) (JDD with neighborhood-aggregated layer
    constraint added)."""
    model = gp.Model("jdd_plus")
    g, r, sigma = _build_common_vars(model, V, source, k)
    _add_common_constraints(model, V, E, source, k, g, r, sigma)
    layers, dist = _bfs_layers(V, E, source)
    _add_causality(model, V, source, k, g, dist)
    _add_binomial(model, V, source, k, g, dist)
    _add_nbhd(model, V, E, source, k, g, r, layers, dist)
    return _solve_feasibility(model, time_limit, silent)


# ===========================================================================
# Binary search for the bound
# ===========================================================================


def _smallest_feasible(test_fn, lb, ub, time_limit, silent):
    """Linear scan for the smallest k in [lb, ub] with test_fn(k) True."""
    for k in range(lb, ub + 1):
        if test_fn(k, time_limit=time_limit, silent=silent):
            return k
    return ub  # fall back to upper bound; shouldn't trigger if lb..ub covers tau


def compute_ihtv_lp(V, E, source, lb=None, ub=None, time_limit=300, silent=True):
    """Compute the LP relaxation IHTV_LP(G, source).

    Note: eccentricity is NOT a valid lower bound for IHTV_LP
    because the LP has no BFS causality constraint.  The default
    starting point is therefore ``lb=1``.
    """
    n = len(V)
    if lb is None:
        lb = 1
    if ub is None:
        ub = n
    return _smallest_feasible(
        lambda k, **kw: ihtv_lp_feasible(V, E, source, k, **kw),
        lb, ub, time_limit, silent,
    )


def compute_jdd(V, E, source, lb=None, ub=None, time_limit=300, silent=True):
    """Compute JDD(G, source)."""
    n = len(V)
    if lb is None:
        from .bounds import eccentricity_bound, d_plus_bound, ihtv_bound
        lb = max(
            eccentricity_bound(V, E, source),
            d_plus_bound(V, E, source),
            ihtv_bound(V, E, source) or 0,
        )
    if ub is None:
        ub = n
    return _smallest_feasible(
        lambda k, **kw: jdd_feasible(V, E, source, k, **kw),
        lb, ub, time_limit, silent,
    )


def compute_jdd_plus(V, E, source, lb=None, ub=None, time_limit=300, silent=True):
    """Compute JDD+(G, source) (JDD with neighborhood-aggregated layer
    constraint added)."""
    n = len(V)
    if lb is None:
        lb = compute_jdd(V, E, source, time_limit=time_limit, silent=silent)
    if ub is None:
        ub = n
    return _smallest_feasible(
        lambda k, **kw: jdd_plus_feasible(V, E, source, k, **kw),
        lb, ub, time_limit, silent,
    )
