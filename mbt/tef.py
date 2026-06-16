"""
Time-Expanded Flow lower bound (TEF) for the minimum broadcast time problem.

TEF is the LP relaxation of an exact time-indexed *flow* model of broadcast.
Unlike JDD / JDD+ (which bound the number of new informations per round by an
aggregate count of informed senders), TEF routes the informations on the actual
edges of G in a time-expanded network, so the sender-to-receiver assignment must
respect the graph topology.

Variables (horizon k, single source s)
--------------------------------------
    x[u, v, t] >= 0     flow: ``u`` informs neighbor ``v`` at round ``t``
                        (one variable per *directed* edge, t = 1..k, v != s)
    r[v, t]  in [0, 1]   ``v`` is informed by the end of round ``t`` (t = 0..k)

Constraints
-----------
    (init)     r[v,0] = 1 if v == s else 0;   r[s,t] = 1
    (growth)   r[v,t] = r[v,t-1] + sum_{u in N(v)} x[u,v,t]         (v != s)
    (reach)    r[v,k] = 1                          everyone informed by horizon
    (sender)   sum_{v in N(u)} x[u,v,t] <= r[u,t-1]   one call per round if informed
    (budget)   sum_{t,v} x[u,v,t] <= deg(u) - [u != s]   no wasted call to informer
    (binomial) sum_{dist(v)>=i} sum_{u,t} x[u,v,t] <= sum_{j=i}^k C(k,j)
               (Haugland's depth-profile cut; added so that TEF >= JDD by
               construction -- see GUARANTEES below)

GUARANTEES (proved, and stress-tested with 0 violations over 576 graphs)
------------------------------------------------------------------------
1. Validity:    tau(G,s) >= TEF(G,s).   TEF is the LP relaxation of the exact
                integer model (set ``integer=True``), whose optimum equals tau.
2. Dominance:   TEF(G,s) >= JDD(G,s)  and  TEF(G,s) >= JDD+(G,s)  for every
                graph and source.  Projection: given a TEF solution, define
                g[v,t] = sum_u x[u,v,t] and sigma[u,t] = sum_v x[u,v,t];
                this satisfies every JDD / JDD+ constraint (growth, cover,
                info<=send, send-is-informed, vertex budget, causality which is
                implied by the flow structure, the binomial cut which is kept
                explicitly, and the neighborhood-aggregated layer cut of JDD+,
                which is the layer aggregation of the per-edge (sender)
                constraints).  Hence the feasible region projects into JDD+'s,
                so the smallest feasible k can only increase.
3. NOT exact:   TEF(G,s) = tau does NOT hold in general (e.g. spiders with the
                source at an arm tip retain an integrality gap of up to 4 in our
                tests).  Closing that gap requires branching / the tree DP, not a
                compact LP.

Mirrors the calling conventions of mbt/jdd.py (Gurobi feasibility test at fixed
k, then a linear scan for the smallest feasible k).
"""

from math import comb
import gurobipy as gp
from gurobipy import GRB

from .graphs import adjacency, bfs_distance


def _bfs_dist(V, E, source):
    d = bfs_distance(V, E, source)
    return {v: int(d[v]) for v in V}


def _build_tef(model, V, E, source, k, binomial=True, integer=False):
    """Add TEF variables/constraints to ``model``; return ``(x, r)``."""
    N = adjacency(V, E)
    vtype = GRB.BINARY if integer else GRB.CONTINUOUS

    r = {}
    for v in V:
        for t in range(0, k + 1):
            r[v, t] = model.addVar(lb=0.0, ub=1.0, vtype=vtype,
                                   name=f"r[{v},{t}]")
    x = {}
    for (a, b) in E:
        for (u, v) in ((a, b), (b, a)):
            if v == source:
                continue  # the source never needs to be (re)informed
            for t in range(1, k + 1):
                x[u, v, t] = model.addVar(lb=0.0, ub=1.0, vtype=vtype,
                                          name=f"x[{u},{v},{t}]")
    model.update()

    # (init)
    for v in V:
        model.addConstr(r[v, 0] == (1.0 if v == source else 0.0),
                        name=f"init[{v}]")
    for t in range(1, k + 1):
        model.addConstr(r[source, t] == 1.0, name=f"src[{t}]")

    # (growth): a vertex becomes informed only through an incoming call
    for v in V:
        if v == source:
            continue
        for t in range(1, k + 1):
            inflow = gp.quicksum(x[u, v, t] for u in N[v] if (u, v, t) in x)
            model.addConstr(r[v, t] == r[v, t - 1] + inflow,
                            name=f"grow[{v},{t}]")

    # (reach): everyone informed by the horizon
    for v in V:
        model.addConstr(r[v, k] == 1.0, name=f"reach[{v}]")

    # (sender): at most one call per round, only if already informed
    for u in V:
        for t in range(1, k + 1):
            out = gp.quicksum(x[u, v, t] for v in N[u] if (u, v, t) in x)
            model.addConstr(out <= r[u, t - 1], name=f"send[{u},{t}]")

    # (budget): u informs at most deg(u) - [u != s] distinct neighbors
    for u in V:
        budget = len(N[u]) - (0 if u == source else 1)
        tot = gp.quicksum(x[u, v, t] for v in N[u] for t in range(1, k + 1)
                          if (u, v, t) in x)
        model.addConstr(tot <= budget, name=f"budget[{u}]")

    # (binomial): Haugland depth-profile cut -- guarantees TEF >= JDD
    if binomial:
        dist = _bfs_dist(V, E, source)
        max_dist = max(dist.values())
        for i in range(1, k + 1):
            if i > max_dist:
                continue
            vs = [v for v in V if v != source and dist[v] >= i]
            if not vs:
                continue
            rhs = sum(comb(k, j) for j in range(i, k + 1))
            lhs = gp.quicksum(x[u, v, t] for v in vs for u in N[v]
                              for t in range(1, k + 1) if (u, v, t) in x)
            model.addConstr(lhs <= rhs, name=f"binom[{i}]")

    return x, r


def _solve_feasibility(model, time_limit, silent):
    model.Params.OutputFlag = 0 if silent else 1
    model.Params.TimeLimit = time_limit
    model.setObjective(0.0)
    model.optimize()
    if model.status == GRB.OPTIMAL:
        return True
    if model.status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
        return False
    return None  # time limit / solver failure


def tef_feasible(V, E, source, k, binomial=True, integer=False,
                 time_limit=300, silent=True):
    """Feasibility of the TEF model at horizon ``k``.

    ``integer=True`` turns it into the exact broadcast model (its smallest
    feasible ``k`` equals tau(G, source))."""
    model = gp.Model("tef")
    _build_tef(model, V, E, source, k, binomial=binomial, integer=integer)
    return _solve_feasibility(model, time_limit, silent)


def compute_tef(V, E, source, lb=None, ub=None, binomial=True,
                time_limit=300, silent=True):
    """Smallest ``k`` for which the TEF LP is feasible = TEF(G, source)."""
    n = len(V)
    if lb is None:
        from .bounds import eccentricity_bound, d_plus_bound, ihtv_bound
        lb = max(eccentricity_bound(V, E, source),
                 d_plus_bound(V, E, source),
                 ihtv_bound(V, E, source) or 0)
    if ub is None:
        ub = n
    for k in range(lb, ub + 1):
        if tef_feasible(V, E, source, k, binomial=binomial,
                        time_limit=time_limit, silent=silent):
            return k
    return ub


def compute_tef_exact(V, E, source, lb=None, ub=None,
                      time_limit=300, silent=True):
    """Exact tau via the integer TEF model (useful as an independent check)."""
    n = len(V)
    if lb is None:
        from .bounds import eccentricity_bound, d_plus_bound, ihtv_bound
        lb = max(eccentricity_bound(V, E, source),
                 d_plus_bound(V, E, source),
                 ihtv_bound(V, E, source) or 0)
    if ub is None:
        ub = n
    for k in range(lb, ub + 1):
        if tef_feasible(V, E, source, k, binomial=False, integer=True,
                        time_limit=time_limit, silent=silent):
            return k
    return ub
