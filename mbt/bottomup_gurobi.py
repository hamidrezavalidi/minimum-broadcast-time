"""
Bottom-up *feasibility* solver on Gurobi (counterpart to bottomup_cpsat).

Same bottom-up idea: start at the combinatorial lower bound and increase the
horizon by 1 until the first feasible one (= optimal tau). The difference from
the strengthened coverage solver is that we never optimise coverage to proven
optimality and we never run disjunctive screening -- at each horizon r we ask
Gurobi a pure feasibility question and stop at the first full-broadcast solution:

    Params.BestObjStop = n-1 - eps   # stop the instant a full broadcast is found
    Params.Cutoff      = n-1 - 0.5   # ignore anything short of a full broadcast
    Params.MIPFocus    = 1           # steer the search toward feasible solutions

Reusing Haugland's pruned-arc model (mbt.haugland), and optionally separating the
clique (13a/13b) + first-call precedence cuts via the existing MIPNODE callback
(use_cuts=True). No warm start (per design: keep the per-horizon solve lean).

Soundness: a horizon is skipped only when its full-broadcast feasibility is
*disproved* (Cutoff/optimal-below, or the dual bound is proven below n-1). A
horizon left undecided by the time limit returns proven=False with a bracket.
"""

import time

import gurobipy as gp
from gurobipy import GRB

from .haugland import build_haugland_ip
from .bottomup_cpsat import comb_lb, greedy_ub, best_ub, Result


def sp_arcs(V, E, s):
    """Forward (shortest-path) arcs of the pruned set: (u,v) with dist(s,u)=dist(s,v)-1.
    Restricting to these gives a ~4x smaller dense model that preserves tau on dense
    graphs (validated); it can lose on complete-bipartite, so it is used only inside
    the exact two-phase _feasible_2phase (full-arc fallback)."""
    from .haugland import build_arc_set
    from .bottomup_cpsat import bfs_distance
    d = bfs_distance(V, E, s)
    return [(u, v) for (u, v) in build_arc_set(V, E, s) if d[u] == d[v] - 1]


def _feasible(V, E, s, r, n, time_limit, use_cuts, threads, use_symmetry=True,
              warm_calls=None, arcs=None, separate_precedence=True):
    """Return ('feasible'|'infeasible'|'unknown')."""
    n1 = n - 1
    model, x, info = build_haugland_ip(V, E, s, r, integer=True, silent=True, arcs=arcs)
    model.Params.TimeLimit = time_limit
    model.Params.MIPFocus = 1
    model.Params.BestObjStop = n1 - 1e-4          # stop the instant a full broadcast is found
    # NOTE: deliberately NO Cutoff. A Cutoff at n-1 would discard every partial
    # incumbent (coverage < n-1), removing the objective gradient Gurobi climbs to
    # reach a full broadcast -- which stalls hard, symmetric instances (e.g. the
    # Cayley star graph S_6). We let it climb through partial incumbents and stop
    # early via BestObjStop the moment coverage = n-1.
    model.Params.Symmetry = 2                     # aggressive built-in symmetry handling
    if threads:
        model.Params.Threads = threads
    sym_n = 0
    if use_symmetry:
        # optimality-preserving neighbour-ordering cuts: essential on highly
        # symmetric graphs (e.g. Cayley star graphs) where the feasibility
        # search otherwise explodes over equivalent permuted schedules.
        try:
            from .symmetry import add_symmetry_breaking
            sym_n, _ = add_symmetry_breaking(model)
        except Exception:
            sym_n = 0
    if warm_calls and sym_n == 0:
        # MIP warm start from the heuristic schedule: set the calls that fit within
        # horizon r. If the schedule's length <= r this is a full-broadcast incumbent
        # (BestObjStop fires at once); otherwise it is a high-coverage partial start
        # that gives the solver a strong head start on the climb to coverage n-1.
        #
        # IMPORTANT: we skip the warm start when symmetry-breaking constraints were
        # actually added (sym_n > 0). The heuristic schedule is asymmetric and
        # generally violates the neighbour-ordering constraints; an order-breaking
        # incumbent badly misguides the search on highly symmetric graphs (it turned
        # the 68 s Cayley star S_6 solve into a time-out). On asymmetric graphs
        # (e.g. random geometric graphs) no such constraints are added, so the warm
        # start applies normally.
        for (u, v, k) in warm_calls:
            if k <= r:
                var = x.get((u, v, k))
                if var is not None:
                    var.Start = 1.0
    if use_cuts:
        from .callbacks import FacetSeparator
        cb = FacetSeparator(separate_13a=True, separate_13b=True,
                            separate_precedence=separate_precedence)
        model.optimize(cb)
    else:
        model.optimize()

    st = model.Status
    if model.SolCount > 0 and model.ObjVal >= n1 - 0.5:
        return "feasible"
    if st in (GRB.CUTOFF, GRB.INFEASIBLE, GRB.INF_OR_UNBD):
        return "infeasible"
    if st == GRB.OPTIMAL and model.ObjVal < n1 - 0.5:
        return "infeasible"
    if st == GRB.TIME_LIMIT and model.ObjBound < n1 - 0.5:
        return "infeasible"                       # dual bound proves no full broadcast
    return "unknown"


def _feasible_2phase(V, E, s, r, n, time_limit, threads):
    """Exact two-phase feasibility for dense graphs (lean config: no clique/precedence
    cuts, no symmetry). Phase 1 solves the ~4x smaller shortest-path-restricted model,
    which preserves tau on dense graphs; if feasible we are done. Phase 2 confirms on
    the full arc set only when Phase 1 is not feasible (so the result stays exact)."""
    st = _feasible(V, E, s, r, n, time_limit, use_cuts=False, threads=threads,
                   use_symmetry=False, arcs=sp_arcs(V, E, s))
    if st == "feasible":
        return "feasible"
    return _feasible(V, E, s, r, n, time_limit, use_cuts=False, threads=threads,
                     use_symmetry=False, arcs=None)


def solve_bottom_up_gurobi(V, E, s, lb=None, ub=None,
                           time_per_round=60.0, use_cuts=True,
                           retry_factor=1, threads=None):
    """Bottom-up Gurobi feasibility search. Returns a Result (see bottomup_cpsat)."""
    t0 = time.time()
    n = len(V)
    if lb is None:
        lb = comb_lb(V, E, s)
    if ub is None:
        ub, _ = best_ub(V, E, s)          # UB used only as a bound, never as a warm start
    tries = 0
    lb_proven = lb
    # range stops at ub-1: ub is a real (achievable) schedule, never worth solving;
    # if every r < ub is infeasible then tau = ub, certified with no solve at ub.
    for r in range(lb, ub):
        tries += 1
        st = _feasible(V, E, s, r, n, time_per_round, use_cuts, threads)
        if st == "unknown" and retry_factor and retry_factor > 1:
            st = _feasible(V, E, s, r, n, time_per_round * retry_factor,
                           use_cuts, threads)
        if st == "feasible":
            return Result(r, lb, (r, r), "optimal", True, tries, time.time() - t0)
        if st == "infeasible":
            lb_proven = r + 1
            continue
        return Result(None, lb, (lb_proven, ub), "timelimit", False, tries,
                      time.time() - t0)
    return Result(ub, lb, (ub, ub), "optimal", True, tries, time.time() - t0)
