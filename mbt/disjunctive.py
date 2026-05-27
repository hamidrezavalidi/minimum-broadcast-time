"""
Disjunctive cut on the source's first call (Haugland's formulation).

For each neighbour ``v`` of the source ``s``, the *first-call branch LP at v*
adds the equality ``x^1_{s, v} = 1`` to Haugland's LP relaxation
(constraints (8)-(11)) and reports its optimum ``nu^v_LP(G, s, r)``. The
disjunctive bound on tau is

    tau(G, s) >= min { r : max_{v in N(s)} nu^v_LP(G, s, r) >= |V| - 1 }.

Computationally, this is used in two places:

1. As a **preprocessing strengthening**: at the start of the binary search
   over ``r``, the smallest ``r`` failing the disjunctive test is provably
   below ``tau`` and can be skipped without solving the IP.

2. As an **integer floor** for the outer solver's binary-search lower bound,
   complementing the eccentricity, log, IHTV, and d+ bounds.

The implementation is intentionally simple: it builds the LP relaxation
of Haugland's formulation (continuous variables) for each branch and
solves it via Gurobi. The cost is ``deg(source)`` LP solves per candidate
``r``.
"""

import math
from gurobipy import GRB
from .haugland import build_haugland_ip


def first_call_branch_lp(V, E, source, r, fix_neighbor, time_limit=30, silent=True):
    """Solve Haugland LP relaxation with ``x^1_{source, fix_neighbor} = 1``.

    Returns the LP optimal value (``None`` if infeasible or solver failed).
    """
    model, x, info = build_haugland_ip(V, E, source, r, integer=False,
                                        silent=silent)
    # Fix the chosen first-call variable to 1.
    key = (source, fix_neighbor, 1)
    if key not in x:
        # No such variable means we cannot make this call at round 1.
        # That is unusual; fall back to "infeasible".
        return None
    x[key].LB = 1.0
    x[key].UB = 1.0
    model.update()
    model.Params.TimeLimit = time_limit
    model.optimize()
    if model.status == GRB.OPTIMAL:
        return model.objVal
    return None


def disjunctive_test(V, E, source, r, time_limit=30, silent=True):
    """Run the disjunctive test at target ``r``.

    Returns ``(max_branch_value, per_branch)`` where ``per_branch`` is a
    list of ``(neighbor, lp_value)`` pairs.

    The IP is feasible at ``r`` (i.e., ``tau <= r``) only if
    ``max_branch_value >= |V| - 1 - eps``.
    """
    from .graphs import adjacency
    N = adjacency(V, E)
    neighbors = sorted(N[source])
    per_branch = []
    for v in neighbors:
        val = first_call_branch_lp(V, E, source, r, v,
                                    time_limit=time_limit, silent=silent)
        per_branch.append((v, val))
    valid = [val for _, val in per_branch if val is not None]
    max_val = max(valid) if valid else None
    return max_val, per_branch


def disjunctive_lower_bound(V, E, source, lb_start=None, ub_cap=None,
                             time_limit=30, silent=True):
    """Compute the disjunctive lower bound on tau(G, source).

    Scans ``r = lb_start, lb_start + 1, ...`` and returns the smallest
    ``r`` such that the disjunctive test succeeds (max branch LP >= n - 1).
    """
    n = len(V)
    if lb_start is None:
        lb_start = 1
    if ub_cap is None:
        ub_cap = n
    for r in range(lb_start, ub_cap + 1):
        max_val, _ = disjunctive_test(V, E, source, r,
                                       time_limit=time_limit, silent=silent)
        if max_val is None:
            continue
        if max_val >= (n - 1) - 1e-6:
            return r
    return ub_cap
