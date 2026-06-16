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


def disjunctive_rules_out(V, E, source, r, time_limit=30, silent=True):
    """Sound, fast version of the disjunctive test for screening.

    Returns ``True`` iff the disjunctive test *proves* ``tau(G,s) > r`` -- i.e.
    every first-call branch LP solves to optimality with value ``< |V|-1``.
    Returns ``False`` as soon as a branch reaches ``|V|-1`` (cannot rule out
    ``r``) **or** a branch is inconclusive (time limit), so the lower bound is
    never raised on unproven evidence.

    Speed: the Haugland LP relaxation is built **once** and reused across
    branches (each branch only fixes ``x^1_{s,v}=1`` and re-optimises from the
    warm basis), and the scan **early-terminates** at the first branch that
    fails to be ruled out. High-degree neighbours are tried first.
    """
    from .graphs import adjacency
    n = len(V)
    thr = (n - 1) - 1e-6
    model, x, info = build_haugland_ip(V, E, source, r, integer=False,
                                        silent=silent)
    model.Params.TimeLimit = time_limit
    N = adjacency(V, E)
    neighbors = sorted(N[source], key=lambda v: -len(N[v]))  # promising first
    prev_key = None
    any_branch = False
    for v in neighbors:
        key = (source, v, 1)
        if key not in x:
            continue
        any_branch = True
        if prev_key is not None:                # reset the previous fix
            x[prev_key].LB = 0.0
            x[prev_key].UB = 1.0
        x[key].LB = 1.0
        x[key].UB = 1.0
        prev_key = key
        model.update()
        model.optimize()
        if model.status != GRB.OPTIMAL:
            return False     # inconclusive -> cannot soundly rule out r
        if model.objVal >= thr:
            return False     # branch not ruled out -> r not ruled out (stop)
        # else: this branch is ruled out; continue to the next
    return any_branch        # all branches proven < n-1 (and at least one exists)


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
