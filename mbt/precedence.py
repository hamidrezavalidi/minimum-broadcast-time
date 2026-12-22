"""
First-call precedence inequalities for Haugland's MBT formulation.

For each neighbor ``a`` of the source ``s``, the *lifted* first-call precedence
inequality is

    sum_{k=2}^{r} sum_{u in N(a)} x^k_{u,a}   <=   sum_{v in N(s)\\{a}} x^1_{s,v}.

The left-hand side is the indicator that ``a`` is informed after round 1 (by
anyone); the right-hand side is the indicator that the source spends its first
call on a neighbor other than ``a``. The inequality is valid for the integer
hull of Haugland's formulation (a late first call to
``a`` means that the source called another neighbor first); the source-only restriction is facet-defining for the source-scheduling
polytope.

There are **exactly ``|N(s)|`` inequalities** (one per neighbor of the source),
so the family is tiny: the default is to add them all statically. A fast
separator is also provided for use inside a ``MIPNODE`` callback.

This module is importable without ``gurobipy`` (the pure-index routine has no
solver dependency); ``gurobipy`` is imported lazily only inside the
model-touching helpers, so the separation logic can be unit-tested against an
exact enumerator. No NetworkX is used anywhere.
"""


# ===========================================================================
# Pure index (no gurobi): the term keys of every precedence inequality.
# ===========================================================================


def precedence_index(source, r, N, A_set, delta):
    """Return a list ``[(a, lhs_keys, rhs_keys), ...]`` describing the lifted
    first-call precedence inequalities.

    Each inequality is ``sum_{key in lhs_keys} x[key] <= sum_{key in rhs_keys}
    x[key]`` (all coefficients ``+1``), where ``key = (u, v, k)``.

    Parameters
    ----------
    source : the source vertex.
    r : target broadcast round.
    N : adjacency dict ``vertex -> iterable of neighbors``.
    A_set : a ``set`` of arcs ``(u, v)`` in Haugland's arc set ``A``.
    delta : dict ``(u, v) -> earliest round``.
    """
    out = []
    if r < 2:
        return out
    src_nbrs = list(N[source])
    for a in src_nbrs:
        if (source, a) not in A_set:
            continue  # guard; holds for every neighbor of the source
        # LHS: every arc into a, at every round >= 2.
        lhs = []
        for u in N[a]:
            if (u, a) in A_set:
                lo = delta[(u, a)]
                if lo < 2:
                    lo = 2
                for k in range(lo, r + 1):
                    lhs.append((u, a, k))
        # RHS: source's round-1 calls to neighbors other than a.
        rhs = []
        for v in src_nbrs:
            if v == a:
                continue
            if (source, v) in A_set and delta[(source, v)] <= 1:
                rhs.append((source, v, 1))
        if lhs and rhs:
            out.append((a, lhs, rhs))
    return out


def precedence_violation(lhs_keys, rhs_keys, x_vals):
    """Violation ``sum lhs - sum rhs`` of one precedence inequality under the
    (sparse) value dict ``x_vals: (u,v,k) -> float``. > 0 means violated."""
    s = 0.0
    for key in lhs_keys:
        s += x_vals.get(key, 0.0)
    for key in rhs_keys:
        s -= x_vals.get(key, 0.0)
    return s


# ===========================================================================
# Model-touching helpers (lazy gurobi import).
# ===========================================================================


def _model_index(model):
    """Build (and cache) the precedence index from a built Haugland model."""
    cached = getattr(model, "_precedence_index", None)
    if cached is not None:
        return cached
    A_set = set(model._A)
    idx = precedence_index(model._source, model._r, model._N, A_set,
                           model._delta)
    model._precedence_index = idx
    return idx


def add_all_precedence_static(model):
    """Add every lifted precedence inequality to ``model`` as a static
    constraint. Returns the number added. (Family size = |N(source)|.)"""
    import gurobipy as gp
    x = model._x
    count = 0
    for (a, lhs, rhs) in _model_index(model):
        expr = gp.quicksum(x[key] for key in lhs) - gp.quicksum(x[key] for key in rhs)
        model.addConstr(expr <= 0, name=f"prec[{a}]")
        count += 1
    model.update()
    return count


def separate_precedence(model, x_vals, tol=1e-6):
    """Yield ``(violation, lhs_vars, rhs_vars)`` for each violated precedence
    inequality, sorted by violation descending. ``x_vals`` is a dict
    ``(u, v, k) -> float`` (sparse; missing keys treated as 0).

    The ``lhs_vars`` / ``rhs_vars`` are lists of Gurobi vars for direct use as
    ``model.cbCut(quicksum(lhs_vars) <= quicksum(rhs_vars))``.
    """
    x = model._x
    cuts = []
    for (a, lhs, rhs) in _model_index(model):
        viol = precedence_violation(lhs, rhs, x_vals)
        if viol > tol:
            cuts.append((viol, [x[k] for k in lhs], [x[k] for k in rhs]))
    cuts.sort(key=lambda c: -c[0])
    for item in cuts:
        yield item
