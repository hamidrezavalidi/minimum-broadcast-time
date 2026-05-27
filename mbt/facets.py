"""
Facet-defining clique inequalities (13a) and (13b) of Haugland 2024.

These are valid inequalities for Haugland's stable-set polytope. They are
facet-defining under mild conditions (Haugland Propositions 26, 28).

We provide:

- ``enumerate_13a(model, info)``: yield all (13a) inequalities for the
  given model, as (coefficient_dict, rhs) pairs.
- ``enumerate_13b(model, info)``: yield all (13b) inequalities.
- ``separate_13a(model, x_vals, info, tol=1e-6)``: yield the (13a)
  inequalities **violated** by the LP solution ``x_vals`` (dict
  ``(u, v, k) -> value``). Each yielded item is
  ``(violation, [(var, coef), ...], rhs)`` to facilitate adding via
  ``model.cbCut`` or ``model.addConstr``.
- ``separate_13b(model, x_vals, info, tol=1e-6)``: analogous for (13b).
- ``add_all_13a_static(model, info)`` and
  ``add_all_13b_static(model, info)``: add all (13a) / (13b) inequalities
  to the model statically. Useful for small instances and for sanity
  checks against the callback version.

Notes
-----
All separation routines use only the precomputed plain-dict adjacency
``info['N']`` and the dict ``delta``: no NetworkX, no graph mutation. This
keeps the per-callback overhead at O(|V| * r * deg) operations.
"""

import gurobipy as gp


def _arc_in_x(x, u, v, k):
    return (u, v, k) in x


def enumerate_13a(model, info=None):
    """Generator of (13a) inequalities.

    For each ``u in V`` and ``k in [d_u, r]``,

        sum_{v in N(u), delta_{u,v} <= k}  x^k_{u,v}
        + sum_{v in N(u)} sum_{ell = max(k, delta_{v,u})}^{r} x^ell_{v,u}
        <= 1.

    Yields tuples ``(u, k, [(var, coef), ...])``.
    """
    x = model._x
    V = model._V
    N = model._N
    delta = model._delta
    du = model._du
    r = model._r
    for u in V:
        for k in range(du[u], r + 1):
            terms = []
            for v in N[u]:
                # First sum: x^k_{u, v} for delta_{u,v} <= k.
                if (u, v) in delta and delta[(u, v)] <= k and _arc_in_x(x, u, v, k):
                    terms.append((x[u, v, k], 1))
                # Second sum: x^ell_{v, u} for ell = max(k, delta_{v,u}) to r.
                if (v, u) in delta:
                    lo = max(k, delta[(v, u)])
                    for ell in range(lo, r + 1):
                        if _arc_in_x(x, v, u, ell):
                            terms.append((x[v, u, ell], 1))
            if terms:
                yield (u, k, terms)


def enumerate_13b(model, info=None):
    """Generator of (13b) inequalities.

    For each ``{u, v} in E`` (using both arc directions) and ``k in
    [d_u, r]``,

        sum_{ell = delta_{u,v}}^{k}  x^ell_{u,v}
        + sum_{ell = delta_{v,u}}^{r}  x^ell_{v,u}
        + sum_{w in N(u) \\ {v}}  sum_{ell = max(k, delta_{w,u})}^{r}  x^ell_{w,u}
        <= 1.

    Yields tuples ``(u, v, k, [(var, coef), ...])``.
    """
    x = model._x
    V = model._V
    E = model._E
    N = model._N
    delta = model._delta
    du = model._du
    r = model._r
    for (a, b) in E:
        for (u, v) in [(a, b), (b, a)]:
            if (u, v) not in delta:
                continue
            for k in range(du[u], r + 1):
                terms = []
                # First sum.
                for ell in range(delta[(u, v)], k + 1):
                    if _arc_in_x(x, u, v, ell):
                        terms.append((x[u, v, ell], 1))
                # Second sum.
                if (v, u) in delta:
                    for ell in range(delta[(v, u)], r + 1):
                        if _arc_in_x(x, v, u, ell):
                            terms.append((x[v, u, ell], 1))
                # Third sum.
                for w in N[u]:
                    if w == v:
                        continue
                    if (w, u) in delta:
                        lo = max(k, delta[(w, u)])
                        for ell in range(lo, r + 1):
                            if _arc_in_x(x, w, u, ell):
                                terms.append((x[w, u, ell], 1))
                if terms:
                    yield (u, v, k, terms)


# ---------------------------------------------------------------------------
# Static addition: add all facets upfront. Useful for small instances.
# ---------------------------------------------------------------------------


def add_all_13a_static(model, info=None):
    """Add all (13a) inequalities to ``model`` as static constraints."""
    count = 0
    for (u, k, terms) in enumerate_13a(model, info):
        if len(terms) > 1:
            expr = gp.quicksum(coef * var for (var, coef) in terms)
            model.addConstr(expr <= 1, name=f"13a[{u},{k}]")
            count += 1
    model.update()
    return count


def add_all_13b_static(model, info=None):
    """Add all (13b) inequalities to ``model`` as static constraints."""
    count = 0
    for (u, v, k, terms) in enumerate_13b(model, info):
        if len(terms) > 1:
            expr = gp.quicksum(coef * var for (var, coef) in terms)
            model.addConstr(expr <= 1, name=f"13b[{u},{v},{k}]")
            count += 1
    model.update()
    return count


# ---------------------------------------------------------------------------
# Dynamic separation: used inside callbacks.
# ---------------------------------------------------------------------------


def separate_13a(model, x_vals, tol=1e-6):
    """Yield violated (13a) inequalities given the LP solution ``x_vals``.

    ``x_vals`` is a dict ``(u, v, k) -> float`` (or a callable returning
    such; this implementation expects a dict-like object).

    Yields ``(violation, [(var, coef), ...])`` for each violated inequality,
    sorted by violation descending.
    """
    cuts = []
    for (u, k, terms) in enumerate_13a(model):
        lhs_val = sum(coef * x_vals.get((var._key if hasattr(var, "_key") else _key_of(var, model), 0), 0)
                      for (var, coef) in terms)
        # The above is a fallback; we use the cleaner version below.
        pass
    # Cleaner implementation:
    cuts.clear()
    var_key = model._var_key
    for (u, k, terms) in enumerate_13a(model):
        s = 0.0
        for (var, coef) in terms:
            key = var_key[var]
            s += coef * x_vals.get(key, 0.0)
        if s > 1.0 + tol:
            cuts.append((s - 1.0, terms))
    cuts.sort(key=lambda c: -c[0])
    for violation, terms in cuts:
        yield (violation, terms)


def separate_13b(model, x_vals, tol=1e-6):
    """Yield violated (13b) inequalities given the LP solution ``x_vals``."""
    cuts = []
    var_key = model._var_key
    for (u, v, k, terms) in enumerate_13b(model):
        s = 0.0
        for (var, coef) in terms:
            key = var_key[var]
            s += coef * x_vals.get(key, 0.0)
        if s > 1.0 + tol:
            cuts.append((s - 1.0, terms))
    cuts.sort(key=lambda c: -c[0])
    for violation, terms in cuts:
        yield (violation, terms)


# Helper used by separate_13a fallback (kept for completeness)
def _key_of(var, model):
    return model._var_key.get(var)
