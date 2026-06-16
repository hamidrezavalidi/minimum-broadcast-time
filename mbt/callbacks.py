"""
Gurobi callbacks for the strengthened Haugland IP.

Design
------
The two clique-inequality families (13a) and (13b) of Haugland 2024 each
have ``O(|V| * r)`` and ``O(|E| * r)`` members respectively. Adding all of
them statically is feasible on small instances but blows up the LP at
scale. Instead we add only those violated by the current LP solution,
inside Gurobi's ``MIPNODE`` callback. The disjunctive lower bound is
already incorporated as a starting point in the binary search and so
does not require a callback.

Optimizations (v2)
------------------
1. Only iterate over variables with nonzero LP values (sparse scan).
2. Precompute per-vertex and per-arc variable lists for O(1) lookup.
3. Use a bounded heap to collect the top-k violations instead of
   sorting the entire list.
4. Throttle: skip callback if the node count hasn't increased
   sufficiently since the last firing.
5. Do NOT set LazyConstraints/PreCrush (we use cbCut, not cbLazy).
"""

import heapq
import gurobipy as gp
from gurobipy import GRB

from .precedence import separate_precedence


class FacetSeparator:
    """Callable Gurobi callback that separates (13a)/(13b) facets at MIPNODE.

    Implements ``__call__(model, where)`` so it can be passed directly to
    ``model.optimize(callback)``.

    Attributes
    ----------
    max_cuts_per_call : int
        Cap on cuts added per callback firing. Default 20.
    tol : float
        Violation tolerance for separating a cut. Default 1e-6.
    separate_13a, separate_13b : bool
        Whether to separate each facet family. Default True for both.
    min_node_gap : int
        Minimum number of new nodes between consecutive firings. Default 1.
    cuts_added : int
        Running total of cuts added.
    callback_calls : int
        Running total of times the callback fired.
    """

    def __init__(self, max_cuts_per_call=20, tol=1e-6,
                 separate_13a=True, separate_13b=True,
                 separate_precedence=False,
                 min_node_gap=1):
        self.max_cuts_per_call = max_cuts_per_call
        self.tol = tol
        self.separate_13a = separate_13a
        self.separate_13b = separate_13b
        # Precedence cuts are few (|N(s)|); default is to add them statically
        # (see mbt.precedence.add_all_precedence_static). Set this True to
        # separate them dynamically instead.
        self.separate_precedence = separate_precedence
        self.min_node_gap = min_node_gap
        self.cuts_added = 0
        self.callback_calls = 0
        self._last_node_count = -1

    def __call__(self, model, where):
        if where != GRB.Callback.MIPNODE:
            return
        if model.cbGet(GRB.Callback.MIPNODE_STATUS) != GRB.OPTIMAL:
            return

        # Throttle: skip if we haven't explored enough new nodes.
        if self.min_node_gap > 1:
            node_count = int(model.cbGet(GRB.Callback.MIPNODE_NODCNT))
            if node_count - self._last_node_count < self.min_node_gap:
                return
            self._last_node_count = node_count

        self.callback_calls += 1

        # --- Fetch LP solution (sparse) ---
        x = model._x
        var_key = model._var_key
        vars_list = list(x.values())
        vals_list = model.cbGetNodeRel(vars_list)

        # Build SPARSE value lookup: only store nonzero entries.
        x_val = {}
        nonzero_keys = set()
        for var, val in zip(vars_list, vals_list):
            if val > 1e-10:
                key = var_key[var]
                x_val[key] = val
                nonzero_keys.add(key)

        # If the LP solution is essentially zero, skip separation.
        if not nonzero_keys:
            return

        # Local refs for speed.
        N = model._N
        delta = model._delta
        du = model._du
        r = model._r

        # Build sparse index: which (u, k) pairs have nonzero outgoing or
        # incoming variables?
        active_senders = {}   # u -> set of k where some x^k_{u,*} > 0
        active_receivers = {} # u -> set of k where some x^k_{*,u} > 0
        for (u, v, k) in nonzero_keys:
            active_senders.setdefault(u, set()).add(k)
            active_receivers.setdefault(v, set()).add(k)

        max_cuts = self.max_cuts_per_call
        tol = self.tol
        added = 0

        # Use a min-heap of size max_cuts to track top violations.
        # Each entry: (violation, terms_list)
        # We keep the smallest violation on top; replace if we find larger.

        # --- Separate (13a) ---
        if self.separate_13a:
            top_cuts = []  # min-heap of (violation, id, terms)
            cut_id = 0
            for u in active_senders:
                u_active_k = active_senders[u]
                u_recv_k = active_receivers.get(u, set())
                for k in u_active_k:
                    if k < du.get(u, 0):
                        continue
                    lhs_val = 0.0
                    terms = []
                    for v in N[u]:
                        # First sum: x^k_{u,v}
                        if (u, v) in delta and delta[(u, v)] <= k:
                            key = (u, v, k)
                            val = x_val.get(key)
                            if val is not None:
                                lhs_val += val
                                terms.append(x[key])
                        # Second sum: x^ell_{v,u} for ell >= max(k, delta_{v,u})
                        dvu = delta.get((v, u))
                        if dvu is not None:
                            lo = max(k, dvu)
                            for ell in range(lo, r + 1):
                                key2 = (v, u, ell)
                                val = x_val.get(key2)
                                if val is not None:
                                    lhs_val += val
                                    terms.append(x[key2])
                    if lhs_val > 1.0 + tol and len(terms) > 1:
                        viol = lhs_val - 1.0
                        cut_id += 1
                        if len(top_cuts) < max_cuts:
                            heapq.heappush(top_cuts, (viol, cut_id, terms))
                        elif viol > top_cuts[0][0]:
                            heapq.heapreplace(top_cuts, (viol, cut_id, terms))

            # Add top cuts (sorted by violation descending).
            for viol, _, terms in sorted(top_cuts, reverse=True):
                model.cbCut(gp.quicksum(terms) <= 1)
                added += 1

        # --- Separate (13b) ---
        if self.separate_13b and added < max_cuts:
            remaining = max_cuts - added
            top_cuts = []
            cut_id = 0
            # Only scan edges where at least one endpoint has nonzero activity.
            active_verts = set(active_senders) | set(active_receivers)
            for (a, b) in model._E:
                if a not in active_verts and b not in active_verts:
                    continue
                for (u, v) in ((a, b), (b, a)):
                    if (u, v) not in delta:
                        continue
                    delta_uv = delta[(u, v)]
                    delta_vu = delta.get((v, u))
                    u_du = du.get(u, 0)
                    for k in range(u_du, r + 1):
                        lhs_val = 0.0
                        terms = []
                        # First sum: x^ell_{u,v} for ell in [delta_uv, k]
                        for ell in range(delta_uv, k + 1):
                            key = (u, v, ell)
                            val = x_val.get(key)
                            if val is not None:
                                lhs_val += val
                                terms.append(x[key])
                        # Second sum: x^ell_{v,u} for ell in [delta_vu, r]
                        if delta_vu is not None:
                            for ell in range(delta_vu, r + 1):
                                key = (v, u, ell)
                                val = x_val.get(key)
                                if val is not None:
                                    lhs_val += val
                                    terms.append(x[key])
                        # Third sum: x^ell_{w,u} for w in N(u)\{v}
                        for w in N[u]:
                            if w == v:
                                continue
                            d_wu = delta.get((w, u))
                            if d_wu is None:
                                continue
                            lo = max(k, d_wu)
                            for ell in range(lo, r + 1):
                                key = (w, u, ell)
                                val = x_val.get(key)
                                if val is not None:
                                    lhs_val += val
                                    terms.append(x[key])
                        if lhs_val > 1.0 + tol and len(terms) > 1:
                            viol = lhs_val - 1.0
                            cut_id += 1
                            if len(top_cuts) < remaining:
                                heapq.heappush(top_cuts, (viol, cut_id, terms))
                            elif viol > top_cuts[0][0]:
                                heapq.heapreplace(top_cuts, (viol, cut_id, terms))

            for viol, _, terms in sorted(top_cuts, reverse=True):
                model.cbCut(gp.quicksum(terms) <= 1)
                added += 1

        # --- Separate first-call precedence (lifted) ---
        # Tiny family (|N(s)| inequalities); the index is cached on the model.
        if self.separate_precedence and added < max_cuts:
            remaining = max_cuts - added
            n_added = 0
            for viol, lhs_vars, rhs_vars in separate_precedence(model, x_val, tol):
                if n_added >= remaining:
                    break
                model.cbCut(gp.quicksum(lhs_vars) <= gp.quicksum(rhs_vars))
                n_added += 1
            added += n_added

        self.cuts_added += added
