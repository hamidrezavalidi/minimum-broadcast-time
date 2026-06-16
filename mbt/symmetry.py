"""
Static symmetry-breaking for Haugland's MBT formulation.

If two source neighbours ``a, b`` are exchanged by an automorphism of ``G`` that
fixes the source, then there is an optimal solution informing ``a`` no later than
``b`` (paper, Section "Symmetry-breaking by neighbor ordering"). We therefore add,
for each orbit ``O = {a_1, ..., a_p}`` of mutually symmetric source neighbours and
each ``k = 1, ..., r``, the chained cumulative-dominance inequalities

    sum_{j<=k} sum_{u in N(a_i)} x^j_{u,a_i}  >=  sum_{j<=k} sum_{u in N(a_{i+1})} x^j_{u,a_{i+1}}.

These are *optimality-preserving* but NOT valid, so they are added statically
(never separated as cuts).

Symmetric-neighbour detection uses only fast custom routines (no NetworkX, no
graph-isomorphism library):

  * trees: rooted-subtree isomorphism via AHU canonical labelling, O(|V|);
  * general graphs: twin classes (false twins share an open neighbourhood, true
    twins a closed one), O(|V| + sum of degrees).

Both conditions are *sufficient* (they exhibit an explicit automorphism), so the
detected orbits are always genuinely symmetric. Richer symmetries (e.g. the
neighbour orbits of a hypercube) are not detected by these routines; supply
``orbits=`` explicitly if a full automorphism group is available.

Importable without ``gurobipy`` (detection + index are pure); gurobi is imported
lazily inside the model-touching helper.
"""

from collections import deque


# ===========================================================================
# Fast symmetric-neighbour detection (pure).
# ===========================================================================


def _is_tree(V, E):
    return len(E) == len(V) - 1 and _connected(V, E)


def _connected(V, E):
    if not V:
        return True
    N = {v: [] for v in V}
    for u, v in E:
        N[u].append(v); N[v].append(u)
    seen = {V[0]}; q = deque([V[0]])
    while q:
        u = q.popleft()
        for w in N[u]:
            if w not in seen:
                seen.add(w); q.append(w)
    return len(seen) == len(V)


def _ahu_labels(V, E, root):
    """AHU canonical integer labels of the tree rooted at ``root``: two vertices
    get the same label iff their rooted subtrees are isomorphic. Iterative
    post-order to avoid recursion limits on deep trees."""
    N = {v: [] for v in V}
    for u, v in E:
        N[u].append(v); N[v].append(u)
    parent = {root: None}
    order = []
    q = deque([root]); seen = {root}
    while q:
        u = q.popleft(); order.append(u)
        for w in N[u]:
            if w not in seen:
                seen.add(w); parent[w] = u; q.append(w)
    label = {}
    pool = {}
    for u in reversed(order):  # children processed before parents
        child_labels = sorted(label[w] for w in N[u] if w != parent[u])
        key = tuple(child_labels)
        lab = pool.get(key)
        if lab is None:
            lab = len(pool); pool[key] = lab
        label[u] = lab
    return label


def source_neighbor_orbits(V, E, source):
    """Return a list of orbits (each a sorted list of >= 2 source neighbours that
    are mutually symmetric via an automorphism fixing ``source``)."""
    N = {v: set() for v in V}
    for u, v in E:
        if u == v:
            continue
        N[u].add(v); N[v].add(u)
    nbrs = sorted(N[source])
    if len(nbrs) < 2:
        return []

    orbits = []
    if _is_tree(V, E):
        # Group children of the source by rooted-subtree isomorphism class.
        label = _ahu_labels(V, E, source)
        groups = {}
        for a in nbrs:
            # label of the subtree hanging at a (rooted at a, parent = source)
            groups.setdefault(label[a], []).append(a)
        for g in groups.values():
            if len(g) >= 2:
                orbits.append(sorted(g))
        return orbits

    # General graph: twin classes among the source's neighbours.
    used = set()
    # false twins: identical open neighbourhood.
    false_groups = {}
    for a in nbrs:
        false_groups.setdefault(frozenset(N[a]), []).append(a)
    for g in false_groups.values():
        if len(g) >= 2:
            orbits.append(sorted(g)); used.update(g)
    # true twins: identical closed neighbourhood (among the not-yet-used).
    true_groups = {}
    for a in nbrs:
        if a in used:
            continue
        true_groups.setdefault(frozenset(N[a] | {a}), []).append(a)
    for g in true_groups.values():
        if len(g) >= 2:
            orbits.append(sorted(g)); used.update(g)
    return orbits


# ===========================================================================
# Constraint index (pure): keys of every symmetry-breaking inequality.
# ===========================================================================


def symmetry_index(r, N, A_set, delta, orbits):
    """Return ``[(a, b, k, a_keys, b_keys), ...]``: for each consecutive pair
    ``(a, b)`` in an orbit and each ``k``, the inequality
    ``sum(a_keys) - sum(b_keys) >= 0`` (a informed no later than b by round k).
    ``*_keys`` are cumulative in-arc variables ``(u, a, j)`` with ``j <= k``."""
    def cum_keys(a, k):
        keys = []
        for u in N[a]:
            if (u, a) in A_set:
                lo = delta[(u, a)]
                hi = min(k, r)
                for j in range(lo, hi + 1):
                    keys.append((u, a, j))
        return keys

    out = []
    for orbit in orbits:
        for a, b in zip(orbit, orbit[1:]):
            for k in range(1, r + 1):
                ak = cum_keys(a, k)
                bk = cum_keys(b, k)
                if ak or bk:
                    out.append((a, b, k, ak, bk))
    return out


# ===========================================================================
# Model-touching helper (lazy gurobi import).
# ===========================================================================


def add_symmetry_breaking(model, orbits=None):
    """Add static symmetry-breaking inequalities to a built Haugland ``model``.
    If ``orbits`` is None, they are detected automatically. Returns
    ``(n_constraints, orbits)``."""
    import gurobipy as gp
    if orbits is None:
        orbits = source_neighbor_orbits(model._V, model._E, model._source)
    x = model._x
    A_set = set(model._A)
    idx = symmetry_index(model._r, model._N, A_set, model._delta, orbits)
    count = 0
    for (a, b, k, ak, bk) in idx:
        expr = gp.quicksum(x[key] for key in ak) - gp.quicksum(x[key] for key in bk)
        model.addConstr(expr >= 0, name=f"sym[{a},{b},{k}]")
        count += 1
    model.update()
    model._sym_orbits = orbits
    return count, orbits
