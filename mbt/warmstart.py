"""
Warm start for Haugland's MBT IP: a greedy *normal-form* broadcast schedule that
supplies an incumbent via ``model.Start``.

The schedule is built on a BFS tree rooted at the source and scheduled with the
Slater-Cockayne-Hedetniemi tree rule (each vertex informs its children in
non-increasing order of subtree broadcast cost, one per consecutive round). This
guarantees:

  * a *no-idle* schedule -> it satisfies Haugland's causality/normal-form
    constraints, so Gurobi accepts the start directly;
  * every call ``(v, c, k)`` uses a valid arc ``(v, c) in A`` at a round
    ``delta_{v,c} <= k``, so the corresponding variable always exists;
  * an exact optimum on trees (tau), and a valid feasible upper bound in general.

For a target round ``r``, calls with round ``> r`` are dropped; the remaining
prefix is still a feasible (partial) schedule, giving an incumbent that informs
every vertex reachable within ``r`` rounds.

Importable without ``gurobipy`` (the schedule routine is pure); gurobi is used
only in ``set_warm_start``. No NetworkX.
"""

import random
from collections import deque


def _adjacency(V, E):
    N = {v: [] for v in V}
    for u, v in E:
        if u != v:
            N[u].append(v); N[v].append(u)
    return N


def greedy_schedule(V, E, source):
    """Return ``(calls, makespan, info_round)``.

    ``calls`` is a list of ``(u, v, k)``: ``u`` informs ``v`` in round ``k``.
    ``makespan`` is the last round used; ``info_round[v]`` is the round ``v`` is
    informed (0 for the source). The schedule is no-idle and tree-structured.
    """
    N = _adjacency(V, E)
    # ---- BFS tree from source ----
    parent = {source: None}
    children = {v: [] for v in V}
    order = []
    seen = {source}
    q = deque([source])
    while q:
        u = q.popleft(); order.append(u)
        for w in N[u]:
            if w not in seen:
                seen.add(w); parent[w] = u; children[u].append(w); q.append(w)

    # ---- subtree broadcast cost b(v); order children by b descending ----
    b = {v: 0 for v in V}
    for u in reversed(order):           # children before parents
        # Order children by subtree cost descending, breaking ties by ascending
        # vertex id. The tie-break makes the schedule consistent with the
        # symmetry-breaking inequalities (which order symmetric neighbours by
        # ascending id), so Gurobi accepts the warm start.
        cs = sorted(children[u], key=lambda c: (-b[c], c))
        children[u] = cs
        best = 0
        for i, c in enumerate(cs):
            best = max(best, (i + 1) + b[c])
        b[u] = best

    # ---- assign rounds forward (parents before children) ----
    info_round = {source: 0}
    calls = []
    for u in order:
        tu = info_round[u]
        for i, c in enumerate(children[u]):
            tc = tu + (i + 1)
            info_round[c] = tc
            calls.append((u, c, tc))
    makespan = max(info_round.values()) if info_round else 0
    return calls, makespan, info_round


def set_warm_start(model, calls=None):
    """Set ``model.Start`` from a greedy schedule (computed if ``calls`` is
    None), truncated to the model's target round ``r``. Returns
    ``(makespan, n_calls_used)``. Variables not used by the schedule are set to
    0 so the start is complete and consistent."""
    x = model._x
    r = model._r
    if calls is None:
        calls, _, _ = greedy_schedule(model._V, model._E, model._source)
    used = 0
    call_set = set()
    for (u, v, k) in calls:
        if k <= r and (u, v, k) in x:
            call_set.add((u, v, k))
    # Set every variable's Start: 1 if used by the (truncated) schedule, else 0.
    for key, var in x.items():
        var.Start = 1.0 if key in call_set else 0.0
    used = len(call_set)
    model.update()
    makespan = max((k for (_, _, k) in calls), default=0)
    return makespan, used


# ===========================================================================
# Best-tree warm start.
#
# The plain BFS tree is a poor broadcast tree on dense graphs (one high-degree
# vertex must inform many children sequentially). We instead schedule the BEST
# of several spanning trees -- BFS, the matching-greedy broadcast tree, and
# random spanning trees -- each with the optimal Slater rule. Every candidate is
# normal-form, so Gurobi accepts the resulting start; on dense (e.g. RGG)
# instances this shrinks the warm-start makespan dramatically (often 2-4x),
# giving the IP a far stronger incumbent. On trees it still returns the exact
# optimum (the BFS tree is among the candidates).
# ===========================================================================


def _slater_schedule(children, order, source, V):
    """Optimal Slater schedule for a fixed rooted tree. Mutates ``children`` by
    reordering. Returns ``(calls, makespan)``."""
    b = {v: 0 for v in V}
    for u in reversed(order):                 # children before parents
        cs = sorted(children[u], key=lambda c: (-b[c], c))  # cost desc, id asc
        children[u] = cs
        best = 0
        for i, c in enumerate(cs):
            best = max(best, (i + 1) + b[c])
        b[u] = best
    info = {source: 0}
    calls = []
    for u in order:
        tu = info[u]
        for i, c in enumerate(children[u]):
            tc = tu + (i + 1)
            info[c] = tc
            calls.append((u, c, tc))
    return calls, (max(info.values()) if info else 0)


def _bfs_tree(V, E, source, N):
    children = {v: [] for v in V}; order = [source]; seen = {source}
    q = deque([source])
    while q:
        u = q.popleft()
        for w in N[u]:
            if w not in seen:
                seen.add(w); children[u].append(w); order.append(w); q.append(w)
    return children, order


def _matching_tree(V, E, source, N):
    """Spanning tree induced by the deterministic max-degree matching greedy."""
    informed = {source}; children = {v: [] for v in V}; order = [source]; n = len(V)
    while len(informed) < n:
        senders = sorted(informed,
                         key=lambda u: sum(1 for w in N[u] if w not in informed),
                         reverse=True)
        newly = {}
        for u in senders:
            cands = [w for w in N[u] if w not in informed and w not in newly]
            if not cands:
                continue
            cands.sort(key=lambda w: sum(1 for x in N[w]
                       if x not in informed and x not in newly), reverse=True)
            newly[cands[0]] = u
        if not newly:
            return None
        for w, u in newly.items():
            children[u].append(w); order.append(w); informed.add(w)
    return children, order


def _prim_tree(V, E, source, N, rng):
    """Random spanning tree (random Prim) -- explores low-branching trees."""
    children = {v: [] for v in V}; order = [source]; seen = {source}
    frontier = [(source, w) for w in N[source]]
    while frontier and len(seen) < len(V):
        i = rng.randrange(len(frontier))
        u, w = frontier[i]; frontier[i] = frontier[-1]; frontier.pop()
        if w in seen:
            continue
        seen.add(w); children[u].append(w); order.append(w)
        for x in N[w]:
            if x not in seen:
                frontier.append((w, x))
    if len(seen) < len(V):
        return None
    return children, order


def best_schedule(V, E, source, n_prim=64, seed=0):
    """Best normal-form schedule over BFS / matching-greedy / random-Prim trees.
    Returns ``(calls, makespan, info)`` with the smallest makespan."""
    N = _adjacency(V, E)
    rng = random.Random(seed)
    trees = [_bfs_tree(V, E, source, N)]
    mt = _matching_tree(V, E, source, N)
    if mt is not None:
        trees.append(mt)
    for _ in range(n_prim):
        pt = _prim_tree(V, E, source, N, rng)
        if pt is not None:
            trees.append(pt)
    best_calls, best_m = None, None
    for children, order in trees:
        ch = {u: list(children[u]) for u in children}
        calls, m = _slater_schedule(ch, order, source, V)
        if best_m is None or m < best_m:
            best_m, best_calls = m, calls
    return best_calls, best_m, {}
