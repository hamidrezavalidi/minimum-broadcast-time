"""
Upper bounds: the adaptive forest heuristic and a spanning-tree local search.

Both rest on Slater's result for trees: the broadcast time of a rooted tree is
``b(v) = max_i (i + b(c_i))`` over the children of ``v`` sorted by ``b``
descending, and calling the children in that order is optimal. Since every
broadcast scheme is carried by a spanning tree, ``tau(G, s)`` is the smallest
Slater time over the spanning trees of ``G`` rooted at ``s``.

``adaptive_forest`` builds a schedule round by round. In every round it

  1. plans a shortest-path forest from the informed set to all uninformed
     vertices (parents chosen to balance the number of children, then a few
     sweeps that move a critical child to a parent where it would finish earlier),
  2. computes the Slater need ``b`` of every uninformed vertex on that forest,
  3. lets every informed vertex call its planned child with the largest need, and
  4. enlarges these calls to a maximum matching between the informed vertices and
     their uninformed neighbors (augmenting paths), so that no informed vertex
     idles when it could call. Vertices already called stay called, so the informed
     set only grows.

The plan is recomputed in the next round. At the end the calls of the resulting
broadcast tree are re-ordered by Slater's rule.

``tree_local_search`` improves a schedule by moving a critical subtree (or a
sibling that precedes it) to another parent when this lowers the makespan, or
keeps it and reduces the number of critical vertices.

``forest_ub`` is the multistart driver. Pure Python, no solver.
"""

import random
import sys
import time

from .graphs import adjacency


# --------------------------------------------------------------------------- #
# Slater on a rooted tree
# --------------------------------------------------------------------------- #

def _evaluate(root, ch):
    """Sort every child list by need (descending) and return (order, b, t):
    BFS order, Slater need and inform time of every vertex."""
    order = [root]
    i = 0
    while i < len(order):
        order += ch.get(order[i], ())
        i += 1
    b = {}
    for v in reversed(order):
        cs = ch.get(v)
        if cs:
            cs.sort(key=lambda c: -b[c])
            b[v] = max(j + 1 + b[c] for j, c in enumerate(cs))
        else:
            b[v] = 0
    t = {root: 0}
    for v in order:
        tv = t[v]
        for j, c in enumerate(ch.get(v, ())):
            t[c] = tv + j + 1
    return order, b, t


def slater_calls(root, ch):
    """Optimal schedule of the rooted tree ``ch``: (makespan, calls)."""
    order, b, t = _evaluate(root, ch)
    calls = [(v, c, t[c]) for v in order for c in ch.get(v, ())]
    return b[root], calls


def _tree_of(calls):
    ch = {}
    for u, v, _ in calls:
        ch.setdefault(u, []).append(v)
    return ch


# --------------------------------------------------------------------------- #
# Adaptive forest heuristic
# --------------------------------------------------------------------------- #

def adaptive_forest(N, s, rng=None, sweeps=2):
    """One run. ``N`` maps each vertex to a list of neighbors. With ``rng`` the
    ties are broken at random. Returns (makespan, calls)."""
    n = len(N)
    informed = {s}
    calls = []
    k = 0
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old_limit, n + 1000))
    try:
        while len(informed) < n:
            k += 1
            # ---- layers of the uninformed vertices by distance to the informed set
            dist = {v: 0 for v in informed}
            layers = [list(informed)]
            while True:
                nxt = []
                for u in layers[-1]:
                    du = dist[u] + 1
                    for w in N[u]:
                        if w not in dist:
                            dist[w] = du
                            nxt.append(w)
                if not nxt:
                    break
                layers.append(nxt)
            if len(dist) < n:
                raise ValueError("graph is not connected")
            # ---- plan: parents one layer up, fewest children first
            parent = {}
            nch = {}
            for j in range(1, len(layers)):
                layer = layers[j]
                if rng:
                    rng.shuffle(layer)
                cand = {x: [u for u in N[x] if dist[u] == j - 1] for x in layer}
                for x in sorted(layer, key=lambda x: len(cand[x])):
                    if rng:
                        p = min(cand[x], key=lambda u: (nch.get(u, 0), rng.random()))
                    else:
                        p = min(cand[x], key=lambda u: (nch.get(u, 0), u))
                    parent[x] = p
                    nch[p] = nch.get(p, 0) + 1
            # ---- needs on the plan, with sweeps that relieve overloaded parents
            for sweep in range(sweeps + 1):
                ch = {}
                for x, p in parent.items():
                    ch.setdefault(p, []).append(x)
                b = {}
                for j in range(len(layers) - 1, 0, -1):
                    for x in layers[j]:
                        cs = sorted((b[c] for c in ch.get(x, ())), reverse=True)
                        b[x] = max((i + 1 + bc for i, bc in enumerate(cs)), default=0)
                if sweep == sweeps:
                    break
                rank = {}
                load = {}
                for p, cs in ch.items():
                    cs.sort(key=lambda c: -b[c])
                    for i, c in enumerate(cs):
                        rank[c] = i + 1
                    load[p] = max(rank[c] + b[c] for c in cs)
                moved = False
                for j in range(1, len(layers)):
                    for x in layers[j]:
                        p = parent[x]
                        if rank[x] + b[x] < load[p]:
                            continue                      # x is not critical at p
                        best = None
                        for u in N[x]:
                            if u == p or dist[u] != j - 1:
                                continue
                            cs = ch.get(u, [])
                            pos = 1 + sum(1 for c in cs if b[c] > b[x])
                            new = pos + b[x]
                            for c in cs:
                                if b[c] <= b[x] and rank[c] + 1 + b[c] > new:
                                    new = rank[c] + 1 + b[c]
                                elif b[c] > b[x] and rank[c] + b[c] > new:
                                    new = rank[c] + b[c]
                            if new < load[p] and (best is None or new < best[0]):
                                best = (new, u)
                        if best is None:
                            continue
                        u = best[1]
                        ch[p].remove(x)
                        ch.setdefault(u, []).append(x)
                        parent[x] = u
                        moved = True
                        for q in (p, u):
                            cs = ch.get(q, [])
                            cs.sort(key=lambda c: -b[c])
                            for i, c in enumerate(cs):
                                rank[c] = i + 1
                            load[q] = max((rank[c] + b[c] for c in cs), default=0)
                if not moved:
                    break
            # ---- every informed vertex calls its most urgent planned child
            mate_u = {}
            mate_w = {}
            first = {}
            for x, p in parent.items():
                if dist[x] == 1:
                    first.setdefault(p, []).append(x)
            for u, cs in first.items():
                if rng:
                    c = max(cs, key=lambda c: (b[c], rng.random()))
                else:
                    c = max(cs, key=lambda c: (b[c], -c))
                mate_u[u] = c
                mate_w[c] = u
            # ---- enlarge to a maximum matching (urgent neighbors first)
            def augment(u, seen):
                for w in sorted((w for w in N[u] if dist[w] == 1 and w not in seen),
                                key=lambda w: -b[w]):
                    seen.add(w)
                    if w not in mate_w or augment(mate_w[w], seen):
                        mate_w[w] = u
                        mate_u[u] = w
                        return True
                return False

            for u in list(informed):
                if u not in mate_u:
                    augment(u, set())
            for u, c in mate_u.items():
                calls.append((u, c, k))
            informed.update(mate_u.values())
    finally:
        sys.setrecursionlimit(old_limit)
    return slater_calls(s, _tree_of(calls))


# --------------------------------------------------------------------------- #
# Spanning-tree local search
# --------------------------------------------------------------------------- #

def tree_local_search(N, s, calls, time_limit=2.0, rng=None, target=None):
    """Move critical subtrees (and the siblings called before them) to other
    parents while the makespan, or the number of critical vertices, decreases.
    Returns (makespan, calls)."""
    rng = rng or random.Random(0)
    ch = _tree_of(calls)
    par = {v: u for u, v, _ in calls}
    order, b, t = _evaluate(s, ch)
    mk = b[s]
    t0 = time.time()
    crit = [v for v in order if v != s and t[v] + b[v] == mk]
    improved = True
    while improved and time.time() - t0 < time_limit and (target is None or mk > target):
        improved = False
        cand, seen = [], set()
        for v in crit:
            for c in ch[par[v]]:
                if c not in seen and b[c] >= b[v]:
                    seen.add(c)
                    cand.append(c)
        rng.shuffle(cand)
        cand.sort(key=lambda x: t[x])                 # near the root first
        for x in cand:
            if time.time() - t0 > time_limit:
                break
            p = par[x]
            sub = {x}
            stack = [x]
            while stack:
                a = stack.pop()
                for c in ch.get(a, ()):
                    sub.add(c)
                    stack.append(c)
            best = None
            for u in N[x]:
                if u == p or u in sub:
                    continue
                cs = ch.get(u, ())
                pos = 1 + sum(1 for c in cs if b[c] > b[x])
                if t[u] + pos + b[x] > mk - 1:
                    continue
                if any(b[c] <= b[x] and t[u] + j + 2 + b[c] > mk - 1
                       for j, c in enumerate(cs)):
                    continue
                key = (t[u] + pos + b[x], rng.random())
                if best is None or key < best[0]:
                    best = (key, u)
            if best is None:
                continue
            u = best[1]
            ch[p].remove(x)
            ch.setdefault(u, []).append(x)
            par[x] = u
            order2, b2, t2 = _evaluate(s, ch)
            mk2 = b2[s]
            ncrit2 = (sum(1 for v in order2 if v != s and t2[v] + b2[v] == mk2)
                      if mk2 == mk else 0)
            if mk2 < mk or (mk2 == mk and ncrit2 < len(crit)):
                order, b, t, mk = order2, b2, t2, mk2
                crit = [v for v in order if v != s and t[v] + b[v] == mk]
                improved = True
                break
            ch[u].remove(x)
            ch[p].append(x)
            par[x] = p
            _evaluate(s, ch)                           # restore the child order
    order, b, t = _evaluate(s, ch)
    return b[s], [(v, c, t[c]) for v in order for c in ch.get(v, ())]


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def forest_ub(V, E, s, iters=16, seed=0, lb=None, time_limit=10.0, polish=2.0):
    """Best schedule over ``iters`` runs of the adaptive forest heuristic (the
    first run is deterministic), followed by the tree local search. Stops as soon
    as the makespan equals ``lb`` or ``time_limit`` seconds have passed (at least
    one run is always made). Returns (makespan, calls)."""
    N = {v: sorted(nb) for v, nb in adjacency(V, E).items()}
    if len(V) <= 1:
        return 0, []
    t0 = time.time()
    best = None
    for it in range(max(1, iters)):
        rng = None if it == 0 else random.Random(seed * 1000003 + it)
        mk, calls = adaptive_forest(N, s, rng)
        if best is None or mk < best[0]:
            best = (mk, calls)
        if (lb is not None and best[0] <= lb) or time.time() - t0 > time_limit:
            break
    if polish and (lb is None or best[0] > lb):
        mk, calls = tree_local_search(N, s, best[1], time_limit=polish,
                                      rng=random.Random(seed), target=lb)
        if mk < best[0]:
            best = (mk, calls)
    return best
