"""
Deadlines from cut vertices, and the cut-vertex lower bound DOM.

For a vertex ``v != s`` let ``D(v)`` be the set of vertices that ``v`` separates from
the source ``s`` (the components of ``G - v`` that do not contain ``s``), and let
``H_v = G[D(v) + v]``. Every vertex of ``D(v)`` is informed through ``v``, so in any
broadcast of length ``r`` the vertex ``v`` is informed by round ``r - tau(H_v, v)``.
Any lower bound ``L_v <= tau(H_v, v)`` is therefore a valid deadline. We use

    L_v      = max( lb(H_v, v),  max_k ( k - 1 + B_(k) ) )     B sorted descending
    B_{v,C}  = max( lb(G_{v,C}, v),  max_{w in C} dist(v, w) + L_w )

where ``C`` ranges over the components of ``H_v - v``, ``G_{v,C} = G[C + v]``, and
``lb`` is the largest of the eccentricity, logarithmic, d+ and IHT bounds. The same
recursion at the source (with ``D(s) = V - s``) gives the lower bound
``DOM(G, s) = L_s <= tau(G, s)``. On a tree the recursion is Slater's.

``L_v > 0`` exactly when ``v`` is a cut vertex, so on a 2-connected graph all
deadlines are zero.

Pure Python (no solver, no NetworkX).
"""

from collections import deque

from .graphs import adjacency, bfs_distance
from .bounds import eccentricity_bound, log_bound, ihtv_bound, d_plus_bound


def _sub(N, S):
    """(V, E) of the subgraph induced by the vertex set S."""
    S = set(S)
    V = sorted(S)
    E = [(u, w) for u in V for w in N[u] if w in S and u < w]
    return V, E


def literature_lb(V, E, v):
    """max(eccentricity, log, d+, IHT) for the graph (V, E) with source v."""
    if len(V) <= 1:
        return 0
    return max(eccentricity_bound(V, E, v), log_bound(V, E, v),
               d_plus_bound(V, E, v), ihtv_bound(V, E, v) or 0)


def articulation_points(V, N):
    """Cut vertices of the graph with adjacency N (iterative Tarjan)."""
    disc = {}
    low = {}
    ap = set()
    t = 0
    for root in V:
        if root in disc:
            continue
        disc[root] = low[root] = t
        t += 1
        root_children = 0
        stack = [(root, None, iter(N[root]))]
        while stack:
            u, p, it = stack[-1]
            advanced = False
            for w in it:
                if w == p:
                    continue
                if w not in disc:
                    disc[w] = low[w] = t
                    t += 1
                    if u == root:
                        root_children += 1
                    stack.append((w, u, iter(N[w])))
                    advanced = True
                    break
                low[u] = min(low[u], disc[w])
            if not advanced:
                stack.pop()
                if stack:
                    pu = stack[-1][0]
                    low[pu] = min(low[pu], low[u])
                    if pu != root and low[u] >= disc[pu]:
                        ap.add(pu)
        if root_children > 1:
            ap.add(root)
    return ap


def separated_sets(V, E, s):
    """Return (N, D) where N is the adjacency (sorted lists) and D maps each cut
    vertex v != s to the nonempty set D(v) of vertices it separates from s."""
    N = {v: sorted(nb) for v, nb in adjacency(V, E).items()}
    D = {}
    for v in articulation_points(V, N):
        if v == s:
            continue
        seen = {s}
        q = deque([s])
        while q:
            u = q.popleft()
            for w in N[u]:
                if w != v and w not in seen:
                    seen.add(w)
                    q.append(w)
        d = set(V) - seen - {v}
        if d:
            D[v] = d
    return N, D


def _components(N, S, v):
    """Vertex sets of the components of G[S] - v."""
    S = set(S) - {v}
    out = []
    seen = set()
    for a in S:
        if a in seen:
            continue
        comp = {a}
        seen.add(a)
        q = deque([a])
        while q:
            u = q.popleft()
            for w in N[u]:
                if w in S and w not in seen:
                    seen.add(w)
                    comp.add(w)
                    q.append(w)
        out.append(comp)
    return out


def _recursion(N, S, v, L):
    """Lower bound on tau(G[S], v) by the formula in the module docstring. ``L``
    holds the deadlines already computed for the vertices of S other than v."""
    VS, ES = _sub(N, S)
    best = literature_lb(VS, ES, v)
    Bs = []
    for C in _components(N, S, v):
        Vi, Ei = _sub(N, C | {v})
        b = literature_lb(Vi, Ei, v)
        dist = None
        for w in C:
            lw = L.get(w, 0)
            if lw > 0:
                if dist is None:
                    dist = bfs_distance(Vi, Ei, v)
                b = max(b, int(dist[w]) + lw)
        Bs.append(b)
    Bs.sort(reverse=True)
    for i, b in enumerate(Bs):          # k = i + 1, term k - 1 + B_(k)
        best = max(best, i + b)
    return best


def cut_vertex_deadlines(V, E, s):
    """Return ``(L, dom)``.

    ``L`` maps every cut vertex ``v != s`` to its deadline ``L_v > 0`` (vertices not
    in ``L`` have deadline 0). ``dom`` is the lower bound DOM(G, s) on tau(G, s).
    """
    N, D = separated_sets(V, E, s)
    L = {}
    for v in sorted(D, key=lambda x: len(D[x])):     # increasing |D(v)|
        L[v] = _recursion(N, D[v] | {v}, v, L)
    dom = _recursion(N, set(V), s, L)
    return L, dom
