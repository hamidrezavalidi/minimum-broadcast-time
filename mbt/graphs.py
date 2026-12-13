"""
Graph utilities: builders, BFS, adjacency dicts, eccentricity, and a
simple greedy broadcast-time heuristic used as an initial upper bound.

We keep the representation as ``(V, E)`` --- a list of vertices and a
list of undirected edges as ``(u, v)`` pairs. NetworkX is imported only
in functions that explicitly need it (loaders for external formats);
the inner-loop routines used inside Gurobi callbacks rely only on
plain Python ``dict``s for speed.
"""

from collections import deque
import math


def adjacency(V, E):
    """Return adjacency dict: vertex -> set of neighbors."""
    N = {v: set() for v in V}
    for u, v in E:
        if u == v:
            continue
        N[u].add(v)
        N[v].add(u)
    return N


def bfs_distance(V, E, source):
    """Return dict d[v] = shortest-path distance from ``source`` in ``G``.
    Disconnected vertices receive ``math.inf``.
    """
    N = adjacency(V, E)
    d = {v: math.inf for v in V}
    d[source] = 0
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v in N[u]:
            if d[v] == math.inf:
                d[v] = d[u] + 1
                queue.append(v)
    return d


def eccentricity(V, E, source):
    """``max_v dist(source, v)`` (assumes connected; returns ``inf`` otherwise)."""
    d = bfs_distance(V, E, source)
    finite = [x for x in d.values() if x != math.inf]
    return int(max(finite)) if finite else 0


def is_connected(V, E, source=None):
    """Whether ``G`` is connected."""
    if not V:
        return True
    s = source if source is not None else V[0]
    d = bfs_distance(V, E, s)
    return all(d[v] != math.inf for v in V)


def greedy_broadcast_time(V, E, source):
    """Simple BFS-layer greedy upper bound on tau(G, source).

    At round t, every informed vertex calls one uninformed neighbor
    (highest-degree first, breaking ties arbitrarily). Returns the
    round at which all vertices are informed.
    """
    N = adjacency(V, E)
    informed = {source}
    t = 0
    n = len(V)
    while len(informed) < n:
        t += 1
        # Build a maximal matching from informed to uninformed.
        used = set()
        matched = []
        # Sort senders by remaining uninformed-neighbor count (desc).
        senders = sorted(
            informed,
            key=lambda u: sum(1 for w in N[u] if w not in informed),
            reverse=True,
        )
        for u in senders:
            if u in used:
                continue
            # Pick the uninformed neighbor with the most uninformed neighbors itself.
            cands = [w for w in N[u] if w not in informed and w not in used]
            if not cands:
                continue
            cands.sort(
                key=lambda w: sum(1 for x in N[w] if x not in informed),
                reverse=True,
            )
            v = cands[0]
            matched.append((u, v))
            used.add(u)
            used.add(v)
        if not matched:
            return None  # disconnected
        for _, v in matched:
            informed.add(v)
    return t


# ---------------------------------------------------------------------------
# Graph builders for the standard benchmark families
# ---------------------------------------------------------------------------


def path(n):
    """Path ``P_n`` on vertices ``0, ..., n-1``."""
    V = list(range(n))
    E = [(i, i + 1) for i in range(n - 1)]
    return V, E


def cycle(n):
    """Cycle ``C_n`` on ``n`` vertices."""
    if n < 3:
        raise ValueError("cycle needs n >= 3")
    V = list(range(n))
    E = [(i, (i + 1) % n) for i in range(n)]
    return V, E


def star(n):
    """Star ``K_{1, n-1}`` with centre 0 and ``n - 1`` leaves."""
    V = list(range(n))
    E = [(0, i) for i in range(1, n)]
    return V, E


def complete(n):
    """Complete graph ``K_n``."""
    V = list(range(n))
    E = [(i, j) for i in range(n) for j in range(i + 1, n)]
    return V, E


def broom(p, m):
    """Broom ``B_{p, m}``: a path ``s = v_0 - v_1 - ... - v_p`` of length ``p``
    with ``m`` additional leaves attached to ``v_p``.

    The natural source for the broadcast-time experiments is vertex ``0``
    (the end of the handle opposite to the hub).

    Returns ``(V, E)`` with vertex labels:
      - ``0, 1, ..., p`` along the path (so ``p`` is the hub),
      - ``p+1, ..., p+m`` are the leaves attached to the hub.

    Strict-improvement witness for ``JDD`` vs ``max(d+, IHTV_LP)``:
    for ``p >= 2`` and ``m >= 3``,
        ``JDD(B_{p,m}, 0) = tau(B_{p,m}, 0) = p + m``,
    while ``max(d+, IHTV_LP) <= max(p + 1, m + 1)``.
    """
    if p < 1:
        raise ValueError("broom requires p >= 1")
    if m < 1:
        raise ValueError("broom requires m >= 1")
    V = list(range(p + 1 + m))
    E = [(i, i + 1) for i in range(p)]  # path 0 - 1 - ... - p
    hub = p
    for j in range(m):
        E.append((hub, p + 1 + j))
    return V, E


def hypercube(d):
    """``d``-dimensional hypercube ``Q_d`` on ``2^d`` vertices."""
    V = list(range(1 << d))
    E = []
    for v in V:
        for k in range(d):
            u = v ^ (1 << k)
            if v < u:
                E.append((v, u))
    return V, E


def de_bruijn(k):
    """``dB(2, k)`` binary de-Bruijn graph on ``2^k`` vertices.

    Vertex ``v`` (a ``k``-bit string interpreted as an integer) has edges to
    ``(v << 1) & mask``, ``(v << 1 | 1) & mask``, ``v >> 1``, ``v >> 1 | (1 << (k-1))``.
    Multi-edges are merged into simple edges.
    """
    n = 1 << k
    mask = n - 1
    edges = set()
    for v in range(n):
        for shift in [(v << 1) & mask, ((v << 1) | 1) & mask]:
            if v != shift:
                edges.add((min(v, shift), max(v, shift)))
    V = list(range(n))
    return V, sorted(edges)


def shuffle_exchange(k):
    """Shuffle-exchange graph ``SE_k`` on ``2^k`` vertices.

    Edges: shuffle (cyclic left shift) and exchange (flip last bit).
    Self-loops and multi-edges are merged.
    """
    n = 1 << k
    mask = n - 1
    edges = set()
    for v in range(n):
        # Shuffle: cyclic left shift by 1
        s = ((v << 1) & mask) | (v >> (k - 1))
        if v != s:
            edges.add((min(v, s), max(v, s)))
        # Exchange: flip last bit
        e = v ^ 1
        if v != e:
            edges.add((min(v, e), max(v, e)))
    return list(range(n)), sorted(edges)


def harary(k, n):
    """Harary graph ``H_{k, n}`` (Harary 1962): a k-connected graph on ``n``
    vertices with ``ceil(k n / 2)`` edges. Vertex ``i`` is joined to
    ``i +- 1, ..., +- floor(k/2)`` mod ``n``; for odd ``k``, ``i`` is also joined
    to ``i + n/2`` (``n`` even), or to ``i + (n-1)/2`` for ``i = 0..(n-1)/2``
    (``n`` odd)."""
    if n <= k:
        raise ValueError("require n > k")
    V = list(range(n))
    edges = set()
    half = k // 2
    for i in range(n):
        for j in range(1, half + 1):
            u = (i + j) % n
            edges.add((min(i, u), max(i, u)))
    if k % 2:
        if n % 2 == 0:
            for i in range(n // 2):
                edges.add((i, i + n // 2))
        else:
            h = (n - 1) // 2
            for i in range(h + 1):
                u = (i + h) % n
                edges.add((min(i, u), max(i, u)))
    return V, sorted(edges)


def cube_connected_cycles(n):
    """Cube-connected cycles ``CCC_n`` on ``n * 2^n`` vertices.

    Each hypercube vertex is replaced by an ``n``-cycle; vertex ``(i, c)``
    (the ``c``-th cycle vertex of hypercube vertex ``i``) has cycle edges
    to ``(i, c+-1 mod n)`` and a cube edge to ``(i ^ (1<<c), c)``.
    """
    V = [(i, c) for i in range(1 << n) for c in range(n)]
    edges = set()
    for i in range(1 << n):
        for c in range(n):
            cn = (c + 1) % n
            u, v = (i, c), (i, cn)
            edges.add((min(u, v), max(u, v)))
            j = i ^ (1 << c)
            u, v = (i, c), (j, c)
            edges.add((min(u, v), max(u, v)))
    return V, sorted(edges)


def watts_strogatz(n, k, beta=0.0, seed=None):
    """Watts-Strogatz ring lattice ``WS_{n, k}``.

    ``k`` must be even. Each vertex has ``k`` neighbours (``+- 1, ..., +- k/2``)
    in the ring. With ``beta = 0`` (default) it is a pure ring lattice.
    A nonzero ``beta`` rewires each ring edge to a random target with
    probability ``beta``.
    """
    import random
    if k % 2:
        raise ValueError("k must be even")
    if seed is not None:
        random.seed(seed)
    V = list(range(n))
    half = k // 2
    edges = set()
    for i in range(n):
        for j in range(1, half + 1):
            u = (i + j) % n
            edges.add((min(i, u), max(i, u)))
    # Rewire if requested
    if beta > 0:
        E = list(edges)
        for (u, v) in list(E):
            if random.random() < beta:
                edges.discard((u, v))
                tries = 0
                while True:
                    w = random.randrange(n)
                    if w == u:
                        tries += 1
                        if tries > 100:
                            edges.add((u, v))
                            break
                        continue
                    new_edge = (min(u, w), max(u, w))
                    if new_edge in edges or u == w:
                        tries += 1
                        if tries > 100:
                            edges.add((u, v))
                            break
                        continue
                    edges.add(new_edge)
                    break
    return V, sorted(edges)


def random_geometric(n, r=None, seed=42):
    """Random geometric graph on ``[0, 1]^2``.

    If ``r`` is ``None``, sets ``r`` slightly above the connectivity threshold.
    """
    import random
    if seed is not None:
        random.seed(seed)
    pts = [(random.random(), random.random()) for _ in range(n)]
    if r is None:
        r = math.sqrt(math.log(n) / n) * 1.5
    V = list(range(n))
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = pts[i][0] - pts[j][0]
            dy = pts[i][1] - pts[j][1]
            if dx * dx + dy * dy <= r * r:
                edges.append((i, j))
    return V, edges


# ---------------------------------------------------------------------------
# Additional interconnection-network and bottleneck families
# ---------------------------------------------------------------------------


def grid(rows, cols):
    """2D mesh on ``rows*cols`` vertices (vertex ``r*cols+c``)."""
    idx = lambda r, c: r * cols + c
    V = list(range(rows * cols)); E = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                E.append((idx(r, c), idx(r, c + 1)))
            if r + 1 < rows:
                E.append((idx(r, c), idx(r + 1, c)))
    return V, E


def torus(rows, cols):
    """2D torus: ``grid`` with wrap-around in both directions."""
    idx = lambda r, c: r * cols + c
    V = list(range(rows * cols)); E = set()
    for r in range(rows):
        for c in range(cols):
            a = idx(r, c)
            for b in (idx(r, (c + 1) % cols), idx((r + 1) % rows, c)):
                if a != b:
                    E.add((min(a, b), max(a, b)))
    return V, sorted(E)


def butterfly(d):
    """Wrapped butterfly ``BF(d)`` on ``d * 2^d`` vertices.

    Vertex ``(level, w)`` with ``level in 0..d-1`` and ``w`` a ``d``-bit word
    connects to ``(level+1 mod d, w)`` (straight) and ``(level+1 mod d, w XOR
    2^level)`` (cross)."""
    idx = {}; nid = 0
    for lev in range(d):
        for w in range(1 << d):
            idx[(lev, w)] = nid; nid += 1
    V = list(range(nid)); E = set()
    for lev in range(d):
        nl = (lev + 1) % d
        for w in range(1 << d):
            u = idx[(lev, w)]
            for b in (idx[(nl, w)], idx[(nl, w ^ (1 << lev))]):
                if u != b:
                    E.add((min(u, b), max(u, b)))
    return V, sorted(E)


def cayley_star(k):
    """``k``-star graph ``S_k``: vertices are the ``k!`` permutations of
    ``1..k``; two are adjacent iff one is obtained from the other by swapping
    the first symbol with the symbol in some other position. Degree ``k-1``."""
    from itertools import permutations
    perms = list(permutations(range(1, k + 1)))
    idx = {p: i for i, p in enumerate(perms)}
    V = list(range(len(perms))); E = set()
    for p in perms:
        for i in range(1, k):
            q = list(p); q[0], q[i] = q[i], q[0]; q = tuple(q)
            a, b = idx[p], idx[q]
            E.add((min(a, b), max(a, b)))
    return V, sorted(E)


def complete_bipartite(m, n):
    """``K_{m,n}``: parts ``0..m-1`` and ``m..m+n-1``, all cross edges."""
    V = list(range(m + n))
    E = [(a, m + b) for a in range(m) for b in range(n)]
    return V, E


def kary_tree(h, k):
    """Complete ``k``-ary tree of height ``h``, rooted at ``0``."""
    V = [0]; E = []; frontier = [0]; nid = 1
    for _ in range(h):
        nf = []
        for u in frontier:
            for _ in range(k):
                V.append(nid); E.append((u, nid)); nf.append(nid); nid += 1
        frontier = nf
    return V, E


def spider(arms, length):
    """Hub ``0`` with ``arms`` disjoint paths of ``length`` edges each.

    Returns ``(V, E, source)`` where ``source`` is the tip of the first arm
    (the hard broadcast source: far from the hub, which is the bottleneck)."""
    hub = 0; V = [hub]; E = []; nid = 1; tips = []
    for _ in range(arms):
        prev = hub
        for _ in range(length):
            V.append(nid); E.append((prev, nid)); prev = nid; nid += 1
        tips.append(prev)
    return V, E, tips[0]


# ---------------------------------------------------------------------------
# Loaders / dumpers for the external benchmark files
# ---------------------------------------------------------------------------


def load_edge_list(path_to_file):
    """Load a simple edge list (one ``u v`` per line, vertices are integers)."""
    edges = []
    vertices = set()
    with open(path_to_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('%'):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u, v = int(parts[0]), int(parts[1])
            if u == v:
                continue
            vertices.add(u)
            vertices.add(v)
            edges.append((min(u, v), max(u, v)))
    edges = sorted(set(edges))
    return sorted(vertices), edges


def save_edge_list(V, E, path_to_file):
    """Save graph as edge list."""
    with open(path_to_file, 'w') as f:
        f.write(f"# n={len(V)} m={len(E)}\n")
        for u, v in E:
            f.write(f"{u} {v}\n")
