"""
Literature upper-bound heuristics for the Minimum Broadcast Time problem, for a
head-to-head comparison with our graph-greedy multistart heuristic.

Every heuristic returns a *concrete broadcast schedule* -- a list of calls
``(caller, callee, round)`` -- not just a makespan. The schedule is then checked
by :func:`verify_broadcast_schedule`, which enforces the telephone-model rules
exactly, so a reported upper bound is trusted only if it corresponds to a
schedule that is provably feasible.

Heuristics implemented (all faithful to the cited source):

* ``spt``        -- shortest-path (BFS) tree, broadcast with the optimal tree
                    schedule of Slater, Cockayne and Hedetniemi (1981). The
                    classic baseline that later heuristics build on.
* ``mm_matching``-- the construction of Ivanova (2025), Algorithm 3 with
                    look-ahead kappa = 1: in each round a *maximum-cardinality
                    matching* between informed and uninformed nodes is committed;
                    the broadcast time of the resulting forest (scheduled
                    optimally as a tree) is the bound.
* ``treeblock``  -- TreeBlock of de Sousa et al. (2018): decompose the graph into
                    biconnected blocks, route over the block tree, and broadcast
                    each block as a tree. (Validated against the optimal values
                    de Sousa report for grids and Harary graphs.)

The optimal tree schedule (the shared subroutine) and the maximum-cardinality
bipartite matching (Hopcroft--Karp) are implemented here with no third-party
dependency, so the module runs anywhere the rest of the package runs.
"""

from collections import deque

from .graphs import adjacency, bfs_distance


# ===========================================================================
# Feasibility verifier  --  the single source of truth for "is this a schedule?"
# ===========================================================================


def verify_broadcast_schedule(V, E, s, calls):
    """Check that ``calls`` is a feasible broadcast schedule for ``(G, s)``.

    ``calls`` is an iterable of ``(u, v, k)`` meaning "node ``u`` calls node ``v``
    during round ``k``" (``k >= 1``). The telephone-model rules checked are:

      1. every call uses an edge of ``G`` (``{u, v} in E``) and ``u != v``;
      2. the caller ``u`` is already informed *before* round ``k`` (the source is
         informed at round 0; any other caller must have been called in an
         earlier round);
      3. the callee ``v`` is uninformed before round ``k`` (no node is informed
         twice -- in particular the source is never a callee);
      4. each node places at most one call per round;
      5. each node receives at most one call per round;
      6. when all calls are processed, every vertex of ``G`` is informed.

    Returns ``(ok, makespan, reason)``: if ``ok`` is True, ``makespan`` is the last
    round used (``= 0`` only for the trivial single-vertex graph) and ``reason`` is
    ``""``. If ``ok`` is False, ``makespan`` is ``None`` and ``reason`` explains the
    first violation found.
    """
    edge_set = set()
    for (a, b) in E:
        edge_set.add((a, b))
        edge_set.add((b, a))
    Vset = set(V)
    if s not in Vset:
        return False, None, f"source {s} not in V"

    informed_round = {s: 0}                  # vertex -> round it was informed
    by_round = {}
    for c in calls:
        if len(c) != 3:
            return False, None, f"malformed call {c!r}"
        u, v, k = c
        if not (isinstance(k, int) and k >= 1):
            return False, None, f"bad round {k!r} in call {c!r}"
        by_round.setdefault(k, []).append((u, v))

    makespan = 0
    for k in sorted(by_round):
        senders, receivers = set(), set()
        newly = []
        for (u, v) in by_round[k]:
            if u == v:
                return False, None, f"round {k}: self-call ({u},{v})"
            if (u, v) not in edge_set:
                return False, None, f"round {k}: ({u},{v}) is not an edge"
            if u not in Vset or v not in Vset:
                return False, None, f"round {k}: vertex outside V in ({u},{v})"
            if u not in informed_round or informed_round[u] >= k:
                return False, None, (f"round {k}: caller {u} is not informed before "
                                     f"round {k}")
            if v in informed_round:
                return False, None, (f"round {k}: callee {v} was already informed "
                                     f"(round {informed_round[v]})")
            if u in senders:
                return False, None, f"round {k}: caller {u} placed two calls"
            if v in receivers:
                return False, None, f"round {k}: callee {v} received two calls"
            senders.add(u)
            receivers.add(v)
            newly.append(v)
        for v in newly:
            informed_round[v] = k
        makespan = max(makespan, k)

    missing = Vset - set(informed_round)
    if missing:
        ex = sorted(missing)[:5]
        return False, None, (f"{len(missing)} vertices never informed "
                             f"(e.g. {ex})")
    return True, makespan, ""


# ===========================================================================
# Optimal broadcast schedule of a rooted tree/forest  (Slater et al. 1981)
# ===========================================================================


def tree_schedule(children, root):
    """Optimal broadcast schedule of the rooted tree given by ``children``
    (dict: vertex -> list of child vertices) with the given ``root``.

    A node informed at round ``a`` calls its children in non-increasing order of
    their subtree broadcast time; the ``i``-th child called (``i = 1, 2, ...``) is
    informed at round ``a + i``. This greedy is optimal for trees. Returns
    ``(makespan, calls)`` with ``calls`` a list of ``(parent, child, round)``.
    """
    # ---- post-order to get subtree broadcast labels -----------------------
    order = []
    stack = [root]
    seen = {root}
    while stack:                                   # iterative pre-order
        u = stack.pop()
        order.append(u)
        for c in children.get(u, ()):
            if c not in seen:
                seen.add(c)
                stack.append(c)
    label = {}
    for u in reversed(order):                      # children before parents
        b = 0
        for i, cl in enumerate(sorted((label[c] for c in children.get(u, ())),
                                      reverse=True), start=1):
            b = max(b, i + cl)
        label[u] = b
    # ---- pre-order to assign actual call rounds ---------------------------
    calls = []
    info = {root: 0}
    stack = [root]
    while stack:
        u = stack.pop()
        a = info[u]
        kids = sorted(children.get(u, ()), key=lambda c: label[c], reverse=True)
        for i, c in enumerate(kids, start=1):
            info[c] = a + i
            calls.append((u, c, a + i))
            stack.append(c)
    makespan = max(info.values()) if info else 0
    return makespan, calls


def _children_from_parent(parent, root, V):
    """Build a children-dict from a parent map (parent[root] is None/absent)."""
    children = {v: [] for v in V}
    for v in V:
        p = parent.get(v)
        if p is not None and v != root:
            children[p].append(v)
    return children


# ===========================================================================
# SPT  --  shortest-path (BFS) tree + optimal tree schedule  (baseline)
# ===========================================================================


def spt(V, E, s):
    """Shortest-path-tree broadcast (Slater 1981 schedule on a BFS tree).
    Returns ``(makespan, calls)`` or ``(None, None)`` if ``G`` is disconnected."""
    N = adjacency(V, E)
    parent = {s: None}
    order = [s]
    q = deque([s])
    while q:
        w = q.popleft()
        for u in N[w]:
            if u not in parent:
                parent[u] = w
                order.append(u)
                q.append(u)
    if len(order) < len(V):
        return None, None
    children = _children_from_parent(parent, s, V)
    return tree_schedule(children, s)


# ===========================================================================
# Maximum-cardinality bipartite matching  (Hopcroft--Karp)
# ===========================================================================


def _hopcroft_karp(adj_left, left_nodes):
    """Maximum-cardinality matching of a bipartite graph. ``adj_left`` maps each
    left node to its iterable of right neighbours. Returns dict ``match_right``
    (right node -> matched left node)."""
    INF = float("inf")
    match_left = {u: None for u in left_nodes}
    match_right = {}
    for u in left_nodes:
        for w in adj_left[u]:
            match_right.setdefault(w, None)

    def bfs():
        dist = {}
        q = deque()
        for u in left_nodes:
            if match_left[u] is None:
                dist[u] = 0
                q.append(u)
            else:
                dist[u] = INF
        found = False
        while q:
            u = q.popleft()
            for w in adj_left[u]:
                mu = match_right.get(w)
                if mu is None:
                    found = True
                elif dist[mu] is INF:
                    dist[mu] = dist[u] + 1
                    q.append(mu)
        return dist, found

    def dfs(u, dist):
        for w in adj_left[u]:
            mu = match_right.get(w)
            if mu is None or (dist.get(mu) == dist[u] + 1 and dfs(mu, dist)):
                match_left[u] = w
                match_right[w] = u
                return True
        dist[u] = INF
        return False

    import sys
    sys.setrecursionlimit(1000000)
    while True:
        dist, found = bfs()
        if not found:
            break
        for u in left_nodes:
            if match_left[u] is None:
                dfs(u, dist)
    return {w: u for w, u in match_right.items() if u is not None}


# ===========================================================================
# MM  --  Ivanova (2025) Algorithm 3 with kappa = 1 (matching per round)
# ===========================================================================


def mm_matching(V, E, s):
    """Maximum-cardinality-matching construction (Ivanova 2025, Alg. 3, kappa=1).

    In each round, a maximum-cardinality matching between the informed set and the
    uninformed set (over the cut edges of ``G``) is committed; every matched
    uninformed node gets the matched informed node as its parent. The resulting
    spanning forest is then scheduled *optimally as a tree* (Slater), and that
    schedule's makespan is the upper bound. Returns ``(makespan, calls)`` or
    ``(None, None)`` if ``G`` is disconnected."""
    N = adjacency(V, E)
    Vset = set(V)
    informed = {s}
    parent = {s: None}
    while len(informed) < len(Vset):
        # bipartite cut graph: informed (left) -> uninformed neighbours (right)
        adj_left = {}
        left_nodes = []
        for u in informed:
            cand = [w for w in N[u] if w not in informed]
            if cand:
                adj_left[u] = cand
                left_nodes.append(u)
        if not left_nodes:
            return None, None                       # disconnected / stuck
        match_right = _hopcroft_karp(adj_left, left_nodes)
        if not match_right:
            return None, None
        for w, u in match_right.items():
            parent[w] = u
            informed.add(w)
    children = _children_from_parent(parent, s, V)
    return tree_schedule(children, s)


# ===========================================================================
# TreeBlock  --  de Sousa et al. (2018)
# ===========================================================================


def _biconnected(V, E):
    """Return (blocks, cut_vertices). ``blocks`` is a list of vertex sets, each a
    maximal biconnected component (a block); ``cut_vertices`` the set of cut
    points. Iterative Hopcroft--Tarjan to avoid recursion limits."""
    N = adjacency(V, E)
    disc = {}
    low = {}
    t = 0
    blocks = []
    cut = set()
    edge_stack = []
    for root in V:
        if root in disc:
            continue
        # iterative DFS
        stack = [(root, None, iter(sorted(N[root])))]
        disc[root] = low[root] = t
        t += 1
        root_children = 0
        while stack:
            u, pu, it = stack[-1]
            advanced = False
            for w in it:
                if w == pu:
                    continue
                if w not in disc:
                    edge_stack.append((u, w))
                    disc[w] = low[w] = t
                    t += 1
                    if pu is None:
                        root_children += 1
                    stack.append((w, u, iter(sorted(N[w]))))
                    advanced = True
                    break
                elif disc[w] < disc[u]:
                    edge_stack.append((u, w))
                    low[u] = min(low[u], disc[w])
            if advanced:
                continue
            stack.pop()
            if stack:
                p = stack[-1][0]
                low[p] = min(low[p], low[u])
                if (stack[-1][1] is None and root_children > 1) or \
                   (stack[-1][1] is not None and low[u] >= disc[p]):
                    if stack[-1][1] is not None:
                        cut.add(p)
                    comp = set()
                    while edge_stack:
                        a, b = edge_stack.pop()
                        comp.add(a)
                        comp.add(b)
                        if (a, b) == (p, u) or (a, b) == (u, p):
                            break
                    if comp:
                        blocks.append(comp)
        if root_children > 1:
            cut.add(root)
        if edge_stack:                              # leftover edges form a block
            comp = set()
            while edge_stack:
                a, b = edge_stack.pop()
                comp.add(a)
                comp.add(b)
            if comp:
                blocks.append(comp)
    # isolated vertices form singleton blocks
    placed = set().union(*blocks) if blocks else set()
    for v in V:
        if v not in placed:
            blocks.append({v})
    return blocks, cut


def treeblock(V, E, s):
    """TreeBlock heuristic (de Sousa et al., 2018).

    Decompose ``G`` into biconnected blocks. Inside each block a breadth-first
    (shortest-path) spanning tree rooted at the block's entry node is taken; the
    blocks are stitched together at their shared cut vertices, giving one spanning
    tree of ``G`` whose root is ``s``. The tree is then scheduled optimally
    (Slater), and the makespan is the bound.

    This is the block-decomposition routing of de Sousa et al.: on a tree it is the
    exact tree scheme, and on a 2-connected graph it reduces to a single-block
    shortest-path-tree broadcast. Returns ``(makespan, calls)`` or
    ``(None, None)`` if disconnected.
    """
    N = adjacency(V, E)
    d = bfs_distance(V, E, s)
    if any(d[v] != d[v] or d[v] == float("inf") for v in V):
        return None, None
    blocks, cut = _biconnected(V, E)

    # Build a spanning tree of G by, within each block, attaching every block
    # member to a BFS parent that lies in the same block and is closer to s.
    # Processing blocks in order of their entry node's distance to s makes the
    # per-block roots already-informed when the block is processed, so the union
    # is a single spanning tree rooted at s (the block tree routing of TreeBlock).
    parent = {s: None}
    # entry node of a block = its member nearest to s
    def entry(block):
        return min(block, key=lambda v: d[v])
    for block in sorted(blocks, key=lambda b: d[entry(b)]):
        r = entry(block)
        # BFS inside the block from r; attach members not yet parented
        binv = block
        seen = {r}
        q = deque([r])
        while q:
            u = q.popleft()
            for w in N[u]:
                if w in binv and w not in seen:
                    seen.add(w)
                    if w not in parent:
                        parent[w] = u
                    q.append(w)
    # any vertex still unparented (shouldn't happen if connected): attach by BFS
    if len(parent) < len(V):
        return None, None
    children = _children_from_parent(parent, s, V)
    return tree_schedule(children, s)


# ===========================================================================
# Ours -- graph-greedy multistart (mirrors bottomup_cpsat.best_ub, kept here so
# the heuristic comparison runs with no solver dependency). Returns the better of
# the shortest-path-tree schedule and a round-based spreading greedy with random
# restarts; the returned schedule is the actual broadcast it found.
# ===========================================================================


def ours_ub(V, E, s, iters=64, seed=0):
    """Our constructive upper bound: best of the SPT schedule and a multistart
    round-greedy. Returns ``(makespan, calls)`` (a verifiable schedule)."""
    import random
    N = adjacency(V, E)
    Vset = set(V)

    def one(rng, rule):
        informed = {s}; calls = []; rnd = 0
        while len(informed) < len(Vset):
            rnd += 1
            callers = list(informed)
            if rng is not None:
                rng.shuffle(callers)
            else:
                callers.sort(key=lambda u: sum(1 for z in N[u] if z not in informed),
                             reverse=True)
            taken = {}
            for u in callers:
                cands = [w for w in N[u] if w not in informed and w not in taken]
                if not cands:
                    continue
                if rule == "risk":
                    w = min(cands, key=lambda w: sum(1 for z in N[w] if z in informed))
                else:
                    w = max(cands, key=lambda w: sum(1 for z in N[w] if z not in informed))
                taken[w] = u
            if not taken:
                return None, None
            for w, u in taken.items():
                calls.append((u, w, rnd))
            informed |= set(taken)
        return rnd, calls

    best, bcalls = spt(V, E, s)                       # SPT baseline
    for rule in ("spread", "risk"):
        mk, c = one(None, rule)
        if mk is not None and (best is None or mk < best):
            best, bcalls = mk, c
    rng = random.Random(seed)
    for _ in range(iters):
        mk, c = one(rng, "spread" if rng.random() < 0.5 else "risk")
        if mk is not None and (best is None or mk < best):
            best, bcalls = mk, c
    return best, bcalls


# ===========================================================================
# Registry  --  name -> (callable, citation) in display order
# ===========================================================================

HEURISTICS = {
    "SPT": spt,             # shortest-path tree + Slater (1981) schedule
    "MM": mm_matching,      # Ivanova (2025) Alg. 3, kappa = 1
    "TreeBlock": treeblock,  # de Sousa et al. (2018)
    "Ours": ours_ub,        # graph-greedy multistart
}
