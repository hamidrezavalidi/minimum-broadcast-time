"""
Tree-based algorithm (TBA) of Harutyunyan and Shao (2006).

    H. A. Harutyunyan and B. Shao. An efficient heuristic for broadcasting in
    networks. Journal of Parallel and Distributed Computing, 66(1):68-76, 2006.

In every round,
  1. a breadth-first search from the informed vertices labels every uninformed
     vertex v with its distance D(v); v is a child of every neighbor u with
     D(u) = D(v) - 1 (so a vertex can have several parents),
  2. every uninformed vertex gets the weight w(v) = max_i (w(c_i) + i) over its
     children in nonincreasing order of weight, and w(v) = 0 without children,
  3. a maximum-weight matching between the informed vertices and their uninformed
     neighbors gives the calls of the round.

The weight of a matching depends only on the uninformed vertices it covers, so a
maximum-weight matching is obtained exactly by taking these vertices in
nonincreasing order of weight and augmenting (the covered sets form a matroid).
This is the basic version, without the tuning parameters of the refined one.
With ``rng`` the ties are broken at random. Pure Python.
"""

import random
import sys
import time

from .graphs import adjacency


def tba_run(N, s, rng=None):
    """One run on the adjacency lists ``N``. Returns (makespan, calls)."""
    n = len(N)
    informed = {s}
    calls = []
    k = 0
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, n + 1000))
    try:
        while len(informed) < n:
            k += 1
            dist = {v: 0 for v in informed}
            layers = [list(informed)]
            while True:
                nxt = []
                for u in layers[-1]:
                    for w in N[u]:
                        if w not in dist:
                            dist[w] = dist[u] + 1
                            nxt.append(w)
                if not nxt:
                    break
                layers.append(nxt)
            if len(dist) < n:
                raise ValueError("graph is not connected")
            wt = {}
            for j in range(len(layers) - 1, 0, -1):
                for v in layers[j]:
                    cs = sorted((wt[c] for c in N[v] if dist[c] == j + 1), reverse=True)
                    wt[v] = max((i + 1 + x for i, x in enumerate(cs)), default=0)
            border = list(layers[1])
            if rng:
                rng.shuffle(border)
            border.sort(key=lambda v: -wt[v])           # stable: ties keep the order
            caller = {}                                 # informed vertex -> callee

            def augment(v, seen):
                nbrs = [u for u in N[v] if dist[u] == 0 and u not in seen]
                if rng:
                    rng.shuffle(nbrs)
                for u in nbrs:
                    if u not in caller:
                        caller[u] = v
                        return True
                for u in nbrs:
                    if u in seen:
                        continue
                    seen.add(u)
                    if augment(caller[u], seen):
                        caller[u] = v
                        return True
                return False

            free = sum(1 for u in informed if any(dist[w] == 1 for w in N[u]))
            for v in border:
                if len(caller) == free:
                    break
                augment(v, set())
            for u, v in caller.items():
                calls.append((u, v, k))
            informed.update(caller.values())
    finally:
        sys.setrecursionlimit(old)
    return k, calls


def tba(V, E, s, iters=1, seed=0, time_limit=None):
    """Best of ``iters`` runs (the first one is deterministic)."""
    N = {v: sorted(nb) for v, nb in adjacency(V, E).items()}
    t0 = time.time()
    best = None
    for it in range(max(1, iters)):
        rng = None if it == 0 else random.Random(seed * 1000003 + it)
        mk, calls = tba_run(N, s, rng)
        if best is None or mk < best[0]:
            best = (mk, calls)
        if time_limit is not None and time.time() - t0 > time_limit:
            break
    return best
