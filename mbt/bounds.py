"""
Polynomial-time lower bounds on tau(G, source).

Bounds implemented
------------------
- eccentricity_bound:    max over v of dist(source, v)
- log_bound:             ceil(log2(n / |S|))
- ihtv_bound:            Algorithm 2 of Ivanova-Haugland-Tvedt 2023
- d_plus_bound:          Haugland 2024 binomial-tree depth profile (single source)

The strongest single-source lower bound returned by ``best_bound`` is
``max(eccentricity, log, ihtv, d_plus)``.
"""

from math import ceil, log2, comb
from .graphs import bfs_distance, adjacency


def eccentricity_bound(V, E, source):
    """tau(G, source) >= max_v dist(source, v)."""
    d = bfs_distance(V, E, source)
    return int(max(d.values()))


def log_bound(V, E, source=None, source_set_size=1):
    """tau(G, S) >= ceil(log2(n / |S|))."""
    n = len(V)
    if n <= source_set_size:
        return 0
    return int(ceil(log2(n / source_set_size)))


def ihtv_bound(V, E, source):
    """Ivanova-Haugland-Tvedt bound (Algorithm 2 of arXiv:2107.06359).

    Procedure: vertices sorted with source first, then non-source by
    degree descending. Each round, every informed vertex with remaining
    budget (``deg - 1`` for non-source) contributes one new information.
    Return the smallest round at which the informed count reaches ``n``.
    """
    N = adjacency(V, E)
    n = len(V)
    if n <= 1:
        return 0

    d_source = len(N[source])
    non_source_degrees = sorted(
        (len(N[v]) for v in V if v != source), reverse=True
    )
    d = [d_source] + non_source_degrees  # 0-indexed: position i has degree d[i]

    a = [0] * (n + 1)  # 1-indexed: a[i] = sends already made by vertex at position i-1
    nu = 1  # number of informed (positions 1..nu)
    t = 0
    while nu < n:
        t += 1
        # Active senders: positions 1..nu with remaining budget.
        budget = lambda i: d[i - 1] - (1 if i > 1 else 0)
        F = [i for i in range(1, nu + 1) if a[i] < budget(i)]
        if not F:
            return None  # shouldn't happen for connected graphs
        new = len(F)
        if nu + new >= n:
            return t
        nu += new
        for i in F:
            a[i] += 1
    return t


def d_plus_bound(V, E, source):
    """Haugland 2024 binomial-tree depth-profile bound (single-source).

    Returns the smallest ``k`` such that for every ``i = 0, ..., k``,
        |{v : dist(source, v) >= i}| <= sum_{j=i}^k binom(k, j).
    """
    d = bfs_distance(V, E, source)
    finite = [int(x) for x in d.values() if x != float('inf')]
    if not finite:
        return 0
    ecc = max(finite)
    n = len(V)
    # Precompute V_i = |{v : dist(source, v) >= i}| for i = 0, ..., ecc
    V_i = [0] * (ecc + 2)
    for dv in finite:
        for i in range(dv + 1):
            V_i[i] += 1

    for k in range(max(ecc, 1), n + 1):
        ok = True
        for i in range(k + 1):
            if i > ecc:
                rhs_count = 0
            else:
                rhs_count = V_i[i]
            # sum_{j=i}^k binom(k, j)
            rhs_bound = sum(comb(k, j) for j in range(i, k + 1))
            if rhs_count > rhs_bound:
                ok = False
                break
        if ok:
            return k
    return n


def best_bound(V, E, source):
    """Maximum of all single-source polynomial-time lower bounds."""
    return max(
        eccentricity_bound(V, E, source),
        log_bound(V, E, source),
        ihtv_bound(V, E, source) or 0,
        d_plus_bound(V, E, source),
    )
