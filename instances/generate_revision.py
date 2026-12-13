"""
Generate the additional instance sets ``instances/revision/`` and
``instances/revision_large/`` (larger members of the same families).

All instances are connected, are not trees, and are written as edge lists
(``name.txt`` with a ``# n=... m=...`` header, ``name.src`` with the source).
``manifest.csv`` lists every instance with its family, parameters and seed.
Every random family uses its own ``random.Random(seed)``, so the files are
reproducible. Pure Python (no solver, no NetworkX).

Families
--------
interconnection   wrapped butterfly and Harary graphs (cube-connected cycles,
                  de Bruijn and shuffle-exchange graphs up to 1,024 vertices are
                  in ``instances/literature``; hypercubes, grids and tori are left
                  out: the literature bounds and a greedy schedule settle them)
random regular    d in {3, 4, 5}
small world       Watts-Strogatz with rewiring
sparse geometric  random geometric graphs near the connectivity threshold
                  (giant component)
cut-vertex rich   cactus graphs, block graphs, k-ary trees with sibling paths or
                  cycles, spiders of triangles, preferential-attachment trees with
                  extra edges, sparse G(n, p) giant components, and dense clusters
                  joined by bridges

Usage:  python instances/generate_revision.py
"""

import csv
import math
import os
import random
import sys
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from mbt import graphs                                   # noqa: E402
from mbt.deadlines import articulation_points            # noqa: E402


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _normalize(V, E, s):
    """Relabel to 0..n-1 (source keeps its relative position) and deduplicate."""
    idx = {v: i for i, v in enumerate(V)}
    E2 = sorted({(min(idx[a], idx[b]), max(idx[a], idx[b])) for a, b in E if a != b})
    return list(range(len(V))), E2, idx[s]


def _giant(n, E):
    """Largest connected component, relabeled to 0..n'-1."""
    N = {v: set() for v in range(n)}
    for a, b in E:
        N[a].add(b)
        N[b].add(a)
    best, seen = [], set()
    for root in range(n):
        if root in seen:
            continue
        comp = [root]
        seen.add(root)
        q = deque([root])
        while q:
            u = q.popleft()
            for w in sorted(N[u]):
                if w not in seen:
                    seen.add(w)
                    comp.append(w)
                    q.append(w)
        if len(comp) > len(best):
            best = comp
    idx = {v: i for i, v in enumerate(sorted(best))}
    E2 = sorted({(min(idx[a], idx[b]), max(idx[a], idx[b]))
                 for a, b in E if a in idx and b in idx})
    return list(range(len(best))), E2


# --------------------------------------------------------------------------- #
# random families
# --------------------------------------------------------------------------- #

def random_regular(n, d, seed):
    """Uniform simple d-regular graph by the pairing model with rejection;
    connected samples only."""
    rng = random.Random(seed)
    while True:
        stubs = [v for v in range(n) for _ in range(d)]
        rng.shuffle(stubs)
        E = set()
        ok = True
        for i in range(0, len(stubs), 2):
            a, b = stubs[i], stubs[i + 1]
            if a == b or (min(a, b), max(a, b)) in E:
                ok = False
                break
            E.add((min(a, b), max(a, b)))
        if ok:
            V = list(range(n))
            E = sorted(E)
            if graphs.is_connected(V, E, source=0):
                return V, E, 0


def rgg_sparse(n, seed, f=1.0):
    """Random geometric graph with radius f * sqrt(ln n / (pi n)); giant component."""
    rng = random.Random(seed)
    P = [(rng.random(), rng.random()) for _ in range(n)]
    rad2 = (f * math.sqrt(math.log(n) / (math.pi * n))) ** 2
    E = [(a, b) for a in range(n) for b in range(a + 1, n)
         if (P[a][0] - P[b][0]) ** 2 + (P[a][1] - P[b][1]) ** 2 <= rad2]
    V, E = _giant(n, E)
    return V, E, 0


def gnp_giant(n, c, seed):
    """Giant component of G(n, c/n)."""
    rng = random.Random(seed)
    p = c / n
    E = [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < p]
    V, E = _giant(n, E)
    return V, E, 0


def cactus(n, seed, p_edge=0.35):
    """Random cactus: repeatedly attach a pendant edge or a cycle of length 3..6."""
    rng = random.Random(seed)
    V, E = [0], []
    while len(V) < n:
        a = rng.choice(V)
        if rng.random() < p_edge:
            w = len(V)
            V.append(w)
            E.append((a, w))
        else:
            prev = a
            for _ in range(rng.randint(3, 6) - 1):
                w = len(V)
                V.append(w)
                E.append((prev, w))
                prev = w
            E.append((prev, a))
    return V, E, 0


def block_graph(n, seed):
    """Random block graph: repeatedly attach a clique of size 2..5 at a vertex."""
    rng = random.Random(seed)
    V, E = [0], []
    while len(V) < n:
        a = rng.choice(V)
        new = []
        for _ in range(rng.randint(2, 5) - 1):
            w = len(V)
            V.append(w)
            new.append(w)
        cl = [a] + new
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                E.append((cl[i], cl[j]))
    return V, E, 0


def kary_siblings(h, k, cycle=False):
    """Complete k-ary tree of height h whose sibling sets are joined in a path
    (or a cycle)."""
    V, E, level = [0], [], [0]
    for _ in range(h):
        nxt = []
        for u in level:
            ch = []
            for _ in range(k):
                w = len(V)
                V.append(w)
                E.append((u, w))
                ch.append(w)
            for a, b in zip(ch, ch[1:]):
                E.append((a, b))
            if cycle and k >= 3:
                E.append((ch[0], ch[-1]))
            nxt += ch
        level = nxt
    return V, E, 0


def triangle_spider(legs, length):
    """Spider whose legs are chains of triangles sharing cut vertices."""
    V, E = [0], []
    for _ in range(legs):
        prev = 0
        for _ in range(length):
            a = len(V)
            V.append(a)
            b = len(V)
            V.append(b)
            E += [(prev, a), (prev, b), (a, b)]
            prev = b
    return V, E, 0


def ba_plus(n, extra, seed):
    """Preferential-attachment tree plus ``extra`` random edges."""
    rng = random.Random(seed)
    V, E, ends = [0, 1], {(0, 1)}, [0, 1]
    while len(V) < n:
        a = rng.choice(ends)
        w = len(V)
        V.append(w)
        E.add((a, w))
        ends += [a, w]
    while len(E) < n - 1 + extra:
        a, b = rng.sample(V, 2)
        E.add((min(a, b), max(a, b)))
    return V, sorted(E), 0


def bridged_clusters(c, size, p, seed):
    """``c`` connected G(size, p) clusters joined by single edges along a random
    tree on the clusters."""
    rng = random.Random(seed)
    V, E = [], []
    blocks = []
    for _ in range(c):
        while True:
            Ei = [(a, b) for a in range(size) for b in range(a + 1, size)
                  if rng.random() < p]
            if graphs.is_connected(list(range(size)), Ei, source=0):
                break
        off = len(V)
        V += list(range(off, off + size))
        E += [(a + off, b + off) for a, b in Ei]
        blocks.append(off)
    for i in range(1, c):
        j = rng.randrange(i)
        E.append((blocks[j] + rng.randrange(size), blocks[i] + rng.randrange(size)))
    return V, E, 0


# --------------------------------------------------------------------------- #
# the instance list
# --------------------------------------------------------------------------- #

def instances():
    """Yield (name, family, params, seed, V, E, source)."""
    # ---- interconnection ---- #
    for d in (6, 7):
        V, E = graphs.butterfly(d)
        yield f"butterfly_{d}", "wrapped butterfly", f"d={d}", "", V, E, V[0]
    for k, n in ((6, 200), (6, 500), (8, 300)):
        V, E = graphs.harary(k, n)
        yield f"H_{k}_{n}", "Harary", f"k={k},n={n}", "", V, E, V[0]

    # ---- random regular ---- #
    for d in (3, 4, 5):
        for n in (200, 400, 800):
            for seed in (1, 2):
                V, E, s = random_regular(n, d, seed)
                yield f"RR_{n}_{d}_s{seed}", "random regular", f"n={n},d={d}", seed, V, E, s

    # ---- small world ---- #
    for n in (600, 1000):
        for k in (4, 6):
            for beta in (0.1, 0.3):
                seed = 1
                V, E = graphs.watts_strogatz(n, k, beta=beta, seed=seed)
                if graphs.is_connected(V, E, source=0):
                    yield (f"WS_{n}_{k}_b{int(beta * 100)}_s{seed}", "Watts-Strogatz",
                           f"n={n},k={k},beta={beta}", seed, V, E, 0)

    # ---- sparse geometric ---- #
    for n in (300, 500, 800):
        for seed in (1, 2):
            V, E, s = rgg_sparse(n, seed)
            yield f"RGGs_{n}_s{seed}", "sparse geometric", f"n={n},f=1.0", seed, V, E, s

    # ---- cut-vertex rich ---- #
    for n in (300, 600):
        for seed in (1, 2):
            V, E, s = cactus(n, seed)
            yield f"cactus_{n}_s{seed}", "cactus", f"n={n}", seed, V, E, s
            V, E, s = block_graph(n, seed)
            yield f"block_{n}_s{seed}", "block graph", f"n={n}", seed, V, E, s
    for h, k in ((5, 3), (4, 5), (7, 2), (4, 4)):
        V, E, s = kary_siblings(h, k)
        yield f"karysib_h{h}_k{k}", "k-ary siblings (path)", f"h={h},k={k}", "", V, E, s
    for h, k in ((5, 3), (4, 4), (3, 6)):
        V, E, s = kary_siblings(h, k, cycle=True)
        yield f"karycyc_h{h}_k{k}", "k-ary siblings (cycle)", f"h={h},k={k}", "", V, E, s
    for legs, length in ((12, 5), (20, 4), (8, 10)):
        V, E, s = triangle_spider(legs, length)
        yield (f"trispider_{legs}x{length}", "triangle spider",
               f"legs={legs},length={length}", "", V, E, s)
    for n, extra in ((300, 30), (600, 60)):
        for seed in (1, 2):
            V, E, s = ba_plus(n, extra, seed)
            yield (f"baplus_{n}_{extra}_s{seed}", "preferential attachment + edges",
                   f"n={n},extra={extra}", seed, V, E, s)
    for n, c in ((500, 2.0), (800, 2.5)):
        for seed in (1, 2):
            V, E, s = gnp_giant(n, c, seed)
            yield f"gnp_{n}_c{c}_s{seed}", "sparse G(n,p) giant", f"n={n},c={c}", seed, V, E, s
    for c, size, p in ((8, 40, 0.15), (12, 50, 0.12), (20, 30, 0.2)):
        for seed in (1, 2):
            V, E, s = bridged_clusters(c, size, p, seed)
            yield (f"clusters_{c}x{size}_s{seed}", "bridged clusters",
                   f"clusters={c},size={size},p={p}", seed, V, E, s)


def large_instances():
    """Larger members of the same families (set ``revision_large``)."""
    V, E = graphs.cube_connected_cycles(8)
    yield "CCC_8", "cube-connected cycles", "d=8", "", V, E, V[0]
    for k in (11, 12):
        V, E = graphs.de_bruijn(k)
        yield f"dB_2_{k}", "de Bruijn", f"k={k}", "", V, E, V[0]
        V, E = graphs.shuffle_exchange(k)
        yield f"SE_{k}", "shuffle-exchange", f"k={k}", "", V, E, V[0]
    V, E = graphs.butterfly(8)
    yield "butterfly_8", "wrapped butterfly", "d=8", "", V, E, V[0]
    for d in (3, 4, 5):
        for n in (1600, 3200):
            V, E, s = random_regular(n, d, 1)
            yield f"RR_{n}_{d}_s1", "random regular", f"n={n},d={d}", 1, V, E, s
    for n in (2000, 5000):
        for k in (4, 6):
            for beta in (0.1, 0.3):
                V, E = graphs.watts_strogatz(n, k, beta=beta, seed=1)
                if graphs.is_connected(V, E, source=0):
                    yield (f"WS_{n}_{k}_b{int(beta * 100)}_s1", "Watts-Strogatz",
                           f"n={n},k={k},beta={beta}", 1, V, E, 0)
    for n in (2000, 3000):
        V, E, s = rgg_sparse(n, 1)
        yield f"RGGs_{n}_s1", "sparse geometric", f"n={n},f=1.0", 1, V, E, s
    for seed in (1, 2):
        V, E, s = cactus(2000, seed)
        yield f"cactus_2000_s{seed}", "cactus", "n=2000", seed, V, E, s
        V, E, s = block_graph(2000, seed)
        yield f"block_2000_s{seed}", "block graph", "n=2000", seed, V, E, s
        V, E, s = ba_plus(2000, 200, seed)
        yield (f"baplus_2000_200_s{seed}", "preferential attachment + edges",
               "n=2000,extra=200", seed, V, E, s)
        V, E, s = gnp_giant(3000, 2.5, seed)
        yield f"gnp_3000_c2.5_s{seed}", "sparse G(n,p) giant", "n=3000,c=2.5", seed, V, E, s
    for h, k in ((6, 3), (5, 5)):
        V, E, s = kary_siblings(h, k)
        yield f"karysib_h{h}_k{k}", "k-ary siblings (path)", f"h={h},k={k}", "", V, E, s
    V, E, s = kary_siblings(6, 3, cycle=True)
    yield "karycyc_h6_k3", "k-ary siblings (cycle)", "h=6,k=3", "", V, E, s
    for c, size, p in ((30, 60, 0.1), (40, 50, 0.12)):
        V, E, s = bridged_clusters(c, size, p, 1)
        yield (f"clusters_{c}x{size}_s1", "bridged clusters",
               f"clusters={c},size={size},p={p}", 1, V, E, s)


def write_set(folder, generator):
    out = os.path.join(HERE, folder)
    os.makedirs(out, exist_ok=True)
    for fn in os.listdir(out):                      # start from a clean folder
        if fn.endswith((".txt", ".src")) or fn == "manifest.csv":
            os.remove(os.path.join(out, fn))
    rows = []
    for name, family, params, seed, V, E, s in generator():
        V, E, s = _normalize(V, E, s)
        n, m = len(V), len(E)
        if not graphs.is_connected(V, E, source=s):
            print(f"  skip {name}: not connected")
            continue
        if m == n - 1:
            print(f"  skip {name}: tree")
            continue
        graphs.save_edge_list(V, E, os.path.join(out, f"{name}.txt"))
        with open(os.path.join(out, f"{name}.src"), "w") as f:
            f.write(f"{s}\n")
        N = graphs.adjacency(V, E)
        deg = [len(N[v]) for v in V]
        cuts = len(articulation_points(V, {v: sorted(N[v]) for v in V}))
        rows.append({"name": name, "family": family, "params": params, "seed": seed,
                     "n": n, "m": m, "source": s, "min_deg": min(deg),
                     "max_deg": max(deg), "avg_deg": round(2 * m / n, 2),
                     "cut_vertices": cuts})
        print(f"  {name:28s} n={n:5d} m={m:6d} cut vertices={cuts}")
    with open(os.path.join(out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} instances written to {out}")


def main():
    write_set("revision", instances)
    write_set("revision_large", large_instances)


if __name__ == "__main__":
    main()
