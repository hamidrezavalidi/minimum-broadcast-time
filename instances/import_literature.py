"""
Build the instance sets of the literature in this repository's format
(``name.txt`` edge list with vertices 0..n-1, ``name.src`` with the source) and
write ``manifest.csv``. The ``origin`` column says where each graph comes from;
``pub_lb``/``pub_ub`` are the best single-source bounds published for it (from
``instances/literature/published.csv``) and ``known_tau`` is the optimum when it
is known.

instances/literature
  H{k}_{n}        Harary graphs of Lima et al. (2024). GENERATED here with
                  ``mbt.graphs.harary``; with --lima they are checked to be
                  identical, edge by edge and in the source, to the published
                  files.
  hypercube{d}, cubeconnectedcycles{d}, debruijn{d}, shuffle_exchange{d}
                  Interconnection topologies of Ivanova et al. (2025). GENERATED
                  here; the source (vertex 0) is recovered from the published
                  tables (see INTERCONNECTION below).
  GEO_{n}_{m}     Geometric graphs on the unit sphere in the sizes (n, m) of
                  Ivanova et al. (2025) and Haugland (2024). GENERATED here by the
                  published procedure; the original graphs are not public, so
                  these are graphs of the same kind and size, not the same graphs.
  SW-100-*, SW-1000-*
                  Small-world graphs of the Network Repository (CC BY-SA),
                  CONVERTED from the original files; source = vertex 0.
  BT{d}_RG{p}     Synthetic graphs of Lima et al. (binomial tree on 2^d vertices
                  plus random edges; broadcast time d). CONVERTED from their
                  files. No seed is published, so they cannot be regenerated.

instances/literature_large
  SW-10000-*      Small-world graphs of the Network Repository, CONVERTED.

Raw files (only needed for the CONVERTED groups)
  --nr PATH     folder with the ``SW-*.edges`` files from
                https://networkrepository.com/rand.php (vertices 0..n-1)
  --lima PATH   checkout of https://github.com/alfredolimams/minimum-broadcast-time
                (file format: ``n k m``, m edges with vertices 1..n, k sources)

Usage:
  python instances/import_literature.py                     generated groups only
  python instances/import_literature.py --nr PATH --lima PATH
"""

import argparse
import csv
import glob
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from mbt import graphs                                   # noqa: E402

LIMA = "github.com/alfredolimams/minimum-broadcast-time"

# (k, n, source) of the 16 Harary instances of Lima et al. (source 0-based)
HARARY = [(2, 17, 16), (3, 17, 5), (5, 17, 16), (6, 17, 16), (7, 17, 16),
          (2, 30, 29), (3, 30, 29), (8, 30, 29), (9, 30, 29), (10, 30, 29),
          (2, 50, 49), (3, 50, 49), (11, 50, 49), (20, 50, 49), (21, 50, 49),
          (2, 100, 99)]

# Interconnection topologies of Ivanova et al. (2025), Table A2: instance name,
# generator, dimensions. The source is vertex 0 (the all-zero string):
#  * hypercubes and cube-connected cycles are vertex-transitive;
#  * shuffle-exchange: 0 and its complement are the only vertices with the
#    published source eccentricity (2d - 1), for every d;
#  * de Bruijn: with its self-loop counted in the degree (the published edge counts
#    are 2n - 1, i.e. the two loops are kept), 0 reproduces the published degree
#    bound for all seven d, and for d = 6 the vertices 0 and its complement are
#    the only sources with the published eccentricity and optimum.
# With this source the published optimum is reproduced on 24 of the 25 instances
# by an independent solver (the 25th was not solved in the time allowed).
INTERCONNECTION = [
    ("hypercube", "hypercube", (5, 6, 7, 8, 9, 10)),
    ("cubeconnectedcycles", "cube_connected_cycles", (3, 4, 5, 6, 7)),
    ("debruijn", "de_bruijn", (4, 5, 6, 7, 8, 9, 10)),
    ("shuffle_exchange", "shuffle_exchange", (4, 5, 6, 7, 8, 9, 10)),
]

# (n, m, eccentricity of the source) of the 20 geometric graphs
# (Ivanova et al. 2025, Table A1, single source)
GEOMETRIC = [(400, 1220, 19), (400, 1264, 23), (400, 1779, 13), (400, 1816, 14),
             (600, 1027, 208), (600, 1087, 255), (600, 1833, 32), (600, 1861, 40),
             (800, 1034, 568), (800, 1067, 540), (800, 1868, 118), (800, 1871, 97),
             (1000, 1447, 598), (1000, 1460, 591), (1000, 2792, 43), (1000, 2827, 51),
             (1200, 1940, 603), (1200, 1965, 573), (1200, 3855, 36), (1200, 4075, 36)]


# --------------------------------------------------------------------------- #
# generated groups
# --------------------------------------------------------------------------- #

def sphere_geometric(n, m, ecc, seed):
    """Geometric graph on the unit sphere with exactly m edges (Ivanova et al.
    2025, Section 6.1): points are normalized Gaussian vectors, two points are
    joined when their Euclidean distance is at most r, and c - 1 edges are added
    to join the c components. r is the smallest radius for which the total number
    of edges, including the joining edges, is m. The source is the vertex whose
    eccentricity is closest to ``ecc``, the published value (ties: smallest
    index)."""
    rng = random.Random(seed)
    P = []
    for _ in range(n):
        x, y, z = rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)
        norm = math.sqrt(x * x + y * y + z * z)
        P.append((x / norm, y / norm, z / norm))
    pairs = sorted(((P[a][0] - P[b][0]) ** 2 + (P[a][1] - P[b][1]) ** 2 +
                    (P[a][2] - P[b][2]) ** 2, a, b)
                   for a in range(n) for b in range(a + 1, n))
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    comps, E = n, []
    for g, (_, a, b) in enumerate(pairs, start=1):
        E.append((a, b))
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            comps -= 1
        if g + comps - 1 >= m:           # total grows by 0 or 1 per pair
            break
    # join the components: smallest vertex of each to that of the previous one
    first = {}
    for v in range(n):
        first.setdefault(find(v), v)
    firsts = sorted(first.values())
    for a, b in zip(firsts, firsts[1:]):
        E.append((a, b))
    E = sorted(E)
    V = list(range(n))
    N = graphs.adjacency(V, E)
    best = None
    for v in V:                                    # eccentricity of every vertex
        dist = {v: 0}
        frontier = [v]
        while frontier:
            nxt = []
            for u in frontier:
                for w in N[u]:
                    if w not in dist:
                        dist[w] = dist[u] + 1
                        nxt.append(w)
            frontier = nxt
        gap = abs(max(dist.values()) - ecc)
        if best is None or gap < best[0]:
            best = (gap, v)
    return n, E, best[1]


def generated_items(lima=None):
    items = []
    for k, n, s in HARARY:
        V, E = graphs.harary(k, n)
        name = f"H{k}_{n}"
        origin = "generated (Harary construction); instance of Lima et al."
        if lima:
            g = read_lima(os.path.join(lima, "Experiments", "Harary", "Inputs",
                                       name + ".in"))
            assert g is not None and g[0] == n and g[1] == E and g[2] == s, name
        items.append((name, "Harary", origin, "", (n, E, s)))
    for name, gen, dims in INTERCONNECTION:
        for d in dims:
            V, E = getattr(graphs, gen)(d)
            idx = {v: i for i, v in enumerate(V)}
            E = sorted({(min(idx[a], idx[b]), max(idx[a], idx[b])) for a, b in E
                        if a != b})
            items.append((f"{name}{d}", name.replace("_", " "),
                          "generated; instance of Ivanova et al., source recovered "
                          "from the published tables", "", (len(V), E, 0)))
    for i, (n, m, ecc) in enumerate(GEOMETRIC):
        g = sphere_geometric(n, m, ecc, seed=1000 + i)
        assert len(g[1]) == m, (n, m, len(g[1]))
        items.append((f"GEO_{n}_{m}", "geometric (unit sphere)",
                      "generated by the procedure of Ivanova et al.; same n and m, "
                      "source eccentricity matched; not the original graph", "", g))
    return items


# --------------------------------------------------------------------------- #
# converted groups
# --------------------------------------------------------------------------- #

def read_lima(path):
    """Return (n, edges 0-based, source 0-based) or None for a degenerate file."""
    with open(path) as f:
        rows = [line.split() for line in f if line.strip()]
    n, k, m = (int(x) for x in rows[0])
    if n < 2 or len(rows) < 1 + m + 1:
        return None
    E = {(min(int(a), int(b)) - 1, max(int(a), int(b)) - 1)
         for a, b in rows[1:1 + m] if a != b}
    sources = [int(x) - 1 for row in rows[1 + m:] for x in row]
    if k != 1 or len(sources) != 1:
        return None
    return n, sorted(E), sources[0]


def read_edges(path):
    """Network Repository .edges file (0-based, blank or comma separated)."""
    E = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line[0] in "%#":
                continue
            a, b = (int(x) for x in line.replace(",", " ").split()[:2])
            if a != b:
                E.add((min(a, b), max(a, b)))
    n = 1 + max(max(e) for e in E)
    return n, sorted(E), 0


def small_world_items(nr, sizes):
    items = []
    for size in sizes:
        for path in sorted(glob.glob(os.path.join(nr, f"SW-{size}-*.edges"))):
            items.append((os.path.basename(path)[:-6], "small world",
                          "networkrepository.com (CC BY-SA)", "", read_edges(path)))
    return items


def synthetic_items(lima):
    items = []
    for path in sorted(glob.glob(os.path.join(lima, "Experiments", "Synthetics",
                                              "Inputs", "BT*_RG*.in"))):
        name = os.path.basename(path)[:-3]
        g = read_lima(path)
        if g is not None:                  # broadcast time = d by construction
            items.append((name, "synthetic", LIMA, int(name[2:4]), g))
    return items


# --------------------------------------------------------------------------- #

def published():
    """name -> (pub_lb, pub_ub, reference) from instances/literature/published.csv."""
    path = os.path.join(HERE, "literature", "published.csv")
    out = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row["pub_lb"] != "":
                    out[row["name"]] = (int(row["pub_lb"]), int(row["pub_ub"]),
                                        row["ref"])
    return out


def write_set(folder, items, keep=()):
    """Write the graphs and the manifest. Graphs whose name starts with a prefix in
    ``keep`` were not converted in this call; their files and rows stay as they are."""
    out = os.path.join(HERE, folder)
    os.makedirs(out, exist_ok=True)
    old = []
    if os.path.exists(os.path.join(out, "manifest.csv")):
        with open(os.path.join(out, "manifest.csv"), newline="") as f:
            old = list(csv.DictReader(f))
    for fn in os.listdir(out):
        if fn.endswith((".txt", ".src")) and not fn.startswith(tuple(keep)):
            os.remove(os.path.join(out, fn))
    pub = published()
    rows, skipped = [row for row in old if row["name"].startswith(tuple(keep))], []
    for name, family, origin, known, (n, E, s) in items:
        V = list(range(n))
        if not graphs.is_connected(V, E, source=s) or len(E) == n - 1:
            skipped.append(name)                    # disconnected, or a tree
            continue
        graphs.save_edge_list(V, E, os.path.join(out, f"{name}.txt"))
        with open(os.path.join(out, f"{name}.src"), "w") as f:
            f.write(f"{s}\n")
        lb, ub, ref = pub.get(name, ("", "", ""))
        if known == "" and lb != "" and lb == ub:
            known = lb
        rows.append({"name": name, "family": family, "origin": origin, "n": n,
                     "m": len(E), "source": s, "known_tau": known,
                     "pub_lb": lb, "pub_ub": ub, "pub_ref": ref})
    order = {row["name"]: i for i, row in enumerate(old)}
    rows.sort(key=lambda row: order.get(row["name"], len(order)))
    with open(os.path.join(out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} instances written to {out}"
          + (f" ({len(skipped)} disconnected graphs or trees left out)" if skipped else ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nr", help="folder with the SW-*.edges files")
    p.add_argument("--lima", help="checkout of the repository of Lima et al.")
    args = p.parse_args()
    items = generated_items(args.lima)
    if args.nr:
        items += small_world_items(args.nr, (100, 1000))
    if args.lima:
        items += synthetic_items(args.lima)
    keep = [prefix for prefix, given in (("SW-", args.nr), ("BT", args.lima)) if not given]
    write_set("literature", items, keep)
    if args.nr:
        write_set("literature_large", small_world_items(args.nr, (10000,)))


if __name__ == "__main__":
    main()
