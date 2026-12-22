"""
Generate three instance sets as plain edge lists:

* ``interconnect/``  grids, tori, wrapped butterflies, Cayley star graphs, and
                     complete bipartite graphs
* ``rgg/``           random geometric graphs in the unit square, 400 to 1,200
                     vertices
* ``hard/``          larger random geometric graphs, small-world graphs, and trees
                     (k-ary trees and spiders)

Each file has a ``# n=... m=...`` header and one line ``u v`` per edge, with
vertices ``0, ..., n - 1``. The source is in the ``.src`` file of the same name.
The other sets come from ``generate_additional.py`` and ``import_literature.py``.

Usage:  python instances/generate.py [--set rgg|interconnect|hard|all]
"""

import os
import argparse
import sys

# Allow running the script directly: ensure mbt is importable.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt import graphs


# ---------------------------------------------------------------------------
# Random geometric graphs
# ---------------------------------------------------------------------------


def build_rgg():
    """Yield random geometric graphs in the unit square."""
    from math import sqrt, log
    for n, seed in [(400, 1), (400, 2), (600, 1), (600, 2),
                    (800, 1), (800, 2), (1000, 1), (1200, 1)]:
        V, E = graphs.random_geometric(n, seed=seed)
        r = sqrt(log(n) / n) * 1.5
        if not graphs.is_connected(V, E, source=0):
            r *= 1.5
            V, E = graphs.random_geometric(n, r=r, seed=seed)
        if not graphs.is_connected(V, E, source=0):
            continue
        yield (f"RGG-{n}-{seed}", V, E, 0)


# ---------------------------------------------------------------------------
# Interconnection networks
# ---------------------------------------------------------------------------


def build_interconnect():
    """Classic interconnection-network families from the broadcast literature
    (grid, torus, wrapped butterfly, Cayley star graph, complete bipartite)."""
    for r, c in [(6, 6), (8, 8), (10, 10), (12, 12)]:
        V, E = graphs.grid(r, c)
        yield (f"grid_{r}x{c}", V, E, 0)
    for r, c in [(6, 6), (8, 8), (10, 10)]:
        V, E = graphs.torus(r, c)
        yield (f"torus_{r}x{c}", V, E, 0)
    for d in [3, 4, 5]:
        V, E = graphs.butterfly(d)
        yield (f"butterfly_{d}", V, E, 0)
    for k in [4, 5, 6]:
        V, E = graphs.cayley_star(k)
        yield (f"star_{k}", V, E, 0)
    for m, n in [(5, 20), (10, 30), (3, 50)]:
        V, E = graphs.complete_bipartite(m, n)
        yield (f"Kbip_{m}_{n}", V, E, 0)


# ---------------------------------------------------------------------------
# Trees, larger geometric graphs, small-world graphs
# ---------------------------------------------------------------------------


def build_hard():
    """k-ary trees and spiders, larger random geometric graphs, and Watts-Strogatz
    graphs with a high rewiring probability."""
    from math import sqrt, log
    for h, k in [(5, 2), (6, 2), (7, 2), (3, 3), (4, 3), (2, 5), (3, 5), (4, 4)]:
        V, E = graphs.kary_tree(h, k)
        yield (f"kary_h{h}_k{k}", V, E, 0)
    for arms, length in [(5, 4), (6, 5), (8, 4), (4, 8), (10, 4), (6, 8), (12, 5)]:
        V, E, src = graphs.spider(arms, length)
        yield (f"spider_{arms}x{length}", V, E, src)
    for n, seed in [(1500, 1), (1500, 2), (2000, 1)]:
        V, E = graphs.random_geometric(n, seed=seed)
        r = sqrt(log(n) / n) * 1.5
        if not graphs.is_connected(V, E, source=0):
            r *= 1.5
            V, E = graphs.random_geometric(n, r=r, seed=seed)
        if graphs.is_connected(V, E, source=0):
            yield (f"RGG-{n}-{seed}", V, E, 0)
    for n, k, beta, trial in [(200, 4, 0.3, 1), (200, 6, 0.3, 1),
                              (400, 4, 0.3, 1), (400, 6, 0.5, 1), (400, 4, 0.5, 2)]:
        V, E = graphs.watts_strogatz(n, k, beta=beta, seed=trial * 100 + int(beta * 10))
        if graphs.is_connected(V, E, source=0):
            yield (f"WSrw_{n}_{k}_b{int(beta*100)}_t{trial}", V, E, 0)


# ---------------------------------------------------------------------------
# Save to disk
# ---------------------------------------------------------------------------


def save_instances(generator, subdir):
    out_dir = os.path.join(HERE, subdir)
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for name, V, E, source in generator():
        # Sanitize filename for filesystem safety (no parentheses or commas).
        safe = name.replace("(", "_").replace(")", "_").replace(",", "_")
        path = os.path.join(out_dir, f"{safe}.txt")
        graphs.save_edge_list(V, E, path)
        with open(os.path.join(out_dir, f"{safe}.src"), "w") as f:
            f.write(f"{source}\n")
        saved.append((name, len(V), len(E)))
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["rgg", "interconnect", "hard", "all"],
                        default="all")
    args = parser.parse_args()
    targets = []
    if args.set in ("rgg", "all"):
        targets.append(("rgg", build_rgg))
    if args.set in ("interconnect", "all"):
        targets.append(("interconnect", build_interconnect))
    if args.set in ("hard", "all"):
        targets.append(("hard", build_hard))
    for sub, gen in targets:
        saved = save_instances(gen, sub)
        print(f"Generated {len(saved)} instances in instances/{sub}/")
        for name, n, m in saved:
            print(f"  {name:<30} n={n} m={m}")


if __name__ == "__main__":
    main()
