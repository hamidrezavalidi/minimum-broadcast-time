"""
Generate (or save) all benchmark instances used in our paper.

Three benchmark sets:

* ``benchmark/``        --- 24-instance benchmark of seven graph
  families (hypercube, de-Bruijn, shuffle-exchange, Harary,
  cube-connected cycles, Watts-Strogatz, RGG).
* ``small_world/``     --- Watts-Strogatz instances of sizes 1000 and
  10000, following Haugland 2024.
* ``rgg/``              --- random geometric graphs of sizes 400, 600,
  800, 1000, 1200, following Ivanova et al. 2023.

Each instance is saved as a plain edge list (``# n=... m=...`` header,
then ``u v`` on each line with vertices relabeled as integers
``0, 1, ..., n - 1``).  The source vertex (as an integer after
relabeling) is saved alongside as a ``.src`` file.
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
# Relabel any graph to integer vertices 0..n-1; keep source consistent.
# ---------------------------------------------------------------------------


def relabel(V, E, source):
    label = {v: i for i, v in enumerate(V)}
    V_new = list(range(len(V)))
    E_new = [(label[u], label[v]) for u, v in E]
    return V_new, E_new, label[source]


# ---------------------------------------------------------------------------
# 24-instance core benchmark
# ---------------------------------------------------------------------------


def build_24_benchmark():
    """Yield (name, V, E, source) for the 24-instance benchmark.

    Vertices are integers 0..n-1; tuple-vertex graphs (CCC) are
    relabeled before being yielded.
    """
    for d in [3, 4, 5]:
        V, E = graphs.hypercube(d)
        yield (f"Q_{d}", V, E, 0)
    for k in [3, 4, 5, 6]:
        V, E = graphs.de_bruijn(k)
        yield (f"dB(2,{k})", V, E, 0)
    for k in [3, 4, 5]:
        V, E = graphs.shuffle_exchange(k)
        yield (f"SE_{k}", V, E, 0)
    for n in [10, 16, 24, 40]:
        V, E = graphs.harary(4, n)
        yield (f"H_4_{n}", V, E, 0)
    for n in [3, 4]:
        V, E = graphs.cube_connected_cycles(n)
        V, E, src = relabel(V, E, (0, 0))
        yield (f"CCC_{n}", V, E, src)
    for n, k in [(10, 4), (16, 6), (20, 4), (32, 6), (40, 4)]:
        V, E = graphs.watts_strogatz(n, k, beta=0.0)
        yield (f"WS_{n}_{k}", V, E, 0)
    for n in [16, 24, 32]:
        V, E = graphs.random_geometric(n, seed=42)
        yield (f"RGG_{n}", V, E, 0)


# ---------------------------------------------------------------------------
# Haugland small-world instances
# ---------------------------------------------------------------------------


def build_small_world():
    """Yield WS instances of size 1000 and 10000 following Haugland 2024."""
    for n in [1000, 10000]:
        for k in [4, 5, 6]:
            for beta_idx, beta in enumerate([0.1, 0.2, 0.3], start=1):
                for trial in [1, 2, 3]:
                    V, E = graphs.watts_strogatz(
                        n, k, beta=beta, seed=trial * 100 + beta_idx
                    )
                    yield (f"SW-{n}-{k}-{beta_idx}-trial{trial}", V, E, 0)


# ---------------------------------------------------------------------------
# RGG instances (subset)
# ---------------------------------------------------------------------------


def build_rgg():
    """Yield RGG instances at various sizes, following Ivanova et al."""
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
# Interconnection-network topologies (breadth)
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
# Bottleneck / irregular families that exercise the IP (large bound gaps)
# ---------------------------------------------------------------------------


def build_hard():
    """Families where the combinatorial bounds leave a gap, so the IP fires:
    complete k-ary trees and spiders (our integrality-gap witnesses), larger
    random geometric graphs, and high-rewiring Watts-Strogatz graphs."""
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
    parser.add_argument("--set", choices=["benchmark", "small_world", "rgg",
                                          "interconnect", "hard", "all"],
                        default="all")
    args = parser.parse_args()
    targets = []
    if args.set in ("benchmark", "all"):
        targets.append(("benchmark", build_24_benchmark))
    if args.set in ("rgg", "all"):
        targets.append(("rgg", build_rgg))
    if args.set in ("small_world", "all"):
        targets.append(("small_world", build_small_world))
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
