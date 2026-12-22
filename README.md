# Minimum Broadcast Time

An exact solver for the **minimum broadcast time problem** in the telephone model.
Given a connected graph and a source vertex, find the smallest number of rounds in which a
message can reach all vertices, where an informed vertex calls at most one neighbor per
round.

The repository contains the solver, implementations of methods from the literature, the
instances, and all computational results.

## Method

1. **Lower bound.** A vertex that separates part of the graph from the source must be
   informed early enough. This gives a deadline for every cut vertex and a lower bound
   (`mbt/deadlines.py`).
2. **Upper bound.** A heuristic plans a forest in every round and improves the final
   broadcast tree by local search (`mbt/ub.py`). It builds on the tree-based algorithm of
   Harutyunyan and Shao (2006).
3. **Linear programs** rule out further values from below.
4. **Remaining values** are decided one by one. CP-SAT and Gurobi work on the same model
   side by side, and the first definite answer counts.

The solver returns a proven interval at any time. Steps 3 and 4 are in `mbt/bottomup.py`.

## Installation

```
git clone https://github.com/hamidrezavalidi/minimum-broadcast-time.git
cd minimum-broadcast-time
pip install -r requirements.txt
pip install -e .
```

The solver needs a [Gurobi](https://www.gurobi.com) license; academic licenses are free. The
experiments used Python 3.13, Gurobi 14.0.0, and OR-Tools 9.15. The bounds in steps 1 and 2 need
no solver.

## Example

```python
from mbt.graphs import butterfly
from mbt.bottomup import Config, solve

V, E = butterfly(4)                       # 64 vertices
result = solve(V, E, 0, Config(time_limit=60, threads=8))
print(result["status"], result["lb"], result["ub"])      # optimal 7 7
```

Bounds only, without a solver:

```python
from mbt.deadlines import cut_vertex_deadlines
from mbt.graphs import grid
from mbt.ub import forest_ub

V, E = grid(8, 8)
deadlines, lower = cut_vertex_deadlines(V, E, 0)
upper, calls = forest_ub(V, E, 0, lb=lower)
print(lower, upper)                       # 14 14
```

`calls` lists the calls `(u, v, k)`: vertex `u` calls vertex `v` in round `k`.

## Instances

| Folder | Content | Source |
| --- | --- | --- |
| `instances/literature` | 157 graphs used by Lima et al. (2024), Ivanova et al. (2025), and Haugland (2024), or generated to match them | `import_literature.py` |
| `instances/literature_large` | 27 small-world graphs with 10,000 vertices | `import_literature.py` |
| `instances/additional` | 69 graphs: random regular, small-world, sparse geometric, many cut vertices | `generate_additional.py` |
| `instances/interconnect` | 16 grids, tori, butterflies, star graphs, complete bipartite graphs | `generate.py` |
| `instances/rgg`, `instances/hard` | dense geometric graphs, small-world graphs, and 15 trees (the trees are not used in the timed experiments) | `generate.py` |

Each graph is an edge list (`name.txt`) with its source in `name.src`.

**36 graphs are not included.** The synthetic graphs `BT*` of Lima et al. come from a repository
that states no license. To add them, clone that repository and convert its files:

```
git clone https://github.com/alfredolimams/minimum-broadcast-time.git lima
python instances/import_literature.py --lima lima
```

`instances/literature/NOTICE.md` gives the origin and license of every file.

## Results and experiments

Print the summary tables from the stored results (no solver needed):

```
python scripts/make_tables.py
```

| Table | Files |
| --- | --- |
| `solved`: comparison with exact methods | `results_final/reference.csv`, `baselines.csv` |
| `components`: effect of single components | `results_final/ablation.csv` |
| `bounds`: quality of lower and upper bounds | `results_final/bounds.csv`, `tba.csv` |
| `heuristics`: comparison with published values | `results_final/bounds.csv`, `published_heuristics.csv` |
| `large`: graphs with 10,000 vertices | `results_large/` |

One-hour runs with 24 threads on the hardest graphs with up to 1,000 vertices are in `results_long/`.

Repeat the experiments (several days of computing time):

```
scripts\run_final.bat
scripts\run_large.bat
```

The scripts skip runs that are already in the result files. To start from scratch, move the
folders `results_final`, `results_large`, and `results_long` away first. For a single instance, use for example:

```
python scripts/run_experiments.py reference --only butterfly_5 --time-limit 60 --threads 8 --out results
```

## Tests

```
python -m unittest discover tests
```

## Authors

Tofaranashe Gumbo, Hamidreza Validi, and Illya V. Hicks

## License

The code is released under the [MIT License](LICENSE). Some graphs have their own license; see
`instances/literature/NOTICE.md`.
