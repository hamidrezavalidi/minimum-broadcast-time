# mbt-haugland

A Python implementation of Haugland (2024)'s stable-set integer
programming formulation for the minimum broadcast time problem
(MBT), strengthened with

* a **disjunctive cut on the source's first call** (this work),
* Haugland's facet-defining clique inequalities **(13a)** and **(13b)**,
  separated dynamically by a fast Gurobi callback,
* the polynomial-time combinatorial lower bounds of Ivanova–Haugland–Tvedt
  (IHTV) and Haugland (`d^+`), composed into the joint
  degree–distance bound `JDD`.

The package accompanies the paper *Strengthening the stable-set
formulation for the minimum broadcast time problem*. It reproduces
the 24-instance benchmark and supports running on the small-world
and random-geometric benchmarks of Haugland (2024).

## Installation

```bash
git clone https://github.com/<user>/mbt-haugland.git
cd mbt-haugland
pip install -r requirements.txt
```

You need a working Gurobi installation; an academic / restricted
license is fine for the small benchmarks. Tested with Gurobi 13.0.2,
Python 3.10+.

To install as a package:

```bash
pip install -e .
```

## Quick start

```python
from mbt.graphs import hypercube
from mbt.solver import solve

V, E = hypercube(3)            # 3-dimensional hypercube
result = solve(V, E, source=0) # source = vertex 0
print(result.tau)              # 3
print(result.lb_combinatorial) # 3
print(result.callback_stats)   # dict with cut counts
```

The `SolveResult` dataclass returned by `solve()` contains:

| field                | meaning                                          |
|----------------------|--------------------------------------------------|
| `tau`                | exact minimum broadcast time τ(G, s)             |
| `lb_ecc`             | eccentricity lower bound                         |
| `lb_log`             | ⌈log₂(n)⌉ lower bound                            |
| `lb_ihtv`            | Ivanova–Haugland–Tvedt 2023 lower bound          |
| `lb_dplus`           | Haugland 2024 `d^+` lower bound                  |
| `lb_combinatorial`   | max of the above                                 |
| `lb_disjunctive`     | strengthened lower bound after disjunctive test  |
| `ub_greedy`          | a greedy BFS-based upper bound                   |
| `time_*`             | per-phase wall-clock times                       |
| `callback_stats`     | `total_calls`, `total_cuts` from the callback    |
| `binary_search_path` | sequence of probed `r` values                    |
| `ip_status`          | Gurobi status of the final IP solve              |

## Reproducing the paper's benchmarks

Generate (or refresh) the instance files:

```bash
PYTHONPATH=. python instances/generate.py --set benchmark
PYTHONPATH=. python instances/generate.py --set rgg
PYTHONPATH=. python instances/generate.py --set small_world
```

Run the 24-instance core benchmark:

```bash
python scripts/run_24_benchmark.py --output results_24.csv
```

Compare the four solver configurations side by side:

```bash
python scripts/compare_methods.py            # all 24
python scripts/compare_methods.py --limit 6  # first 6 only
```

Run Haugland's small-world benchmark (slow):

```bash
python scripts/run_small_world.py --n 1000 --output results_sw1000.csv
python scripts/run_small_world.py --n 10000 --time-limit 3600 --output results_sw10000.csv
```

Solve a single instance from an edge-list file:

```bash
python scripts/run_one.py instances/benchmark/CCC_3.txt --verbose
```

## Algorithm

The solver computes `τ(G, s)` via Haugland's binary search over the
target broadcast round `r`. At each candidate `r`:

1. **Combinatorial bounds** decide whether `r` is below the trivial
   lower bound or above the greedy upper bound; if so, no IP solve
   is needed.
2. **Disjunctive test (preprocessing).** For each neighbour `v` of
   the source, the LP `Hau(G, s, r) ∧ {x¹_{s,v} = 1}` is solved.
   If the max over branches is below `|V| − 1`, we conclude
   `τ > r` and skip the IP. This is the *disjunctive cut* of
   our paper.
3. **IP solve.** Haugland's stable-set IP is solved with Gurobi.
   A `FacetSeparator` callback fires at every B&B node and adds
   violated (13a)/(13b) clique inequalities.

The callback is **fast**: it uses precomputed plain-`dict`
adjacency lists, does not call NetworkX or any other graph
library, and skips any inequality that obviously cannot be
violated by the current LP solution.

For a deeper discussion of the disjunctive cut, the JDD bound,
the cubic-cactus polynomial-time algorithm, and the `O(w)`
approximation on balanced pathwidth-`w` graphs, see
[`docs/ALGORITHM.md`](docs/ALGORITHM.md) and the accompanying
paper.

## Testing

```bash
python -m unittest discover tests -v
```

The test suite covers: graph builders, BFS, combinatorial bounds,
arc-set construction, Haugland's IP LP-vs-IP gap, facet validity,
disjunctive cut, callback correctness, and the end-to-end solver
on 15 instances with known `τ`.

```
Ran 54 tests in 0.05s
OK
```

## Layout

```
mbt-haugland/
├── README.md                 (this file)
├── LICENSE                   (MIT)
├── requirements.txt
├── setup.py
├── .gitignore
│
├── mbt/                      Library
│   ├── __init__.py
│   ├── graphs.py             Graph builders + BFS + greedy heuristic
│   ├── bounds.py             ecc, log, IHTV, d^+ lower bounds
│   ├── haugland.py           Haugland 2024 IP construction
│   ├── facets.py             (13a), (13b) facet enumeration + separation
│   ├── disjunctive.py        Disjunctive first-call cut
│   ├── callbacks.py          Gurobi callback (fast facet separator)
│   └── solver.py             Master solve pipeline
│
├── instances/                Benchmark instances
│   ├── generate.py           Generate from code (idempotent)
│   ├── benchmark/            24-instance core benchmark
│   ├── small_world/          Watts–Strogatz, n ∈ {1000, 10000}
│   └── rgg/                  Random geometric, n ∈ {400, …, 1200}
│
├── scripts/                  Top-level runners
│   ├── run_one.py
│   ├── run_24_benchmark.py
│   ├── run_small_world.py
│   └── compare_methods.py
│
├── tests/                    Unit + integration tests
│   ├── test_graphs.py
│   ├── test_bounds.py
│   ├── test_haugland.py
│   ├── test_disjunctive.py
│   ├── test_facets.py
│   ├── test_callbacks.py
│   └── test_solver.py
│
└── docs/
    ├── ALGORITHM.md           Algorithm / formulation details
    └── INSTANCES.md           Description of each benchmark family
```

## Citing

If you use this package or its algorithms, please cite the
accompanying paper *and* the formulation paper:

```bibtex
@misc{mbt-haugland,
  title  = {Strengthening the stable-set formulation for the
            minimum broadcast time problem},
  author = {Author One and Author Two and Author Three},
  year   = {2026},
}

@article{Haugland2024,
  author  = {Dag Haugland},
  title   = {Tighter bounds on the minimum broadcast time},
  journal = {Discrete Optimization},
  volume  = {51},
  pages   = {100822},
  year    = {2024},
}
```

## License

MIT. See [LICENSE](LICENSE).
