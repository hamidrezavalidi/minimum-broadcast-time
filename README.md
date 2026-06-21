# Minimum Broadcast Time

A bottom-up exact solver and strong bounds for the **Minimum Broadcast Time (MBT)**
problem in the telephone model: given a connected graph `G = (V, E)` and a source
`s`, find the fewest synchronous rounds needed to inform every vertex, where in each
round every informed vertex may call at most one uninformed neighbor.

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Overview

Rather than optimizing the makespan over one monolithic model, the solver works
**from the bottom up**: it drives a lower bound upward with a cheap linear-programming
infeasibility oracle, then asks an integer feasibility question only at the threshold.
The first feasible horizon is the optimum.

The package provides:

- **A bottom-up exact solver** (`mbt/bottomup_hybrid.py`): an LP infeasibility oracle
  that rules out low horizons with a single LP solve each (located by galloping
  search), followed by an integer feasibility finder invoked only at the threshold.
- **A compact feasibility model** (`mbt/bottomup_mw.py`): an objective-free,
  deadline-windowed reformulation of the decision question whose LP relaxation is
  threshold-exact on trees (certified with no integer solve). Paired with an exact
  in-degree cap on dense graphs (and a CP-SAT finder on the highly symmetric Cayley
  star), it is the fastest engine on the benchmark.
- **Lower bounds** (`mbt/jdd.py`, `mbt/tef.py`, `mbt/bounds.py`): combinatorial bounds,
  a polynomial joint degree–distance bound (JDD), a time-expanded flow strengthening
  (TEF), and the LP threshold `r*`.
- **Upper-bound heuristics** (`mbt/heuristics_lit.py`): a graph-greedy multistart
  schedule plus faithful re-implementations of the shortest-path-tree, maximum-matching,
  and TreeBlock heuristics — each returning a schedule checked by a telephone-model
  **feasibility verifier**.
- **Baseline formulations** (`mbt/desousa.py`, `mbt/iht.py`, `mbt/haugland.py`): the
  time-indexed, decision, and stable-set models from the literature, for head-to-head
  comparison.

## Installation

```bash
git clone https://github.com/hamidrezavalidi/minimum-broadcast-time.git
cd minimum-broadcast-time
pip install -r requirements.txt
```

The exact solver requires a working [Gurobi](https://www.gurobi.com) installation (a
free academic license suffices); tested with Gurobi 11 and Python 3.8+. The upper-bound
heuristics and the feasibility verifier are pure Python and need no solver. The optional
CP-SAT feasibility engine requires `ortools` (`pip install ortools`).

Install as a package with `pip install -e .`.

## Quick start

Exact solve (requires Gurobi):

```python
from mbt.graphs import hypercube
from mbt.bottomup_hybrid import solve_hybrid

V, E = hypercube(4)            # Q_4, 16 vertices
res = solve_hybrid(V, E, 0)    # source = vertex 0
print(res.tau, res.proven)     # 4 True
```

Constructive upper bound with a feasibility check (no solver needed):

```python
from mbt.graphs import grid
from mbt.heuristics_lit import ours_ub, verify_broadcast_schedule

V, E = grid(8, 8)
makespan, schedule = ours_ub(V, E, 0)
ok, mk, reason = verify_broadcast_schedule(V, E, 0, schedule)
print(makespan, ok)            # 14 True
```

## Reproducing the experiments

Instances are generated deterministically:

```bash
python instances/generate.py --set all
```

Then run the experiment batches (each writes CSVs to `results_strengthened/`):

```bash
scripts\run_bottomup.bat 600    # exact solver on the interconnection, hard, and RGG suites
scripts\run_mw.bat 600          # compact M_w solver (in-degree cap on dense; CP-SAT on the star)
scripts\run_heuristics.bat      # upper-bound heuristic comparison (pure Python)
scripts\run_compare.bat         # baseline formulations (de Sousa, IHT, Haugland)
```

Every reported broadcast bound is verified to correspond to a feasible telephone-model
schedule.

## Repository layout

```
mbt/                    core library: solver, bounds, heuristics, baselines, verifier
scripts/                runnable experiments (batch files + CLI drivers)
instances/              deterministic benchmark generator and instance suites
tests/                  unit tests
docs/                   algorithm and instance notes
results_strengthened/   precomputed result CSVs
```

Run the tests with `python -m pytest tests`.

## Citation

If you use this code, please cite the accompanying paper:

```bibtex
@misc{mbt,
  title  = {Solving the Minimum Broadcast Time Problem},
  author = {Gumbo, Tofaranashe and Validi, Hamidreza and Hicks, Illya V.},
  year   = {2026},
  note   = {Preprint}
}
```

## License

Released under the [MIT License](LICENSE).
