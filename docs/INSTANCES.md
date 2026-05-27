# Benchmark instances

This package ships three benchmark sets, generated programmatically
by `instances/generate.py`.

## Core 24-instance benchmark (`instances/benchmark/`)

Following Ivanova–Haugland–Tvedt (2023) and Haugland (2024).

| Family            | Instances                                  | Source       |
|-------------------|--------------------------------------------|--------------|
| Hypercube         | `Q_3`, `Q_4`, `Q_5`                        | `0`          |
| de-Bruijn         | `dB(2, 3 … 6)`                             | `0`          |
| Shuffle-exchange  | `SE_3`, `SE_4`, `SE_5`                     | `0`          |
| Harary            | `H_{4, 10}`, `H_{4, 16}`, `H_{4, 24}`, `H_{4, 40}` | `0`  |
| Cube-conn. cycles | `CCC_3`, `CCC_4`                           | `(0, 0)`     |
| Watts–Strogatz    | `WS_{10, 4}`, `WS_{16, 6}`, `WS_{20, 4}`, `WS_{32, 6}`, `WS_{40, 4}` | `0` |
| Random geometric  | `RGG_{16}`, `RGG_{24}`, `RGG_{32}`         | `0`          |

These are saved as edge-list `.txt` files with a `.src` file giving
the source vertex.

## Small-world benchmark (`instances/small_world/`)

Following Haugland (2024) Tables 3 and 4. Watts–Strogatz ring
lattices with `n ∈ {1000, 10000}`, `k ∈ {4, 5, 6}` ring neighbours,
rewiring probability `β ∈ {0.1, 0.2, 0.3}`, three random trials each.
108 instances per `n`.

## Random geometric (`instances/rgg/`)

Following Ivanova–Haugland–Tvedt (2023) Table A.5 and Haugland
(2024) Table 2. `n ∈ {400, 600, 800, 1000, 1200}` random points in
the unit square, connected if distance ≤ `r` where
`r = 1.5 √(log n / n)`. Instances are regenerated until connected.

## Generating

```bash
PYTHONPATH=. python instances/generate.py --set benchmark
PYTHONPATH=. python instances/generate.py --set small_world
PYTHONPATH=. python instances/generate.py --set rgg
PYTHONPATH=. python instances/generate.py --set all  # all three
```

Generated files: `<name>.txt` (edge list) and `<name>.src`
(source vertex) per instance. The first line of `.txt` is a
comment `# n=... m=...`. Subsequent lines are edges as `u v`
pairs.

## Loading

```python
from mbt.graphs import load_edge_list
V, E = load_edge_list("instances/benchmark/CCC_3.txt")
```

The `.src` files contain just the source as a single integer (or
tuple, for CCC). The package-provided scripts read these
automatically.
