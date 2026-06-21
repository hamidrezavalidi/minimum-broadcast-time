# Algorithm details

This document describes the solver pipeline implemented in this
package. The notation follows Haugland (2024).

## Problem

Given a connected undirected graph `G = (V, E)` and a source
`s ∈ V`, the minimum broadcast time `τ(G, s)` is the minimum
number of rounds required to spread a message from `s` to all
other vertices under the *telephone model* (at each round, every
informed vertex may call at most one of its uninformed neighbors).

## Haugland's stable-set formulation

Build the arc set `A` of ordered pairs `(u, v)` with `{u, v} ∈ E`,
`v ≠ s`, and a path from `s` to `u` in `G \ {v}`. For each arc
`(u, v) ∈ A`, let `δ_{u,v} = dist(s, u) + 1` be the earliest
possible round at which `u` can call `v`. Let `d_u = dist(s, u)`.

For a target round `r ≥ d(G, s)`:

```
ν(G, s, r) = max ∑_{(u,v) ∈ A} ∑_{k=δ_{u,v}}^r x^k_{u,v}
s.t.
  (8)  ∑_v ∑_k x^k_{v,u} ≤ 1                                          u ∈ V \ {s}
  (9)  ∑_v x^1_{s,v} ≤ 1
  (10) ∑_v x^k_{s,v} ≤ ∑_v x^{k-1}_{s,v}                              k = 2,…,r
  (11) ∑_{v: δ_{u,v}≤k} x^k_{u,v} ≤ ∑_{v: δ_{v,u}<k} x^{k-1}_{v,u}
                                    + ∑_{v: δ_{u,v}<k} x^{k-1}_{u,v}  u ∈ V \ {s}, d_u < k ≤ r
  x^k_{u,v} ∈ {0, 1}
```

By Haugland's Proposition 23, `τ(G, s) ≤ r` iff `ν(G, s, r) = |V| − 1`.

## The disjunctive cut on the source's first call

In any integer-feasible solution attaining `ν = |V| − 1`, exactly
one of `{x^1_{s,v} : v ∈ N(s)}` equals 1. Define the *first-call
branch LP at v* as the LP relaxation of (8)–(11) augmented with
`x^1_{s,v} = 1`. Let `ν^v_LP(G, s, r)` be its optimum.

**Disjunctive bound.** `τ(G, s) ≤ r` implies
`max_{v ∈ N(s)} ν^v_LP(G, s, r) ≥ |V| − 1`.

The contrapositive — if `max_v ν^v_LP(G, s, r) < |V| − 1` then
`τ(G, s) > r` — gives a strictly tighter LP-based lower bound on
`τ` than `ν_LP` alone. The bound is computed in
`mbt/disjunctive.py` via `disjunctive_test(V, E, s, r)`; the
preprocessing loop in `mbt/solver.py` raises the binary-search
lower bound on `τ` accordingly.

## Facet-defining clique inequalities (13a) and (13b)

For each `u ∈ V` and `k ∈ [d_u, r]`:

```
(13a)  ∑_{v ∈ N(u): δ_{u,v}≤k} x^k_{u,v}
       + ∑_{v ∈ N(u)} ∑_{ℓ=max(k, δ_{v,u})}^r x^ℓ_{v,u}
       ≤ 1
```

For each edge `{u, v} ∈ E` with `(u, v) ∈ A` and `k ∈ [d_u, r]`:

```
(13b)  ∑_{ℓ=δ_{u,v}}^k x^ℓ_{u,v}
       + ∑_{ℓ=δ_{v,u}}^r x^ℓ_{v,u}
       + ∑_{w ∈ N(u) \ {v}} ∑_{ℓ=max(k, δ_{w,u})}^r x^ℓ_{w,u}
       ≤ 1
```

Both are facet-defining for the stable-set polytope of Haugland's
conflict graph (Haugland 2024, Propositions 26 and 28).

## Fast Gurobi callback

There are `O(|V| · r)` (13a) inequalities and `O(|E| · r)` (13b)
inequalities. Static addition blows up the LP; we instead separate
them dynamically inside Gurobi's `MIPNODE` callback.

The callback (`mbt/callbacks.py::FacetSeparator`) is designed for
speed:

* All graph data is **precomputed and attached to the model** as
  plain Python `dict`s and `tuple`s. Adjacency is stored as
  `model._N[u] = (v1, v2, …)`, distances as `model._du[u] = int`,
  arc-delta lookups as `model._delta[(u, v)] = int`. Variable
  lookups use a precomputed `model._x[(u, v, k)] = Var` map and
  the inverse `model._var_key[var] = (u, v, k)`.
* **No NetworkX inside the callback.** Every loop is over plain
  dicts or `tuple` adjacency lists.
* The callback fetches all `x` values via a single `cbGetNodeRel`
  call (vectorized at the Gurobi C-API level).
* Cuts are collected in a list sorted by violation magnitude;
  only the top `max_cuts_per_call` (default 50) are added per
  callback firing.
* Trivially-violated inequalities (sum of LP values ≤ 1) are
  detected by simple early termination.

Empirically the callback runs in about 1–10 ms per call on
1000-vertex instances. The user-tunable parameters are
`max_cuts_per_call`, `tol`, `separate_13a`, `separate_13b`.

## The joint degree–distance lower bound (JDD)

`JDD(G, s)` is an LP feasibility test combining Haugland's
binomial-tree depth profile (the basis of `d^+`) and the IHT
per-vertex degree budget. The LP has `O(n · k)` variables and
`O(n · k + k^2)` constraints; binary search over `k` gives a
polynomial-time lower bound that satisfies
`JDD ≥ max(d^+, IHT_LP)`. It is implemented in `mbt/jdd.py`, with
the stronger time-expanded flow strengthening in `mbt/tef.py`.
On the standard benchmarks the cheaper `max(d^+, IHT_LP)` is
usually already tight, so these LP bounds are computed only when
the combinatorial bounds are loose.

## Solver pipeline (bottom-up)

The solver (`mbt/bottomup_hybrid.py`, and the compact
`mbt/bottomup_mw.py`) works **from the bottom up** rather than by
binary search:

1. **Combinatorial bounds.** `lb = max(eccentricity, ⌈log₂ n⌉,
   d^+)` and `ub = ours_ub(...)` (constructive, feasibility-checked).
2. **Phase 1 — LP threshold `r*`.** By galloping search from `lb`,
   find the smallest `r` with `ν_LP(G, s, r) = |V| − 1`; every
   smaller horizon is ruled out by a single LP solve. On sparse
   instances the clique (13a)/(13b) and first-call precedence
   inequalities strengthen this LP.
3. **Phase 2 — feasibility from `r*` up.** Solve the integer
   feasibility question at `r = r*, r*+1, …`, stopping at the first
   feasible horizon, which equals `τ`. The compact model `M_w` is
   objective-free and, on trees, its LP relaxation is already
   threshold-exact (`r* = τ`, no integer solve). On dense
   random-geometric graphs an exact in-degree cap shrinks the arc
   set; the highly symmetric Cayley star uses a CP-SAT finder.

The Phase-1 LP sweep replaces the earlier disjunctive screening
(`mbt/disjunctive.py`, retained as legacy), supplying the same
infeasibility certificates without per-branch overhead.

## When the disjunctive cut helps

Empirically, the disjunctive cut closes the residual gap on
Watts–Strogatz, Harary, and most random-geometric instances. It
does **not** help on graphs with source-neighborhood automorphism
symmetry — Δ-ary trees, complete bipartite graphs, hypercubes,
shuffle-exchange — because all `deg(s)` branches yield the same
LP value and the cut reduces to a trivial bound.

For those cases the bottom-up solver instead leans on the
strengthened LP threshold `r*` and the compact `M_w` model, which
are exact (or threshold-exact) on trees, spiders, and the
structured families.
