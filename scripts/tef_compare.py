#!/usr/bin/env python3
"""
Time-Expanded Flow LP (TEF) vs JDD / JDD+ / IHTV_LP on the bottleneck-tree
instance set.

Self-contained: uses PuLP+CBC for all LP feasibility tests (the sandbox has
no Gurobi), and re-implements JDD / JDD+ / IHTV_LP on the same backend so the
comparison is apples-to-apples. Combinatorial bounds (ecc, d+, IHTV) are
imported unchanged from mbt.bounds.

Exact tau:
  - trees           -> polynomial tree-broadcast DP (Slater-Cockayne-Hedetniemi)
  - non-trees       -> CBC integer broadcast model (the LP relaxation of which
                       is exactly TEF_core), validated against the tree DP.

Bounds compared (all are valid lower bounds on tau):
  d+            Haugland binomial-depth bound          (mbt.bounds)
  IHTV_LP       LP relaxation of the IHTV procedure    (ported)
  JDD           IHTV_LP + causality + binomial         (ported)
  JDD+          JDD + neighborhood-aggregated layer cut (ported)
  TEF_core      time-expanded flow + sender-cap + budget + causality (NEW)
  TEF           TEF_core + binomial                    (NEW, dominates JDD)
"""
import os, sys, csv, time, argparse
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

import pulp
from mbt.graphs import adjacency, bfs_distance, is_connected, broom
from mbt.bounds import eccentricity_bound, d_plus_bound, ihtv_bound

CBC = pulp.PULP_CBC_CMD(msg=0)


# ---------------------------------------------------------------------------
# Instance builders (verbatim from scripts/search_jdd_gap.py so the instance
# set is identical; copied here to avoid importing mbt.jdd -> gurobipy).
# ---------------------------------------------------------------------------

def caterpillar(spine_length, leaves_per_vertex):
    n_spine = spine_length + 1
    V = list(range(n_spine)); E = [(i, i + 1) for i in range(spine_length)]
    nid = n_spine
    for i in range(1, spine_length):
        for _ in range(leaves_per_vertex):
            V.append(nid); E.append((i, nid)); nid += 1
    return V, E

def spider(num_arms, arm_length):
    hub = 0; V = [hub]; E = []; nid = 1; tips = []
    for _ in range(num_arms):
        prev = hub
        for _ in range(arm_length):
            V.append(nid); E.append((prev, nid)); prev = nid; nid += 1
        tips.append(prev)
    return V, E, tips[0]

def double_broom(p1, m1, bridge, p2, m2):
    V = []; E = []
    for i in range(p1 + 1): V.append(i)
    for i in range(p1): E.append((i, i + 1))
    hub1 = p1; nid = p1 + 1
    for _ in range(m1): V.append(nid); E.append((hub1, nid)); nid += 1
    prev = hub1
    for _ in range(bridge): V.append(nid); E.append((prev, nid)); prev = nid; nid += 1
    hub2 = prev
    for _ in range(m2): V.append(nid); E.append((hub2, nid)); nid += 1
    prev = hub2
    for _ in range(p2): V.append(nid); E.append((prev, nid)); prev = nid; nid += 1
    return V, E

def tadpole(cycle_size, tail_length, leaves_at_junction=0):
    V = list(range(cycle_size)); E = [(i, (i + 1) % cycle_size) for i in range(cycle_size)]
    junction = 0; nid = cycle_size
    for _ in range(leaves_at_junction): V.append(nid); E.append((junction, nid)); nid += 1
    prev = junction
    for _ in range(tail_length): V.append(nid); E.append((prev, nid)); prev = nid; nid += 1
    return V, E, prev

def lobster(spine_length, branches_per_vertex, leaves_per_branch):
    n_spine = spine_length + 1
    V = list(range(n_spine)); E = [(i, i + 1) for i in range(spine_length)]
    nid = n_spine
    for i in range(1, spine_length):
        for _ in range(branches_per_vertex):
            broot = nid; V.append(broot); E.append((i, broot)); nid += 1
            for _ in range(leaves_per_branch):
                V.append(nid); E.append((broot, nid)); nid += 1
    return V, E

def tree_with_two_hubs(p, m1, gap, m2):
    return double_broom(p, m1, gap, 0, m2)


# ---------------------------------------------------------------------------
# Common LP helpers
# ---------------------------------------------------------------------------

def _bfs_layers(V, E, source):
    d = bfs_distance(V, E, source)
    layers = {}
    for v in V:
        layers.setdefault(int(d[v]), []).append(v)
    return layers, {v: int(d[v]) for v in V}


def _feasible(prob):
    """Solve a 0-objective LP/IP; return True iff feasible."""
    status = prob.solve(CBC)
    s = pulp.LpStatus[status]
    if s == "Optimal":
        return True
    if s in ("Infeasible", "Undefined"):
        # CBC reports 'Undefined' for infeasible 0-objective models sometimes;
        # treat as infeasible only if it truly is. Re-check below is avoided by
        # using 'Infeasible'. 'Undefined' -> infeasible for our feasibility LPs.
        return False
    return None


# ---------------------------------------------------------------------------
# Ported JDD-family LPs (continuous) -- mirror mbt/jdd.py exactly
# ---------------------------------------------------------------------------

def _jdd_family_feasible(V, E, source, k, causality, binomial, nbhd):
    N = adjacency(V, E)
    prob = pulp.LpProblem("f", pulp.LpMinimize)
    g, r, sig = {}, {}, {}
    for v in V:
        for t in range(0, k + 1):
            r[v, t] = pulp.LpVariable(f"r_{v}_{t}", 0, 1)
        for t in range(1, k + 1):
            sig[v, t] = pulp.LpVariable(f"s_{v}_{t}", 0, 1)
        if v != source:
            for t in range(1, k + 1):
                g[v, t] = pulp.LpVariable(f"g_{v}_{t}", 0, 1)
    prob += 0
    for v in V:
        prob += r[v, 0] == (1 if v == source else 0)
    for v in V:
        if v == source:
            continue
        for t in range(1, k + 1):
            prob += r[v, t] == r[v, t - 1] + g[v, t]
    for t in range(1, k + 1):
        prob += r[source, t] == 1
    for v in V:
        if v == source:
            continue
        prob += pulp.lpSum(g[v, t] for t in range(1, k + 1)) == 1
    for t in range(1, k + 1):
        prob += (pulp.lpSum(g[v, t] for v in V if v != source)
                 <= pulp.lpSum(sig[v, t] for v in V))
    for v in V:
        for t in range(1, k + 1):
            prob += sig[v, t] <= r[v, t - 1]
    for v in V:
        budget = len(N[v]) - (0 if v == source else 1)
        prob += pulp.lpSum(sig[v, t] for t in range(1, k + 1)) <= budget

    _, dist = _bfs_layers(V, E, source)
    if causality:
        for v in V:
            if v == source:
                continue
            for t in range(1, min(dist[v], k + 1)):
                prob += g[v, t] == 0
    if binomial:
        max_dist = max(dist.values())
        for i in range(1, k + 1):
            if i > max_dist:
                continue
            vs = [v for v in V if v != source and dist[v] >= i]
            if not vs:
                continue
            rhs = sum(comb(k, j) for j in range(i, k + 1))
            prob += pulp.lpSum(g[v, t] for v in vs for t in range(1, k + 1)) <= rhs
    if nbhd:
        layers, _ = _bfs_layers(V, E, source)
        for ell, layer in layers.items():
            if ell == 0:
                continue
            nb = set()
            for v in layer:
                nb |= N[v]
            ls = [v for v in layer if v != source]
            if not ls:
                continue
            for t in range(1, k + 1):
                prob += (pulp.lpSum(g[v, t] for v in ls)
                         <= pulp.lpSum(r[u, t - 1] for u in nb))
    return _feasible(prob)


def ihtv_lp_feasible(V, E, source, k):
    return _jdd_family_feasible(V, E, source, k, False, False, False)

def jdd_feasible(V, E, source, k):
    return _jdd_family_feasible(V, E, source, k, True, True, False)

def jdd_plus_feasible(V, E, source, k):
    return _jdd_family_feasible(V, E, source, k, True, True, True)


# ---------------------------------------------------------------------------
# Time-Expanded Flow LP (NEW)
# ---------------------------------------------------------------------------

def _tef_model(V, E, source, k, binomial, integer):
    """Build the time-expanded flow feasibility model.

    Variables
      x[u,v,t] >= 0  flow: u informs neighbor v at round t (both orientations)
      r[v,t]   in[0,1] informed-by-round-t
    """
    N = adjacency(V, E)
    cat = pulp.LpInteger if integer else pulp.LpContinuous
    prob = pulp.LpProblem("tef", pulp.LpMinimize)
    x, r = {}, {}
    for v in V:
        for t in range(0, k + 1):
            r[v, t] = pulp.LpVariable(f"r_{v}_{t}", 0, 1, cat=cat)
    for (a, b) in E:
        for (u, v) in ((a, b), (b, a)):
            if v == source:
                continue  # source never needs to be (re)informed
            for t in range(1, k + 1):
                x[u, v, t] = pulp.LpVariable(f"x_{u}_{v}_{t}", 0, 1, cat=cat)
    prob += 0
    # init
    for v in V:
        prob += r[v, 0] == (1 if v == source else 0)
    for t in range(1, k + 1):
        prob += r[source, t] == 1
    # growth: informed only via an incoming call
    for v in V:
        if v == source:
            continue
        for t in range(1, k + 1):
            inflow = pulp.lpSum(x[u, v, t] for u in N[v] if (u, v, t) in x)
            prob += r[v, t] == r[v, t - 1] + inflow
    # everyone informed by horizon k  (feasibility condition)
    for v in V:
        prob += r[v, k] == 1
    # sender capacity: at most one call per round, only if already informed
    for u in V:
        for t in range(1, k + 1):
            out = pulp.lpSum(x[u, v, t] for v in N[u] if (u, v, t) in x)
            prob += out <= r[u, t - 1]
    # budget: u informs at most deg(u) - [u!=source] distinct neighbors
    for u in V:
        budget = len(N[u]) - (0 if u == source else 1)
        tot = pulp.lpSum(x[u, v, t] for v in N[u] for t in range(1, k + 1)
                         if (u, v, t) in x)
        prob += tot <= budget
    # (causality is implied by the flow structure; kept implicit)
    if binomial:
        _, dist = _bfs_layers(V, E, source)
        max_dist = max(dist.values())
        for i in range(1, k + 1):
            if i > max_dist:
                continue
            vs = [v for v in V if v != source and dist[v] >= i]
            if not vs:
                continue
            rhs = sum(comb(k, j) for j in range(i, k + 1))
            lhs = pulp.lpSum(x[u, v, t] for v in vs for u in N[v]
                             for t in range(1, k + 1) if (u, v, t) in x)
            prob += lhs <= rhs
    return prob


def tef_core_feasible(V, E, source, k):
    return _feasible(_tef_model(V, E, source, k, binomial=False, integer=False))

def tef_feasible(V, E, source, k):
    return _feasible(_tef_model(V, E, source, k, binomial=True, integer=False))

def tef_integer_feasible(V, E, source, k):
    return _feasible(_tef_model(V, E, source, k, binomial=False, integer=True))


# ---------------------------------------------------------------------------
# Smallest feasible k
# ---------------------------------------------------------------------------

def smallest_feasible(test_fn, lb, ub):
    for k in range(lb, ub + 1):
        if test_fn(k):
            return k
    return ub


# ---------------------------------------------------------------------------
# Exact tau
# ---------------------------------------------------------------------------

def is_tree(V, E):
    return len(E) == len(V) - 1 and is_connected(V, E, V[0])


def tree_tau(V, E, source):
    """Exact minimum broadcast time from source in a tree (poly time)."""
    N = adjacency(V, E)
    sys.setrecursionlimit(10000)
    def b(node, parent):
        cts = sorted((b(c, node) for c in N[node] if c != parent), reverse=True)
        best = 0
        for i, ct in enumerate(cts):
            best = max(best, (i + 1) + ct)
        return best
    return b(source, None)


def ip_tau(V, E, source, lb, ub):
    """Exact tau via the integer time-expanded broadcast model."""
    return smallest_feasible(
        lambda k: tef_integer_feasible(V, E, source, k), lb, ub)


# ---------------------------------------------------------------------------
# Instance set: identical to scripts/search_jdd_gap.py full sweep (426)
# ---------------------------------------------------------------------------

def instance_set():
    out = []
    for spine in range(3, 12):
        for leaves in range(2, 7):
            out.append((f"Cat({spine},{leaves})", *(_pack(caterpillar(spine, leaves), 0))))
    for arms in range(3, 8):
        for length in range(2, 6):
            V, E, src = spider(arms, length)
            out.append((f"Spider({arms},{length})", V, E, src))
    for p in range(2, 6):
        for m1 in range(2, 5):
            for g in range(1, 4):
                for m2 in range(2, 5):
                    out.append((f"DblBroom({p},{m1},{g},{m2})",
                                *_pack(double_broom(p, m1, g, 0, m2), 0)))
    for c in range(4, 9):
        for t in range(2, 6):
            for l in range(0, 5):
                V, E, src = tadpole(c, t, l)
                out.append((f"Tadpole({c},{t},{l})", V, E, src))
    for spine in range(3, 8):
        for b in range(1, 4):
            for l in range(1, 4):
                out.append((f"Lobster({spine},{b},{l})",
                            *_pack(lobster(spine, b, l), 0)))
    for p in range(2, 6):
        for m1 in range(3, 6):
            for g in range(1, 4):
                for m2 in range(3, 6):
                    out.append((f"TwoHub({p},{m1},{g},{m2})",
                                *_pack(tree_with_two_hubs(p, m1, g, m2), 0)))
    return out


def _pack(VE, src):
    V, E = VE
    return V, E, src


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="only run first N instances (debug)")
    ap.add_argument("--out", default=os.path.join(REPO, "results_tef", "tef_compare.csv"))
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    insts = instance_set()
    if args.limit:
        insts = insts[:args.limit]
    print(f"Instances: {len(insts)}")

    rows = []
    t0 = time.time()
    for idx, (name, V, E, src) in enumerate(insts):
        if not is_connected(V, E, src):
            continue
        ecc = eccentricity_bound(V, E, src)
        dp = d_plus_bound(V, E, src)
        ihtv = ihtv_bound(V, E, src) or 0
        lb0 = max(ecc, dp, ihtv)
        # exact tau
        if is_tree(V, E):
            tau = tree_tau(V, E, src)
        else:
            tau = ip_tau(V, E, src, lb0, lb0 + 6)
        ub = tau + 2
        ihtv_lp = smallest_feasible(lambda k: ihtv_lp_feasible(V, E, src, k), 1, ub)
        jdd = smallest_feasible(lambda k: jdd_feasible(V, E, src, k), lb0, ub)
        jddp = smallest_feasible(lambda k: jdd_plus_feasible(V, E, src, k), lb0, ub)
        tefc = smallest_feasible(lambda k: tef_core_feasible(V, E, src, k), 1, ub)
        tef = smallest_feasible(lambda k: tef_feasible(V, E, src, k), 1, ub)
        max_cl = max(dp, ihtv_lp)
        row = dict(name=name, n=len(V), m=len(E), tau=tau, ecc=ecc, dp=dp,
                   ihtv=ihtv, ihtv_lp=ihtv_lp, jdd=jdd, jddp=jddp,
                   tefc=tefc, tef=tef, max_cl=max_cl,
                   jdd_gap=jdd - max_cl, tef_vs_jdd=tef - jdd,
                   jdd_to_tau=tau - jdd, tef_to_tau=tau - tef)
        rows.append(row)
        if (idx + 1) % 25 == 0 or args.limit:
            print(f"  [{idx+1}/{len(insts)}] {name}: tau={tau} jdd={jdd} "
                  f"jdd+={jddp} tef={tef} (tefc={tefc})", flush=True)
    dt = time.time() - t0

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- summary ----
    n = len(rows)
    jdd_strict = sum(1 for r in rows if r["jdd_gap"] > 0)
    tef_beats_jdd = sum(1 for r in rows if r["tef_vs_jdd"] > 0)
    tef_lt_jdd = sum(1 for r in rows if r["tef_vs_jdd"] < 0)
    tef_eq_tau = sum(1 for r in rows if r["tef"] == r["tau"])
    jdd_eq_tau = sum(1 for r in rows if r["jdd"] == r["tau"])
    jddp_eq_tau = sum(1 for r in rows if r["jddp"] == r["tau"])
    tefc_beats_jdd = sum(1 for r in rows if r["tefc"] - r["jdd"] > 0)
    # where JDD was NOT strict over max_cl: did TEF help?
    nonstrict = [r for r in rows if r["jdd_gap"] == 0]
    tef_helps_nonstrict = sum(1 for r in nonstrict if r["tef"] > r["max_cl"])
    print("\n" + "=" * 64)
    print(f"  TEF comparison summary  ({n} instances, {dt:.0f}s)")
    print("=" * 64)
    print(f"  JDD strict over max(d+,IHTV_LP):        {jdd_strict}/{n}")
    print(f"  TEF  >  JDD (strict improvement):        {tef_beats_jdd}/{n}")
    print(f"  TEF  <  JDD (dominance VIOLATION!):      {tef_lt_jdd}/{n}")
    print(f"  TEF_core > JDD:                          {tefc_beats_jdd}/{n}")
    print(f"  --- exactness (bound == tau) ---")
    print(f"  JDD  == tau:                             {jdd_eq_tau}/{n}")
    print(f"  JDD+ == tau:                             {jddp_eq_tau}/{n}")
    print(f"  TEF  == tau:                             {tef_eq_tau}/{n}")
    print(f"  --- among {len(nonstrict)} JDD-nonstrict instances ---")
    print(f"  TEF > max(d+,IHTV_LP):                   {tef_helps_nonstrict}/{len(nonstrict)}")
    print(f"\n  wrote {args.out}")
    # show the instances where TEF strictly beats JDD
    wins = [r for r in rows if r["tef_vs_jdd"] > 0]
    if wins:
        print(f"\n  TEF > JDD on {len(wins)} instances (showing up to 30):")
        for r in wins[:30]:
            print(f"    {r['name']:22s} n={r['n']:3d} tau={r['tau']:2d} "
                  f"d+={r['dp']:2d} IHTV_LP={r['ihtv_lp']:2d} JDD={r['jdd']:2d} "
                  f"JDD+={r['jddp']:2d} TEF={r['tef']:2d}")


if __name__ == "__main__":
    main()
