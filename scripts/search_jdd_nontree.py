#!/usr/bin/env python3
"""
Investigate whether JDD = tau on non-tree graph classes.

We test:
1. Unicyclic graphs (tree + one extra edge that creates a cycle)
2. Theta graphs (two vertices joined by k internally disjoint paths)
3. Brooms with chord edges (broom + edge between two leaves)
4. Caterpillars with chord edges
5. Cacti (multiple edge-disjoint cycles)
6. Cycles C_n
7. Wheels W_n (cycle + universal vertex)
8. "Tadpole + chord" variants

Goal: find non-tree instances where JDD = tau (interesting) or
where JDD < tau (negative result for the polynomial-time question).
"""
import os, sys, csv
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from mbt.graphs import (adjacency, bfs_distance, is_connected, cycle, broom,
                         path as path_graph)
from mbt.bounds import (eccentricity_bound, d_plus_bound, ihtv_bound)
from mbt.jdd import compute_jdd, compute_ihtv_lp
from mbt.solver import solve


# ---------------------------------------------------------------
# Non-tree graph builders
# ---------------------------------------------------------------

def unicyclic_from_broom(p, m, chord):
    """Broom B(p,m) with an extra edge between leaf 0 and leaf chord-1.
    Creates one cycle of length 3 (through the hub)."""
    V, E = broom(p, m)
    if chord < 1 or chord >= m:
        return None
    # Leaves are at indices p+1, p+2, ..., p+m
    leaf0 = p + 1
    leafk = p + 1 + chord
    E = E + [(leaf0, leafk)]
    return V, E


def caterpillar_with_chord(spine, leaves_per, chord_at):
    """Caterpillar + chord edge between two leaves at internal vertex chord_at."""
    n_spine = spine + 1
    V = list(range(n_spine))
    E = [(i, i+1) for i in range(spine)]
    next_id = n_spine
    first_leaves = {}
    for i in range(1, spine):
        first = None
        for j in range(leaves_per):
            V.append(next_id)
            E.append((i, next_id))
            if j == 0:
                first = next_id
            if j == 1 and first is not None and i == chord_at:
                E.append((first, next_id))  # chord between two leaves
            next_id += 1
    return V, E


def theta_graph(p1, p2, p3):
    """Theta graph: two endpoints u, v joined by three internally disjoint
    paths of lengths p1, p2, p3. Source = u."""
    u = 0
    V = [u]
    E = []
    next_id = 1
    def add_path(length):
        nonlocal next_id
        prev = u
        for i in range(length - 1):
            V.append(next_id)
            E.append((prev, next_id))
            prev = next_id
            next_id += 1
        return prev
    end1 = add_path(p1)
    end2 = add_path(p2)
    end3 = add_path(p3)
    # Connect the three path endpoints to a common vertex v
    V.append(next_id)
    v = next_id
    E.append((end1, v))
    E.append((end2, v))
    E.append((end3, v))
    return V, E


def wheel(n):
    """Wheel W_n: cycle of length n + universal vertex 0."""
    V = list(range(n + 1))
    E = [(0, i) for i in range(1, n + 1)]
    for i in range(1, n):
        E.append((i, i + 1))
    E.append((n, 1))
    return V, E


def broom_plus_cycle(p, m, cycle_size):
    """Broom B(p,m) with an additional cycle of length cycle_size
    attached at leaf 0. The cycle vertices are new."""
    V, E = broom(p, m)
    if m < 1:
        return None
    leaf0 = p + 1
    next_id = max(V) + 1
    prev = leaf0
    cycle_verts = [leaf0]
    for _ in range(cycle_size - 1):
        V.append(next_id)
        E.append((prev, next_id))
        cycle_verts.append(next_id)
        prev = next_id
        next_id += 1
    # Close the cycle
    E.append((cycle_verts[-1], cycle_verts[0]))
    return V, E


def cactus_two_brooms(p, m1, m2):
    """Two brooms sharing the source: B(p,m1) and B(p,m2) joined at source.
    Each broom contributes a 'spine' and a hub with leaves.
    Actually a tree. Let's do something better: two cycles attached to source.
    """
    # Source has two cycles of size p hanging off it
    V = [0]
    E = []
    next_id = 1
    # First cycle
    cyc1 = [0]
    for _ in range(p - 1):
        V.append(next_id)
        cyc1.append(next_id)
        E.append((cyc1[-2], cyc1[-1]))
        next_id += 1
    E.append((cyc1[-1], cyc1[0]))
    # m1 leaves at last vertex of cycle 1
    hub1 = cyc1[-1]
    for _ in range(m1):
        V.append(next_id)
        E.append((hub1, next_id))
        next_id += 1
    # Second cycle attached to source
    cyc2 = [0]
    for _ in range(p - 1):
        V.append(next_id)
        cyc2.append(next_id)
        if len(cyc2) >= 2:
            E.append((cyc2[-2], cyc2[-1]))
        next_id += 1
    E.append((cyc2[-1], cyc2[0]))
    # m2 leaves at last vertex of cycle 2
    hub2 = cyc2[-1]
    for _ in range(m2):
        V.append(next_id)
        E.append((hub2, next_id))
        next_id += 1
    return V, E


# ---------------------------------------------------------------
# Test driver
# ---------------------------------------------------------------

def test(name, V, E, source=0, time_limit=60):
    if V is None or not is_connected(V, E, source):
        return None
    n = len(V)
    try:
        r = solve(V, E, source, ip_time_limit=time_limit, silent=True)
        tau = r.tau
    except Exception:
        return None
    if tau is None:
        return None
    ecc = eccentricity_bound(V, E, source)
    dp = d_plus_bound(V, E, source)
    ihtv = ihtv_bound(V, E, source) or 0
    ub = tau + 2
    ihtv_lp = compute_ihtv_lp(V, E, source, lb=1, ub=ub, time_limit=time_limit)
    jdd = compute_jdd(V, E, source, lb=max(ecc, dp, ihtv),
                      ub=ub, time_limit=time_limit)

    # Check if graph is a tree
    is_tree = (len(E) == n - 1)
    is_tight = (jdd == tau)
    max_cl = max(dp, ihtv_lp)
    gap = jdd - max_cl

    return dict(name=name, n=n, m=len(E), is_tree=is_tree, tau=tau,
                ecc=ecc, dp=dp, ihtv_lp=ihtv_lp, jdd=jdd,
                tight=is_tight, gap=gap)


def main():
    results = []
    nontree_tight = []
    nontree_loose = []

    print("="*65)
    print("  JDD on non-tree graphs")
    print("="*65)

    # 1. Cycles
    print("\n[1] Cycles C_n (source = vertex 0)")
    for n in [4, 5, 6, 7, 8, 10, 12, 16, 20]:
        V, E = cycle(n)
        r = test(f"C_{n}", V, E)
        if r:
            results.append(r)
            tag = "TIGHT" if r["tight"] else f"loose (JDD={r['jdd']}, tau={r['tau']})"
            cls = "non-tree" if not r["is_tree"] else "tree"
            print(f"  C_{n}: n={r['n']} tau={r['tau']} d+={r['dp']} JDD={r['jdd']}  [{cls}, {tag}]")
            if not r["is_tree"]:
                (nontree_tight if r["tight"] else nontree_loose).append(r)

    # 2. Wheels W_n
    print("\n[2] Wheels W_n (universal vertex + cycle, source = hub)")
    for n in [4, 5, 6, 8, 10, 12]:
        V, E = wheel(n)
        r = test(f"W_{n}", V, E, source=0)
        if r:
            results.append(r)
            tag = "TIGHT" if r["tight"] else f"loose (JDD={r['jdd']}, tau={r['tau']})"
            cls = "non-tree" if not r["is_tree"] else "tree"
            print(f"  W_{n}: n={r['n']} tau={r['tau']} d+={r['dp']} JDD={r['jdd']}  [{cls}, {tag}]")
            if not r["is_tree"]:
                (nontree_tight if r["tight"] else nontree_loose).append(r)

    # 3. Theta graphs
    print("\n[3] Theta graphs (3 internally disjoint paths, source = u)")
    for p1, p2, p3 in [(2,3,3), (3,3,3), (3,4,5), (2,4,6), (3,5,7)]:
        V, E = theta_graph(p1, p2, p3)
        r = test(f"Theta({p1},{p2},{p3})", V, E)
        if r:
            results.append(r)
            tag = "TIGHT" if r["tight"] else f"loose (JDD={r['jdd']}, tau={r['tau']})"
            cls = "non-tree" if not r["is_tree"] else "tree"
            print(f"  Theta({p1},{p2},{p3}): n={r['n']} tau={r['tau']} d+={r['dp']} "
                  f"JDD={r['jdd']}  [{cls}, {tag}]")
            if not r["is_tree"]:
                (nontree_tight if r["tight"] else nontree_loose).append(r)

    # 4. Unicyclic: broom + chord between two leaves
    print("\n[4] Brooms B(p,m) with chord between two leaves (unicyclic)")
    for p in [2, 3, 4]:
        for m in [3, 4, 5]:
            for chord in [1, 2]:
                if chord >= m:
                    continue
                result = unicyclic_from_broom(p, m, chord)
                if result is None:
                    continue
                V, E = result
                r = test(f"B({p},{m})+chord{chord}", V, E)
                if r:
                    results.append(r)
                    tag = "TIGHT" if r["tight"] else f"loose (JDD={r['jdd']}, tau={r['tau']})"
                    cls = "non-tree" if not r["is_tree"] else "tree"
                    print(f"  B({p},{m})+chord{chord}: n={r['n']} tau={r['tau']} "
                          f"d+={r['dp']} JDD={r['jdd']}  [{cls}, {tag}]")
                    if not r["is_tree"]:
                        (nontree_tight if r["tight"] else nontree_loose).append(r)

    # 5. Broom + extra cycle attached at a leaf
    print("\n[5] Broom B(p,m) + cycle attached at leaf 0")
    for p in [2, 3]:
        for m in [3, 4]:
            for cyc_sz in [3, 4, 5]:
                result = broom_plus_cycle(p, m, cyc_sz)
                if result is None:
                    continue
                V, E = result
                r = test(f"B({p},{m})+C{cyc_sz}", V, E)
                if r:
                    results.append(r)
                    tag = "TIGHT" if r["tight"] else f"loose (JDD={r['jdd']}, tau={r['tau']})"
                    cls = "non-tree" if not r["is_tree"] else "tree"
                    print(f"  B({p},{m})+C{cyc_sz}: n={r['n']} tau={r['tau']} "
                          f"d+={r['dp']} JDD={r['jdd']}  [{cls}, {tag}]")
                    if not r["is_tree"]:
                        (nontree_tight if r["tight"] else nontree_loose).append(r)

    # 6. Caterpillar with chord
    print("\n[6] Caterpillar with chord between two leaves at an internal vertex")
    for spine in [4, 5, 6]:
        for leaves in [3, 4]:
            for chord_at in [1, 2]:
                if chord_at >= spine:
                    continue
                V, E = caterpillar_with_chord(spine, leaves, chord_at)
                r = test(f"Cat({spine},{leaves})+chord@{chord_at}", V, E)
                if r:
                    results.append(r)
                    tag = "TIGHT" if r["tight"] else f"loose (JDD={r['jdd']}, tau={r['tau']})"
                    cls = "non-tree" if not r["is_tree"] else "tree"
                    print(f"  Cat({spine},{leaves})+chord@{chord_at}: n={r['n']} "
                          f"tau={r['tau']} d+={r['dp']} JDD={r['jdd']}  [{cls}, {tag}]")
                    if not r["is_tree"]:
                        (nontree_tight if r["tight"] else nontree_loose).append(r)

    # 7. Cactus: two cycles + brooms
    print("\n[7] Two-cycle cactus (two cycles at source, each with leaves)")
    for p, m1, m2 in [(3, 2, 3), (3, 3, 3), (4, 2, 2), (4, 3, 4)]:
        V, E = cactus_two_brooms(p, m1, m2)
        r = test(f"Cactus2({p},{m1},{m2})", V, E)
        if r:
            results.append(r)
            tag = "TIGHT" if r["tight"] else f"loose (JDD={r['jdd']}, tau={r['tau']})"
            cls = "non-tree" if not r["is_tree"] else "tree"
            print(f"  Cactus2({p},{m1},{m2}): n={r['n']} m={r['m']} tau={r['tau']} "
                  f"d+={r['dp']} JDD={r['jdd']}  [{cls}, {tag}]")
            if not r["is_tree"]:
                (nontree_tight if r["tight"] else nontree_loose).append(r)

    # Summary
    print("\n" + "="*65)
    print("  SUMMARY")
    print("="*65)
    nontree_results = [r for r in results if not r["is_tree"]]
    print(f"  Non-tree instances tested: {len(nontree_results)}")
    print(f"  Non-tree with JDD = tau:   {len(nontree_tight)}")
    print(f"  Non-tree with JDD < tau:   {len(nontree_loose)}")
    print()

    if nontree_tight:
        print("*** NON-TREE INSTANCES WHERE JDD = tau ***")
        for r in nontree_tight:
            print(f"  {r['name']}: n={r['n']} m={r['m']} tau={r['tau']} "
                  f"JDD={r['jdd']} gap={r['gap']}")

    if nontree_loose:
        print("\n*** NON-TREE INSTANCES WHERE JDD < tau (open) ***")
        for r in nontree_loose:
            print(f"  {r['name']}: n={r['n']} m={r['m']} tau={r['tau']} "
                  f"JDD={r['jdd']} (under by {r['tau']-r['jdd']})")

    # Save
    os.makedirs("results_jdd_nontree", exist_ok=True)
    with open("results_jdd_nontree/results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()) if results else [])
        w.writeheader()
        w.writerows(results)
    print(f"\nResults saved to results_jdd_nontree/results.csv")


if __name__ == "__main__":
    main()
