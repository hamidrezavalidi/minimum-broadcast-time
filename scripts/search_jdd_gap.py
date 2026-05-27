#!/usr/bin/env python3
"""
Search for non-broom graphs where JDD strictly beats max(d+, IHTV_LP).

Structural insight from the broom theorem: the driver is a vertex that is
both (a) far from the source (causality constraint binds in JDD) and
(b) high-degree (vertex budget is the bottleneck). We systematically
construct graph families with these properties.

Usage:
    python scripts/search_jdd_gap.py
    python scripts/search_jdd_gap.py --quick       # fewer parameters
    python scripts/search_jdd_gap.py --verbose      # print all results
"""
import os
import sys
import time
import csv
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt.graphs import adjacency, bfs_distance, is_connected, path, star, broom
from mbt.bounds import eccentricity_bound, log_bound, ihtv_bound, d_plus_bound
from mbt.jdd import compute_ihtv_lp, compute_jdd, compute_jdd_plus
from mbt.solver import solve


# ---------------------------------------------------------------
# Graph builders for candidate families
# ---------------------------------------------------------------

def caterpillar(spine_length, leaves_per_vertex):
    """Caterpillar: path of length spine_length, with leaves_per_vertex
    pendant leaves at each internal vertex (not the endpoints).
    Source = vertex 0 (one end of the spine)."""
    n_spine = spine_length + 1
    V = list(range(n_spine))
    E = [(i, i+1) for i in range(spine_length)]
    next_id = n_spine
    # Attach leaves to internal vertices (1 through spine_length-1)
    for i in range(1, spine_length):
        for _ in range(leaves_per_vertex):
            V.append(next_id)
            E.append((i, next_id))
            next_id += 1
    return V, E


def fat_caterpillar(spine_length, leaves_at_end):
    """Caterpillar with leaves concentrated at the far end.
    Path 0-1-...-p, then leaves_at_end leaves at vertex p.
    This IS a broom, so we expect JDD gap. Used as sanity check."""
    return broom(spine_length, leaves_at_end)


def spider(num_arms, arm_length):
    """Spider: central hub with num_arms arms, each of length arm_length.
    Source = tip of arm 0 (far from hub)."""
    hub = 0
    V = [hub]
    E = []
    next_id = 1
    arm_tips = []
    for a in range(num_arms):
        prev = hub
        for j in range(arm_length):
            V.append(next_id)
            E.append((prev, next_id))
            prev = next_id
            next_id += 1
        arm_tips.append(prev)
    # Source = tip of first arm (farthest from hub)
    source = arm_tips[0]
    return V, E, source


def double_broom(p1, m1, bridge, p2, m2):
    """Two brooms connected by a bridge.
    First broom: path of length p1 from source, then m1 leaves at hub1.
    Bridge: path of length 'bridge' from hub1 to hub2.
    Second broom: m2 leaves at hub2, then path of length p2.
    Source = vertex 0."""
    V = []
    E = []
    # First path: 0, 1, ..., p1
    for i in range(p1 + 1):
        V.append(i)
    for i in range(p1):
        E.append((i, i + 1))
    hub1 = p1
    next_id = p1 + 1
    # m1 leaves at hub1
    for _ in range(m1):
        V.append(next_id)
        E.append((hub1, next_id))
        next_id += 1
    # Bridge from hub1
    prev = hub1
    for _ in range(bridge):
        V.append(next_id)
        E.append((prev, next_id))
        prev = next_id
        next_id += 1
    hub2 = prev
    # m2 leaves at hub2
    for _ in range(m2):
        V.append(next_id)
        E.append((hub2, next_id))
        next_id += 1
    # Second path from hub2
    prev = hub2
    for _ in range(p2):
        V.append(next_id)
        E.append((prev, next_id))
        prev = next_id
        next_id += 1
    return V, E


def tadpole(cycle_size, tail_length, leaves_at_junction=0):
    """Tadpole: cycle of size cycle_size, with a tail of length tail_length.
    Optionally add pendant leaves at the cycle-tail junction.
    Source = end of tail."""
    V = list(range(cycle_size))
    E = [(i, (i+1) % cycle_size) for i in range(cycle_size)]
    junction = 0
    next_id = cycle_size
    # Add leaves at junction
    for _ in range(leaves_at_junction):
        V.append(next_id)
        E.append((junction, next_id))
        next_id += 1
    # Add tail
    prev = junction
    for _ in range(tail_length):
        V.append(next_id)
        E.append((prev, next_id))
        prev = next_id
        next_id += 1
    source = prev  # end of tail
    return V, E, source


def lobster(spine_length, branches_per_vertex, leaves_per_branch):
    """Lobster: caterpillar where each pendant vertex also has leaves.
    Path spine, each internal vertex has branches, each branch has leaves.
    Source = vertex 0."""
    n_spine = spine_length + 1
    V = list(range(n_spine))
    E = [(i, i+1) for i in range(spine_length)]
    next_id = n_spine
    for i in range(1, spine_length):  # internal vertices
        for _ in range(branches_per_vertex):
            branch_root = next_id
            V.append(branch_root)
            E.append((i, branch_root))
            next_id += 1
            for _ in range(leaves_per_branch):
                V.append(next_id)
                E.append((branch_root, next_id))
                next_id += 1
    return V, E


def windmill(num_cliques, clique_size):
    """Windmill graph: num_cliques complete graphs of size clique_size
    sharing a single universal vertex (the hub).
    Source = farthest vertex from hub (any non-hub vertex, dist=1).
    Actually, source should be far from hub. Let's add a path."""
    hub = 0
    V = [hub]
    E = []
    next_id = 1
    for c in range(num_cliques):
        clique_verts = []
        for _ in range(clique_size - 1):
            V.append(next_id)
            E.append((hub, next_id))
            clique_verts.append(next_id)
            next_id += 1
        # Add edges within the clique
        for i in range(len(clique_verts)):
            for j in range(i+1, len(clique_verts)):
                E.append((clique_verts[i], clique_verts[j]))
    return V, E


def path_with_star(path_length, star_size):
    """Path from source, ending at a star center with star_size leaves.
    This generalizes the broom but source is at one end.
    Essentially a broom B(path_length, star_size)."""
    return broom(path_length, star_size)


def tree_with_two_hubs(p, m1, gap, m2):
    """Tree: source -- path of p -- hub1(m1 leaves) -- path of gap -- hub2(m2 leaves).
    Two bottleneck hubs at different depths."""
    return double_broom(p, m1, gap, 0, m2)


# ---------------------------------------------------------------
# Main search
# ---------------------------------------------------------------

def test_instance(name, V, E, source, time_limit=120, verbose=False):
    """Test one instance. Returns dict with results."""
    n = len(V)
    if not is_connected(V, E, source):
        return None

    ecc = eccentricity_bound(V, E, source)
    dp = d_plus_bound(V, E, source)
    ihtv = ihtv_bound(V, E, source) or 0

    # Solve for tau
    try:
        r = solve(V, E, source, ip_time_limit=time_limit, silent=True)
        tau = r.tau
    except Exception:
        tau = None

    if tau is None:
        return None

    ub = tau + 2
    ihtv_lp = compute_ihtv_lp(V, E, source, lb=1, ub=ub,
                               time_limit=time_limit)
    jdd = compute_jdd(V, E, source, lb=max(ecc, dp, ihtv),
                      ub=ub, time_limit=time_limit)

    max_cl = max(dp, ihtv_lp)
    gap = jdd - max_cl

    result = dict(name=name, n=n, m=len(E), tau=tau, ecc=ecc,
                  dp=dp, ihtv=ihtv, ihtv_lp=ihtv_lp,
                  jdd=jdd, max_cl=max_cl, gap=gap)

    marker = ""
    if gap > 0:
        marker = f"  *** JDD STRICT (+{gap}) ***"

    if verbose or gap > 0:
        print(f"  {name}: n={n} tau={tau} d+={dp} IHTV_LP={ihtv_lp} "
              f"JDD={jdd} gap={gap}{marker}")
    elif not verbose:
        print(".", end="", flush=True)

    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="Fewer parameter combinations")
    ap.add_argument("--verbose", action="store_true",
                    help="Print all results, not just gaps")
    ap.add_argument("--output", default="results_jdd_search",
                    help="Output directory")
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)

    results = []
    found_gaps = []

    print("=" * 65)
    print("  JDD Gap Search: non-broom instances")
    print("=" * 65)

    # --- 1. Caterpillars ---
    print("\n[1] Caterpillars (path + distributed leaves)")
    if args.quick:
        params = [(5, 3), (6, 4), (8, 3), (10, 5)]
    else:
        params = [(p, l) for p in range(3, 12) for l in range(2, 7)]
    for spine, leaves in params:
        V, E = caterpillar(spine, leaves)
        r = test_instance(f"Cat({spine},{leaves})", V, E, 0,
                          verbose=args.verbose)
        if r:
            results.append(r)
            if r["gap"] > 0:
                found_gaps.append(r)
    print()

    # --- 2. Spiders ---
    print("[2] Spiders (hub with long arms, source at arm tip)")
    if args.quick:
        params = [(3, 4), (4, 3), (5, 3), (6, 2)]
    else:
        params = [(a, l) for a in range(3, 8) for l in range(2, 6)]
    for arms, length in params:
        V, E, src = spider(arms, length)
        r = test_instance(f"Spider({arms},{length})", V, E, src,
                          verbose=args.verbose)
        if r:
            results.append(r)
            if r["gap"] > 0:
                found_gaps.append(r)
    print()

    # --- 3. Double brooms ---
    print("[3] Double brooms (two hubs at different depths)")
    if args.quick:
        params = [(3, 3, 2, 3), (4, 4, 1, 3), (3, 5, 3, 4)]
    else:
        params = [(p, m1, g, m2)
                  for p in range(2, 6)
                  for m1 in range(2, 5)
                  for g in range(1, 4)
                  for m2 in range(2, 5)]
    for p, m1, g, m2 in params:
        V, E = double_broom(p, m1, g, 0, m2)
        r = test_instance(f"DblBroom({p},{m1},{g},{m2})", V, E, 0,
                          verbose=args.verbose)
        if r:
            results.append(r)
            if r["gap"] > 0:
                found_gaps.append(r)
    print()

    # --- 4. Tadpoles ---
    print("[4] Tadpoles (cycle + tail, optional leaves at junction)")
    if args.quick:
        params = [(5, 3, 0), (6, 4, 2), (8, 3, 3)]
    else:
        params = [(c, t, l)
                  for c in range(4, 9)
                  for t in range(2, 6)
                  for l in range(0, 5)]
    for cyc, tail, leaves in params:
        V, E, src = tadpole(cyc, tail, leaves)
        r = test_instance(f"Tadpole({cyc},{tail},{leaves})", V, E, src,
                          verbose=args.verbose)
        if r:
            results.append(r)
            if r["gap"] > 0:
                found_gaps.append(r)
    print()

    # --- 5. Lobsters ---
    print("[5] Lobsters (caterpillar with branched pendants)")
    if args.quick:
        params = [(5, 2, 2), (6, 2, 3), (4, 3, 2)]
    else:
        params = [(s, b, l)
                  for s in range(3, 8)
                  for b in range(1, 4)
                  for l in range(1, 4)]
    for spine, branches, leaves in params:
        V, E = lobster(spine, branches, leaves)
        r = test_instance(f"Lobster({spine},{branches},{leaves})", V, E, 0,
                          verbose=args.verbose)
        if r:
            results.append(r)
            if r["gap"] > 0:
                found_gaps.append(r)
    print()

    # --- 6. Trees with two hubs ---
    print("[6] Trees with two hubs at different depths")
    if args.quick:
        params = [(3, 4, 2, 4), (4, 3, 3, 5), (5, 3, 2, 3)]
    else:
        params = [(p, m1, g, m2)
                  for p in range(2, 6)
                  for m1 in range(3, 6)
                  for g in range(1, 4)
                  for m2 in range(3, 6)]
    for p, m1, g, m2 in params:
        V, E = tree_with_two_hubs(p, m1, g, m2)
        r = test_instance(f"TwoHub({p},{m1},{g},{m2})", V, E, 0,
                          verbose=args.verbose)
        if r:
            results.append(r)
            if r["gap"] > 0:
                found_gaps.append(r)
    print()

    # --- Summary ---
    print("=" * 65)
    print(f"  Total instances tested: {len(results)}")
    print(f"  Instances with JDD > max(d+, IHTV_LP): {len(found_gaps)}")
    print("=" * 65)

    if found_gaps:
        print("\n*** STRICT IMPROVEMENT INSTANCES ***")
        for r in found_gaps:
            print(f"  {r['name']}: n={r['n']} tau={r['tau']} "
                  f"d+={r['dp']} IHTV_LP={r['ihtv_lp']} "
                  f"JDD={r['jdd']} gap={r['gap']}")

    # Save results
    out_path = os.path.join(args.output, "jdd_gap_search.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "name", "n", "m", "tau", "ecc", "dp", "ihtv",
            "ihtv_lp", "jdd", "max_cl", "gap"])
        w.writeheader()
        w.writerows(results)
    print(f"\nResults saved to {out_path}")

    # Save gaps separately if any
    if found_gaps:
        gap_path = os.path.join(args.output, "jdd_strict_gaps.csv")
        with open(gap_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[
                "name", "n", "m", "tau", "ecc", "dp", "ihtv",
                "ihtv_lp", "jdd", "max_cl", "gap"])
            w.writeheader()
            w.writerows(found_gaps)
        print(f"Gap instances saved to {gap_path}")


if __name__ == "__main__":
    main()
