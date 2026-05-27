"""Compute d+, IHTV (procedure), IHTV_LP, JDD, JDD+, and tau on every
benchmark instance. Report strict-improvement findings.
"""
import os
import sys
import time
import csv
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt.bounds import eccentricity_bound, log_bound, ihtv_bound, d_plus_bound
from mbt.jdd import compute_ihtv_lp, compute_jdd, compute_jdd_plus
from mbt.solver import solve
from instances.generate import build_24_benchmark


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="results_jdd.csv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--time-limit", type=int, default=120)
    args = ap.parse_args()

    out = open(args.output, "w", newline="")
    writer = csv.writer(out)
    writer.writerow([
        "instance", "n", "m", "tau",
        "ecc", "log", "dplus", "ihtv", "ihtv_lp", "jdd", "jdd_plus",
        "max_dplus_ihtv_lp", "jdd_strict?", "jdd_plus_strict?",
        "max_dplus_ihtv", "jdd_strict_over_ihtv?", "jdd_plus_strict_over_ihtv?",
        "time_total",
    ])
    out.flush()

    found_jdd_strict = []
    found_jdd_plus_strict = []
    found_jdd_strict_ihtv = []
    found_jdd_plus_strict_ihtv = []
    count = 0
    for name, V, E, source in build_24_benchmark():
        if args.limit is not None and count >= args.limit:
            break
        count += 1
        print(f"[{count}] {name}: n={len(V)}, m={len(E)}")
        t0 = time.time()

        ecc = eccentricity_bound(V, E, source)
        logb = log_bound(V, E, source)
        ihtv = ihtv_bound(V, E, source) or 0
        dp = d_plus_bound(V, E, source)

        # Use solver to get tau
        r = solve(V, E, source, ip_time_limit=args.time_limit)
        tau = r.tau

        ub = tau + 2

        # LPs
        ihtv_lp_val = compute_ihtv_lp(V, E, source,
                                       lb=1,
                                       ub=ub,
                                       time_limit=args.time_limit)
        jdd_val = compute_jdd(V, E, source,
                              lb=max(ecc, dp, ihtv),
                              ub=ub, time_limit=args.time_limit)
        jdd_plus_val = compute_jdd_plus(V, E, source,
                                         lb=jdd_val, ub=ub,
                                         time_limit=args.time_limit)

        max_dpil = max(dp, ihtv_lp_val)
        max_dpi = max(dp, ihtv)

        jdd_strict = jdd_val > max_dpil
        jdd_plus_strict = jdd_plus_val > max_dpil
        jdd_strict_ihtv = jdd_val > max_dpi
        jdd_plus_strict_ihtv = jdd_plus_val > max_dpi

        if jdd_strict: found_jdd_strict.append(name)
        if jdd_plus_strict: found_jdd_plus_strict.append(name)
        if jdd_strict_ihtv: found_jdd_strict_ihtv.append(name)
        if jdd_plus_strict_ihtv: found_jdd_plus_strict_ihtv.append(name)

        elapsed = time.time() - t0
        writer.writerow([
            name, len(V), len(E), tau,
            ecc, logb, dp, ihtv, ihtv_lp_val, jdd_val, jdd_plus_val,
            max_dpil, jdd_strict, jdd_plus_strict,
            max_dpi, jdd_strict_ihtv, jdd_plus_strict_ihtv,
            f"{elapsed:.2f}",
        ])
        out.flush()
        print(f"   tau={tau}, ecc={ecc}, d+={dp}, IHTV={ihtv}, "
              f"IHTV_LP={ihtv_lp_val}, JDD={jdd_val}, JDD+={jdd_plus_val} "
              f"({elapsed:.1f}s)")
        markers = []
        if jdd_strict: markers.append("JDD>max(d+,IHTV_LP)")
        if jdd_plus_strict: markers.append("JDD+>max(d+,IHTV_LP)")
        if jdd_strict_ihtv: markers.append("JDD>max(d+,IHTV)")
        if jdd_plus_strict_ihtv: markers.append("JDD+>max(d+,IHTV)")
        if markers:
            print(f"   *** STRICT IMPROVEMENT: {', '.join(markers)} ***")
    out.close()

    print(f"\n\nSummary:")
    print(f"  JDD > max(d+, IHTV_LP) on: {found_jdd_strict}")
    print(f"  JDD+ > max(d+, IHTV_LP) on: {found_jdd_plus_strict}")
    print(f"  JDD > max(d+, IHTV) on: {found_jdd_strict_ihtv}")
    print(f"  JDD+ > max(d+, IHTV) on: {found_jdd_plus_strict_ihtv}")
    print(f"  Results CSV at: {args.output}")


if __name__ == "__main__":
    main()
