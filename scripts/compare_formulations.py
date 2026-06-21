#!/usr/bin/env python3
"""
Head-to-head comparison of MBT formulations (requires Gurobi):

  ours      Haugland's pruned-arc model + disjunctive screening + JDD + first-call
            precedence cuts + symmetry-breaking + warm start + clique cuts.
  haugbare  Haugland's pruned-arc decision model with NO cuts at all (bare baseline).
  haugland  Haugland (2024): pruned-arc decision model + (13a)/(13b) clique cuts.
            (None of our strengthenings.)
  iht       Ivanova-Haugland-Tvedt (2023) decision model (2): full arcs, sp-based
            variable reduction, no cuts.
  desousa   de Sousa et al. (2018) optimisation model (1): min z, with the
            authors' hop/source variable fixing and pi=0 valid inequalities.

Each competing formulation is run with its OWN enhancements only; the common
inputs are the *basic combinatorial* lower bound (eccentricity / log / IHT /
d+, WITHOUT our disjunctive or JDD bounds) and the greedy upper bound, so the
comparison is fair. The harness asserts that every method solving to optimality
agrees on tau.

Usage:
  PYTHONPATH=. python scripts/compare_formulations.py --bench-dir instances/hard \
        --time-limit 1800 --out results_strengthened/formulations_hard.csv
"""
import os, sys, csv, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt import graphs
from mbt.graphs import greedy_broadcast_time
from mbt.bounds import eccentricity_bound, log_bound, ihtv_bound, d_plus_bound
from mbt.strengthened import solve_strengthened
from mbt.iht import solve_iht
from mbt.desousa import solve_desousa


def comb_lb(V, E, s):
    return max(eccentricity_bound(V, E, s), log_bound(V, E, s),
               ihtv_bound(V, E, s) or 0, d_plus_bound(V, E, s))


def _timed(fn):
    """Run fn(); return (value, seconds, error-or-None). Catches failures
    (e.g. a baseline model running out of memory) so one method never loses the
    whole instance's row."""
    t0 = time.time()
    try:
        return fn(), round(time.time() - t0, 1), None
    except Exception as ex:
        return None, round(time.time() - t0, 1), repr(ex)[:100]


def run_one(name, V, E, s, time_limit):
    lb = comb_lb(V, E, s)
    ub = greedy_broadcast_time(V, E, s) or (len(V) - 1)
    row = {"name": name, "n": len(V), "m": len(E), "lb": lb, "ub": ub}
    taus = {}

    # ---- ours (full strengthened pipeline) ----
    r, row["t_ours"], err = _timed(
        lambda: solve_strengthened(V, E, s, ip_time_limit=time_limit, silent=True))
    row["tau_ours"] = (r.tau if r else None)
    row["lb_ours"] = (getattr(r, "lb_final", lb) if r else lb)
    row["ub_ours"] = (getattr(r, "ub_final", ub) if r else ub)
    row["ours_status"] = (("optimal" if getattr(r, "proven", False) else "timelimit")
                          if r else f"ERROR:{err}")
    if r is not None and r.tau is not None and getattr(r, "proven", False):
        taus["ours"] = r.tau

    # ---- Haugland (clique cuts only, no our strengthenings) ----
    rh, row["t_haug"], err = _timed(
        lambda: solve_strengthened(V, E, s, ip_time_limit=time_limit, silent=True,
                                   use_disjunctive=False, use_precedence=False,
                                   use_symmetry=False, use_warm_start=False,
                                   use_facet_callback=True))
    row["tau_haug"] = (rh.tau if rh else None)
    row["lb_haug"] = (getattr(rh, "lb_final", lb) if rh else lb)
    row["ub_haug"] = (getattr(rh, "ub_final", ub) if rh else ub)
    row["haug_status"] = (("optimal" if getattr(rh, "proven", False) else "timelimit")
                          if rh else f"ERROR:{err}")
    if rh is not None and rh.tau is not None and getattr(rh, "proven", False):
        taus["haugland"] = rh.tau

    # ---- Haugland (bare): pruned-arc decision model, NO cuts at all ----
    rb, row["t_haugbare"], err = _timed(
        lambda: solve_strengthened(V, E, s, ip_time_limit=time_limit, silent=True,
                                   use_disjunctive=False, use_precedence=False,
                                   use_symmetry=False, use_warm_start=False,
                                   use_facet_callback=False))
    row["tau_haugbare"] = (rb.tau if rb else None)
    row["lb_haugbare"] = (getattr(rb, "lb_final", lb) if rb else lb)
    row["ub_haugbare"] = (getattr(rb, "ub_final", ub) if rb else ub)
    row["haugbare_status"] = (("optimal" if getattr(rb, "proven", False) else "timelimit")
                              if rb else f"ERROR:{err}")
    if rb is not None and rb.tau is not None and getattr(rb, "proven", False):
        taus["haugbare"] = rb.tau

    # ---- IHT decision model ----
    res, row["t_iht"], err = _timed(
        lambda: solve_iht(V, E, s, lb, ub, time_limit=time_limit, silent=True))
    tau_i, st_i, lbi, ubi = res if res else (None, f"ERROR:{err}", lb, ub)
    row["tau_iht"] = tau_i; row["iht_status"] = st_i
    row["lb_iht"] = lbi; row["ub_iht"] = ubi
    if tau_i is not None and st_i == "optimal":
        taus["iht"] = tau_i

    # ---- de Sousa optimisation model ----
    res, row["t_desousa"], err = _timed(
        lambda: solve_desousa(V, E, s, T=ub, lb=lb, time_limit=time_limit, silent=True))
    tau_d, st_d, lbd, ubd = res if res else (None, f"ERROR:{err}", lb, ub)
    row["tau_desousa"] = tau_d; row["desousa_status"] = st_d
    row["lb_desousa"] = lbd; row["ub_desousa"] = ubd
    if tau_d is not None and st_d == "optimal":
        taus["desousa"] = tau_d

    # ---- correctness cross-check (only over methods that proved optimality) ----
    vals = set(taus.values())
    row["agree"] = (len(vals) <= 1)
    if not row["agree"]:
        row["DISAGREEMENT"] = str(taus)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", default=os.path.join(REPO, "instances", "hard"))
    ap.add_argument("--out", default=os.path.join(REPO, "results_strengthened", "formulations.csv"))
    ap.add_argument("--time-limit", type=float, default=1800)
    ap.add_argument("--max-n", type=int, default=10**9, help="skip instances with n > max-n")
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.bench_dir) if f.endswith(".txt"))
    rows = []
    for fn in files:
        name = fn[:-4]
        try:
            V, E = graphs.load_edge_list(os.path.join(args.bench_dir, fn))
        except Exception as ex:
            print(f"  SKIP {name}: {ex}"); continue
        if not V or not E or len(V) > args.max_n:
            print(f"  SKIP {name}"); continue
        srcf = os.path.join(args.bench_dir, name + ".src")
        s = V[0]
        if os.path.exists(srcf):
            tok = open(srcf).read().strip().split()[0] if open(srcf).read().strip() else ""
            if tok.lstrip("-").isdigit():
                s = int(tok)
        if s not in set(V):
            print(f"  SKIP {name}: source not in graph"); continue
        try:
            row = run_one(name, V, E, s, args.time_limit)
        except Exception as ex:
            print(f"  ERROR {name}: {ex!r}"); continue
        rows.append(row)
        flag = "" if row["agree"] else "  *** TAU DISAGREEMENT ***"

        def cell(p):
            tau = row.get(f"tau_{p}"); st = str(row.get(f"{p}_status", ""))
            v = (str(tau) if (tau is not None and st.startswith("optimal"))
                 else f"[{row.get('lb_' + p)}-{row.get('ub_' + p)}]")
            return f"{v}/{row.get('t_' + p)}s"

        print(f"  {name:16s} n={row['n']:4d} | ours {cell('ours')} | haug {cell('haug')} "
              f"| bare {cell('haugbare')} | iht {cell('iht')} | deS {cell('desousa')}{flag}", flush=True)

    if not rows:
        print("no instances solved"); return
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cols = ["name", "n", "m", "lb", "ub",
            "tau_ours", "lb_ours", "ub_ours", "ours_status", "t_ours",
            "tau_haug", "lb_haug", "ub_haug", "haug_status", "t_haug",
            "tau_haugbare", "lb_haugbare", "ub_haugbare", "haugbare_status", "t_haugbare",
            "tau_iht", "lb_iht", "ub_iht", "iht_status", "t_iht",
            "tau_desousa", "lb_desousa", "ub_desousa", "desousa_status", "t_desousa",
            "agree", "DISAGREEMENT"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    n_dis = sum(1 for r in rows if not r["agree"])
    print(f"\nwrote {args.out}  ({len(rows)} instances, {n_dis} tau-disagreements)")
    if n_dis:
        print("  *** investigate disagreements before trusting timings ***")


if __name__ == "__main__":
    main()
