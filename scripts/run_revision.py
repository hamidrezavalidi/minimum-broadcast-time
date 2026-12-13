"""
Experiment runner for the revision. One resumable CSV per experiment.

    python scripts/run_revision.py bounds      lower/upper bounds, LP thresholds
    python scripts/run_revision.py reference   the reference configuration
    python scripts/run_revision.py baselines   Haugland (clique cuts), IHT, de Sousa
    python scripts/run_revision.py ablation    one switch at a time vs. the reference
    python scripts/run_revision.py cpsat       reference with the CP-SAT finder
    python scripts/run_revision.py summary     tables from the CSVs

Every solver run uses the same Gurobi build, thread count, seed and total
wall-clock limit, and each row records them. A run that is already in the CSV is
skipped, so an interrupted experiment can simply be started again.

Trees are left out of the timed experiments (use --include-trees to keep them);
the bounds experiment covers every instance.
"""

import argparse
import csv
import gc
import math
import os
import platform
import sys
import time
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt import graphs                                            # noqa: E402

SETS = ("interconnect", "hard", "rgg", "revision", "literature")   # default sets
ALL_SETS = SETS + ("revision_large", "literature_large")


# --------------------------------------------------------------------------- #
# Configurations
# --------------------------------------------------------------------------- #

def reference_config():
    from mbt.bottomup_rev import Config
    return Config()


def ablation_configs():
    """Name -> configuration; each differs from the reference in one component
    (``pilot`` is the whole configuration of the first pilot run)."""
    from mbt.bottomup_rev import pilot_config
    ref = reference_config()
    return {
        # search
        "no_lp_phase":             replace(ref, lp_phase=False),
        "lp_linear":               replace(ref, lp_search="linear"),
        "ip_binary":               replace(ref, ip_search="binary"),
        "binary_no_lp":            replace(ref, ip_search="binary", lp_phase=False),
        # clique inequalities in the LP phase
        "lp_cliques_cutloop":      replace(ref, lp_cliques="cutloop"),
        "lp_cliques_static":       replace(ref, lp_cliques="auto"),
        # feasibility oracle
        "finder_gurobi":           replace(ref, finder="gurobi"),
        "finder_cpsat":            replace(ref, finder="cpsat"),
        "cap_off":                 replace(ref, cap_k=None),
        "mip_focus_bound":         replace(ref, mip_focus=3),
        "branch_priority_off":     replace(ref, branch_priority=False),
        "ip_cuts_callback":        replace(ref, ip_cut_mode="fast"),
        "ip_cuts_off":             replace(ref, ip_cuts=False),
        # model
        "coverage_model":          replace(ref, model="coverage"),
        # deadlines and the cut-vertex bound
        "no_deadlines_no_dom":     replace(ref, deadlines="none", start_bound="lit"),
        "deadlines_without_dom":   replace(ref, start_bound="lit"),
        "dom_without_deadlines":   replace(ref, deadlines="none"),
        # symmetry
        "gurobi_symmetry_default": replace(ref, gurobi_symmetry=-1),
        "gurobi_symmetry_off":     replace(ref, gurobi_symmetry=0),
        "static_symmetry_off":     replace(ref, static_symmetry=False),
        # bounds
        "start_comb":              replace(ref, start_bound="comb"),
        "start_with_jdd":          replace(ref, start_bound="lit+dom+jdd"),
        "ub_greedy":               replace(ref, ub="greedy"),
        "ub_tree":                 replace(ref, ub="tree"),
        "ub_probe_off":            replace(ref, ub_probe_time=0.0),
        # withdrawn inequality
        "precedence_on":           replace(ref, precedence=True),
        # the first pilot
        "pilot":                   pilot_config(),
    }


# --------------------------------------------------------------------------- #
# Instances and CSV
# --------------------------------------------------------------------------- #

def load_instances(args, with_trees):
    """List of (set, name, V, E, source), smallest first."""
    out = []
    missing = []
    for sset in args.sets:
        folder = os.path.join(args.instances, sset)
        if not os.path.isdir(folder):
            print(f"  [skip] no folder {folder}")
            continue
        manifest = os.path.join(folder, "manifest.csv")
        if os.path.exists(manifest):
            with open(manifest, newline="") as f:
                names = [row["name"] for row in csv.DictReader(f)]
        else:
            names = sorted(fn[:-4] for fn in os.listdir(folder) if fn.endswith(".txt"))
        for name in names:
            if args.only and name not in args.only:
                continue
            if not os.path.exists(os.path.join(folder, name + ".txt")):
                missing.append(name)              # see instances/import_literature.py
                continue
            V, E = graphs.load_edge_list(os.path.join(folder, name + ".txt"))
            with open(os.path.join(folder, name + ".src")) as f:
                s = int(f.read().strip())
            if args.max_n and len(V) > args.max_n:
                continue
            if not with_trees and len(E) == len(V) - 1:
                continue
            out.append((sset, name, V, E, s))
    if missing:
        print(f"  [skip] {len(missing)} instance files are not on disk "
              f"(e.g. {missing[0]}); run instances/import_literature.py")
    out.sort(key=lambda t: (len(t[3]), t[1]))
    return out


class Sink:
    """Append-only CSV with a fixed header and a set of finished keys."""

    def __init__(self, path, fields, key):
        self.path, self.fields, self.key = path, fields, key
        self.done = set()
        self.rows = []
        if os.path.exists(path):
            with open(path, newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames:              # keep the header of the file
                    self.fields = list(reader.fieldnames)
                for row in reader:
                    self.rows.append(row)
                    self.done.add(tuple(str(row.get(k, "")) for k in key))
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writeheader()

    def has(self, *key):
        return tuple(str(k) for k in key) in self.done

    def write(self, row):
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fields, restval="",
                           extrasaction="ignore").writerow(row)
        self.done.add(tuple(str(row.get(k, "")) for k in self.key))


def meta(args, seed):
    import gurobipy as gp
    try:
        import ortools
        ort = ortools.__version__
    except Exception:
        ort = ""
    return {"seed": seed, "threads": args.threads, "time_limit": args.time_limit,
            "gurobi": ".".join(str(a) for a in gp.gurobi.version()), "ortools": ort,
            "python": platform.python_version(),
            "date": time.strftime("%Y-%m-%d %H:%M")}


def set_gurobi_defaults(args, seed):
    """Thread count and seed for every model created afterwards (the baselines
    build their own models)."""
    import gurobipy as gp
    gp.setParam("OutputFlag", 0)
    gp.setParam("Seed", seed)
    if args.threads:
        gp.setParam("Threads", args.threads)


META = ["seed", "threads", "time_limit", "gurobi", "ortools", "python", "date"]
SOLVE_FIELDS = ["set", "instance", "config", "n", "m", "tau", "lb", "ub", "status",
                "proven", "verified", "closed_by", "r_hat", "lb_start", "ub_start",
                "lb_ecc", "lb_log", "lb_dplus", "lb_iht", "lb_dom", "lb_jdd",
                "n_deadlines", "max_deadline", "n_lp", "n_lp_unknown", "n_ip",
                "n_ip_infeasible", "n_ip_capped", "n_cap_fallback", "cap_active",
                "n_orbits", "rows_sym", "rows_13a", "rows_13b", "rows_prec", "lp_cuts", "lp_cut_rounds",
                "n_lp_cut_incomplete", "rows_usercut", "n_by_cpsat", "n_by_gurobi",
                "n_ub_probe", "cuts",
                "nodes", "vars_peak", "t_bounds", "t_lp", "t_ip", "t_total",
                "error"] + META


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #

def run_config(args, sink, sset, name, V, E, s, cname, cfg, seed):
    from mbt.bottomup_rev import solve
    if sink.has(name, cname, seed):
        return
    cfg = replace(cfg, time_limit=args.time_limit, threads=args.threads, seed=seed,
                  workers=(args.threads or 8))
    row = {"set": sset, "instance": name, "config": cname, "n": len(V), "m": len(E)}
    row.update(meta(args, seed))
    log = (lambda msg: print(msg, flush=True)) if args.verbose else None
    t0 = time.time()
    try:
        row.update(solve(V, E, s, cfg, log=log))
    except Exception as ex:                       # keep going; record the failure
        row.update(status="error", error=repr(ex)[:200],
                   t_total=round(time.time() - t0, 3))
    sink.write(row)
    gc.collect()
    print(f"  {name:26s} {cname:24s} tau={row.get('tau', '')!s:>3} "
          f"[{row.get('lb', '')},{row.get('ub', '')}] {row.get('status', ''):9s} "
          f"lp={row.get('n_lp', '')} ip={row.get('n_ip', '')} "
          f"t={row.get('t_total', '')}", flush=True)


def exp_reference(args, cname="reference", cfg=None, fname="reference.csv"):
    cfg = cfg or reference_config()
    sink = Sink(os.path.join(args.out, fname), SOLVE_FIELDS,
                ("instance", "config", "seed"))
    for seed in args.seeds:
        set_gurobi_defaults(args, seed)
        for (sset, name, V, E, s) in load_instances(args, args.include_trees):
            run_config(args, sink, sset, name, V, E, s, cname, cfg, seed)


def exp_cpsat(args):
    exp_reference(args, "cpsat_finder", replace(reference_config(), finder="cpsat"),
                  "cpsat.csv")


def exp_ablation(args):
    ref_path = os.path.join(args.out, "reference.csv")
    if not os.path.exists(ref_path):
        sys.exit("run the reference experiment first (reference.csv is missing)")
    keep = set()
    with open(ref_path, newline="") as f:
        for row in csv.DictReader(f):
            slow = float(row.get("t_total") or 0) >= args.min_time
            solved = row.get("proven") == "True"
            if (slow and solved) or (not solved and not args.skip_unsolved):
                keep.add(row["instance"])
    configs = ablation_configs()
    if args.configs:
        configs = {k: v for k, v in configs.items() if k in args.configs}
    sink = Sink(os.path.join(args.out, "ablation.csv"), SOLVE_FIELDS,
                ("instance", "config", "seed"))
    insts = [t for t in load_instances(args, args.include_trees) if t[1] in keep]
    print(f"ablation: {len(insts)} instances (reference time >= {args.min_time}s "
          f"or unsolved), {len(configs)} configurations")
    for seed in args.seeds:
        set_gurobi_defaults(args, seed)
        for (sset, name, V, E, s) in insts:
            for cname, cfg in configs.items():
                run_config(args, sink, sset, name, V, E, s, cname, cfg, seed)


BASE_FIELDS = ["set", "instance", "method", "n", "m", "tau", "lb", "ub", "status",
               "proven", "lb_start", "ub_start", "t_total", "error"] + META


def _baseline(method, V, E, s, limit):
    """Run one baseline exactly as published (no component of ours). Returns
    (tau or None, lb, ub, status, lb_start, ub_start)."""
    from mbt.bounds import eccentricity_bound, log_bound, ihtv_bound, d_plus_bound
    t0 = time.time()
    if method in ("haugland", "haugland_nocuts"):
        from mbt.strengthened import solve_strengthened
        r = solve_strengthened(V, E, s, ip_time_limit=limit, silent=True,
                               use_disjunctive=False, use_precedence=False,
                               use_symmetry=False, use_warm_start=False,
                               use_facet_callback=(method == "haugland"),
                               deadline=t0 + limit)
        return (r.tau if r.proven else None, r.lb_final, r.ub_final,
                "optimal" if r.proven else "timelimit",
                r.lb_combinatorial, r.ub_greedy)
    lb = max(eccentricity_bound(V, E, s), log_bound(V, E, s),
             ihtv_bound(V, E, s) or 0, d_plus_bound(V, E, s))
    ub = graphs.greedy_broadcast_time(V, E, s) or (len(V) - 1)
    if method == "iht":
        from mbt.iht import solve_iht
        tau, status, lo, hi = solve_iht(V, E, s, lb, ub, time_limit=limit,
                                        silent=True, deadline=t0 + limit)
    elif method == "desousa":
        from mbt.desousa import solve_desousa
        tau, status, lo, hi = solve_desousa(V, E, s, T=ub, lb=lb,
                                            time_limit=max(1.0, limit - (time.time() - t0)),
                                            silent=True)
    else:
        raise ValueError(method)
    proven = tau is not None and lo == hi
    return (tau if proven else None, lo, hi,
            "optimal" if proven else "timelimit", lb, ub)


def _baseline_child(method, V, E, s, limit, threads, seed, queue):
    """Runs one baseline in its own process and reports through ``queue``."""
    import gurobipy as gp
    gp.setParam("OutputFlag", 0)
    gp.setParam("Seed", seed)
    if threads:
        gp.setParam("Threads", threads)
    t0 = time.time()
    try:
        out = _baseline(method, V, E, s, limit)
        queue.put(("ok", out, time.time() - t0))
    except Exception as ex:                       # e.g. out of memory
        queue.put(("error", repr(ex)[:200], time.time() - t0))


def exp_baselines(args):
    """Each baseline run gets its own process. A run that has not returned after
    twice the time limit plus two minutes (a model too large to build or to
    presolve does not stop at Gurobi's limit) is killed and recorded as such."""
    import multiprocessing as mp
    sink = Sink(os.path.join(args.out, "baselines.csv"), BASE_FIELDS,
                ("instance", "method", "seed"))
    hard = 2 * args.time_limit + 120
    for seed in args.seeds:
        for (sset, name, V, E, s) in load_instances(args, args.include_trees):
            for method in args.methods:
                if sink.has(name, method, seed):
                    continue
                row = {"set": sset, "instance": name, "method": method,
                       "n": len(V), "m": len(E)}
                row.update(meta(args, seed))
                queue = mp.Queue()
                proc = mp.Process(target=_baseline_child,
                                  args=(method, V, E, s, args.time_limit,
                                        args.threads, seed, queue))
                t0 = time.time()
                proc.start()
                try:
                    kind, out, secs = queue.get(timeout=hard)
                except Exception:                 # nothing came back in time
                    kind, out, secs = "killed", "", time.time() - t0
                proc.join(5)
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
                if kind == "ok":
                    tau, lo, hi, status, lb0, ub0 = out
                    row.update(tau=("" if tau is None else tau), lb=lo, ub=hi,
                               status=status, proven=(tau is not None),
                               lb_start=lb0, ub_start=ub0)
                elif kind == "error":
                    row.update(status="error", proven=False, error=out)
                else:
                    row.update(status="killed", proven=False,
                               error=f"no answer after {int(hard)} s")
                row["t_total"] = round(secs, 3)
                sink.write(row)
                print(f"  {name:26s} {method:16s} tau={row.get('tau', '')!s:>3} "
                      f"[{row.get('lb', '')},{row.get('ub', '')}] "
                      f"{row.get('status', ''):9s} t={row['t_total']}", flush=True)


BOUND_FIELDS = ["set", "instance", "n", "m", "is_tree", "lb_ecc", "lb_log", "lb_dplus",
                "lb_iht", "lb_lit", "lb_dom", "n_deadlines", "max_deadline", "t_dom",
                "lb_jdd", "t_jdd", "ub_spt", "ub_mm", "ub_treeblock", "ub_greedy",
                "t_ub_greedy", "ub_forest", "t_ub_forest", "lp_cov", "lp_cov_cliques", "lp_win", "lp_win_cliques",
                "lp_exact", "n_lp", "t_lp", "error"] + META


def exp_bounds(args):
    """Lower bounds, upper bounds and the four LP thresholds. A threshold is the
    smallest horizon in [lb_lit, ub_greedy] that the LP does not rule out:
      lp_cov          coverage relaxation (no deadlines, no clique rows)
      lp_cov_cliques  with the static clique rows
      lp_win          with the cut-vertex deadlines
      lp_win_cliques  with both
    """
    from mbt.bottomup_rev import Config, lower_bounds, lp_threshold, jdd_bound
    from mbt.deadlines import cut_vertex_deadlines
    from mbt.heuristics_lit import spt, mm_matching, treeblock, ours_ub
    from mbt.ub import forest_ub
    sink = Sink(os.path.join(args.out, "bounds.csv"), BOUND_FIELDS, ("instance",))
    seed = args.seeds[0]
    set_gurobi_defaults(args, seed)
    base = Config(time_limit=args.time_limit, threads=args.threads, seed=seed,
                  lp_time=min(600.0, args.time_limit))
    for (sset, name, V, E, s) in load_instances(args, True):
        if sink.has(name):
            continue
        row = {"set": sset, "instance": name, "n": len(V), "m": len(E),
               "is_tree": len(E) == len(V) - 1}
        row.update(meta(args, seed))
        try:
            lbs = lower_bounds(V, E, s)
            lit = max(lbs.values())
            t = time.time()
            L, dom = cut_vertex_deadlines(V, E, s)
            row.update(lbs)
            row.update(lb_lit=lit, lb_dom=dom, n_deadlines=len(L),
                       max_deadline=max(L.values(), default=0),
                       t_dom=round(time.time() - t, 3))
            row["ub_spt"] = spt(V, E, s)[0]
            row["ub_mm"] = mm_matching(V, E, s)[0]
            row["ub_treeblock"] = treeblock(V, E, s)[0]
            t = time.time()
            ub = ours_ub(V, E, s)[0]
            row.update(ub_greedy=ub, t_ub_greedy=round(time.time() - t, 3))
            t = time.time()
            ubf = forest_ub(V, E, s, lb=max(lit, dom))[0]
            row.update(ub_forest=ubf, t_ub_forest=round(time.time() - t, 3))
            ub = min(ub, ubf)
            t = time.time()
            row["lb_jdd"] = jdd_bound(V, E, s, max(lbs["lb_ecc"], 1), ub)
            row["t_jdd"] = round(time.time() - t, 3)

            def thr(deadlines, cliques, start):
                cfg = replace(base, deadlines=deadlines, lp_cliques=cliques)
                return lp_threshold(V, E, s, cfg, start, ub)

            n_lp, t_lp, exact = 0, 0.0, True
            cov, k, tt, ex = thr("none", "off", lit)
            n_lp, t_lp, exact = n_lp + k, t_lp + tt, exact and ex
            covc, k, tt, ex = thr("none", "auto", cov)
            n_lp, t_lp, exact = n_lp + k, t_lp + tt, exact and ex
            if L:
                win, k, tt, ex = thr("cut", "off", cov)
                n_lp, t_lp, exact = n_lp + k, t_lp + tt, exact and ex
                winc, k, tt, ex = thr("cut", "auto", max(covc, win))
                n_lp, t_lp, exact = n_lp + k, t_lp + tt, exact and ex
            else:                                  # no cut vertex: windows change nothing
                win, winc = cov, covc
            row.update(lp_cov=cov, lp_cov_cliques=covc, lp_win=win,
                       lp_win_cliques=winc, lp_exact=exact, n_lp=n_lp,
                       t_lp=round(t_lp, 3))
        except Exception as ex:
            row["error"] = repr(ex)[:200]
        sink.write(row)
        gc.collect()
        print(f"  {name:26s} lit={row.get('lb_lit', '')} dom={row.get('lb_dom', '')} "
              f"jdd={row.get('lb_jdd', '')} lp={row.get('lp_cov', '')}/"
              f"{row.get('lp_cov_cliques', '')}/{row.get('lp_win', '')}/"
              f"{row.get('lp_win_cliques', '')} ub={row.get('ub_greedy', '')}",
              flush=True)


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #

def _read(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _sgm(times, shift=1.0):
    """Shifted geometric mean."""
    if not times:
        return float("nan")
    return math.exp(sum(math.log(t + shift) for t in times) / len(times)) - shift


def exp_summary(args):
    lines = []

    def emit(text=""):
        print(text)
        lines.append(text)

    ref = _read(os.path.join(args.out, "reference.csv"))
    base = _read(os.path.join(args.out, "baselines.csv"))
    abl = _read(os.path.join(args.out, "ablation.csv"))
    cps = _read(os.path.join(args.out, "cpsat.csv"))
    runs = {}                                   # method -> {(instance, seed): row}
    for row in ref:
        runs.setdefault("ours", {})[(row["instance"], row["seed"])] = row
    for row in cps:
        runs.setdefault("ours (CP-SAT)", {})[(row["instance"], row["seed"])] = row
    for row in base:
        runs.setdefault(row["method"], {})[(row["instance"], row["seed"])] = row
    if not runs:
        emit("no results yet")
        return

    def time_of(row):
        limit = float(row.get("time_limit") or args.time_limit)
        if row.get("proven") != "True":
            return limit
        return min(float(row.get("t_total") or limit), limit)

    emit("Solver and settings found in the result files")
    for m, d in runs.items():
        seen = sorted({(r["gurobi"], r["threads"], r["time_limit"]) for r in d.values()})
        emit(f"  {m:16s} " + "; ".join(f"Gurobi {g}, threads {t}, limit {tl}s"
                                        for g, t, tl in seen))

    # disagreement on proven optima
    emit()
    taus = {}
    for m, d in runs.items():
        for (inst, _), r in d.items():
            if r.get("proven") == "True" and r.get("tau") not in ("", None):
                taus.setdefault(inst, {}).setdefault(int(r["tau"]), set()).add(m)
    bad = {i: t for i, t in taus.items() if len(t) > 1}
    emit(f"Proven optima disagree on {len(bad)} instance(s)"
         + ("" if not bad else ": " + str(bad)))
    # comparison with the literature (manifests of the literature sets)
    known, pubs = {}, {}
    for sset in ALL_SETS:
        for row in _read(os.path.join(args.instances, sset, "manifest.csv")):
            if row.get("known_tau"):
                known[row["name"]] = int(row["known_tau"])
            if row.get("pub_lb"):
                pubs[row["name"]] = (int(row["pub_lb"]), int(row["pub_ub"]))
    wrong = {i: (known[i], sorted(t)) for i, t in taus.items()
             if i in known and set(t) != {known[i]}}
    emit(f"Known optima (published or by construction): "
         f"{sum(i in known for i in taus)} instances checked, {len(wrong)} differ"
         + ("" if not wrong else ": " + str(wrong)))
    outside = {i: (pubs[i], sorted(t)) for i, t in taus.items()
               if i in pubs and any(not pubs[i][0] <= v <= pubs[i][1] for v in t)}
    emit(f"Proven optima outside the published bounds: {len(outside)}"
         + ("" if not outside else ": " + str(outside)))
    open_lit = sorted(i for i, (lo, hi) in pubs.items() if lo < hi and i not in known)
    for m, d in runs.items():
        closed = sorted({i for (i, _), r in d.items()
                         if i in open_lit and r.get("proven") == "True"})
        tried = {i for (i, _) in d if i in open_lit}
        if tried:
            emit(f"  open in the literature, solved by {m}: {len(closed)} of "
                 f"{len(tried)} attempted {closed}")
    unverified = [k for k, r in runs.get("ours", {}).items()
                  if r.get("proven") == "True" and r.get("verified") != "True"]
    emit(f"Reference runs with an unverified schedule: {len(unverified)} {unverified[:5]}")

    # per method, on the instances every method attempted
    common = None
    for d in runs.values():
        common = set(d) if common is None else (common & set(d))
    emit()
    emit(f"All methods, {len(common)} common runs (unsolved runs count the time limit)")
    emit(f"  {'method':16s} {'solved':>7s} {'total s':>10s} {'sgm s':>9s}")
    for m, d in runs.items():
        rows = [d[k] for k in common]
        emit(f"  {m:16s} {sum(r.get('proven') == 'True' for r in rows):7d} "
             f"{sum(time_of(r) for r in rows):10.1f} "
             f"{_sgm([time_of(r) for r in rows]):9.2f}")
    sets = sorted({d[k]["set"] for d in runs.values() for k in common})
    for sset in sets:
        emit(f"  -- set {sset}")
        for m, d in runs.items():
            rows = [d[k] for k in common if d[k]["set"] == sset]
            emit(f"  {m:16s} {sum(r.get('proven') == 'True' for r in rows):7d} "
                 f"{sum(time_of(r) for r in rows):10.1f} "
                 f"{_sgm([time_of(r) for r in rows]):9.2f}   ({len(rows)} runs)")

    # how the reference closes instances
    if ref:
        emit()
        emit("Reference: how optimality was established")
        for how in ("bounds", "lp", "ip"):
            emit(f"  closed by {how:6s}: "
                 f"{sum(r.get('closed_by') == how for r in ref)}")
        emit(f"  unsolved        : {sum(r.get('proven') != 'True' for r in ref)}")

    # ablation
    if abl and ref:
        refd = {(r["instance"], r["seed"]): r for r in ref}
        emit()
        emit("Ablation (same instances as the reference rows they are compared with)")
        emit(f"  {'configuration':26s} {'runs':>5s} {'solved':>7s} {'ref':>5s} "
             f"{'sgm s':>9s} {'ref sgm':>9s} {'ratio':>6s} {'LPs':>6s} {'IPs':>6s}")
        byc = {}
        for r in abl:
            byc.setdefault(r["config"], []).append(r)
        for cname, rows in byc.items():
            rows = [r for r in rows if (r["instance"], r["seed"]) in refd]
            rr = [refd[(r["instance"], r["seed"])] for r in rows]
            a = _sgm([time_of(r) for r in rows])
            b = _sgm([time_of(r) for r in rr])
            emit(f"  {cname:26s} {len(rows):5d} "
                 f"{sum(r.get('proven') == 'True' for r in rows):7d} "
                 f"{sum(r.get('proven') == 'True' for r in rr):5d} "
                 f"{a:9.2f} {b:9.2f} {a / b if b else float('nan'):6.2f} "
                 f"{sum(int(r.get('n_lp') or 0) for r in rows):6d} "
                 f"{sum(int(r.get('n_ip') or 0) for r in rows):6d}")

    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiment", choices=["bounds", "reference", "baselines",
                                          "ablation", "cpsat", "summary"])
    p.add_argument("--sets", nargs="+", default=list(SETS), choices=list(ALL_SETS))
    p.add_argument("--instances", default=os.path.join(REPO, "instances"),
                   help="folder that holds the instance sets")
    p.add_argument("--only", nargs="+", help="instance names to run")
    p.add_argument("--max-n", type=int, default=0, help="skip larger instances")
    p.add_argument("--include-trees", action="store_true")
    p.add_argument("--time-limit", type=float, default=3600.0,
                   help="total wall-clock seconds per run (default 3600)")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--out", default=os.path.join(REPO, "results_revision"))
    p.add_argument("--methods", nargs="+", default=["haugland", "iht", "desousa"],
                   choices=["haugland", "haugland_nocuts", "iht", "desousa"])
    p.add_argument("--configs", nargs="+", help="ablation configurations to run")
    p.add_argument("--min-time", type=float, default=1.0,
                   help="ablation: keep instances whose reference time is at least "
                        "this many seconds, or that the reference did not solve")
    p.add_argument("--skip-unsolved", action="store_true",
                   help="ablation: leave out instances the reference did not solve")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    {"bounds": exp_bounds, "reference": exp_reference, "baselines": exp_baselines,
     "ablation": exp_ablation, "cpsat": exp_cpsat, "summary": exp_summary}[
        args.experiment](args)


if __name__ == "__main__":
    main()
