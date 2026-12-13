"""
Probe: decide one horizon r of one instance with several oracle variants.

The bottom-up method asks, at a fixed horizon r, whether a broadcast of length r
exists. This script times different ways of answering that single question, so
that the provers (for "no") and the finders (for "yes") can be compared on the
horizons that matter. Nothing here changes the solver used by run_revision.py.

  python scripts/probe_oracle.py --cases butterfly_7:11 SW-1000-4-0d2-trial2:12
                                 --variants gurobi_ref gurobi_prio cpsat
                                 --time-limit 600 --threads 8

Variants
  gurobi_ref        branch-and-cut as in the reference configuration (clique
                    separation in a callback, Symmetry = 2)
  gurobi_ref_bound  + MIPFocus = 3
  gurobi_prio       + branching priority on early rounds
  gurobi_ucut       the clique inequalities (13a)/(13b) as user-cut constraints
                    (no Python callback)
  gurobi_ucut_prio  + branching priority on early rounds
  gurobi_ucut_prio_bound   + MIPFocus = 3
  gurobi_early      relaxation: only the calls of rounds <= ceil(r/2) are binary.
                    "infeasible" is a certificate; a feasible relaxation is
                    reported as "inconclusive"
  cpsat             CP-SAT on the same model
  portfolio         CP-SAT and gurobi_ucut_prio_bound side by side, half the
                    threads each; the first definitive answer stops the other

Every "feasible" answer is checked with verify_broadcast_schedule.
"""

import argparse
import csv
import math
import os
import sys
import threading
import time
from dataclasses import replace

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt import graphs                                              # noqa: E402
from mbt.bottomup_rev import Config, _Instance, build_model         # noqa: E402
from mbt.deadlines import cut_vertex_deadlines                      # noqa: E402
from mbt.heuristics_lit import verify_broadcast_schedule            # noqa: E402
from mbt.symmetry import source_neighbor_orbits, symmetry_index     # noqa: E402

SETS = ("literature", "revision", "interconnect", "hard", "rgg",
        "literature_large", "revision_large")
VARIANTS = ("gurobi_ref", "gurobi_ref_bound", "gurobi_prio", "gurobi_ucut",
            "gurobi_ucut_prio", "gurobi_ucut_prio_bound", "gurobi_early", "cpsat",
            "portfolio")
PORTFOLIO_PROVER = "gurobi_ucut_prio_bound"


def load(name):
    for sset in SETS:
        path = os.path.join(REPO, "instances", sset, name + ".txt")
        if os.path.exists(path):
            V, E = graphs.load_edge_list(path)
            with open(os.path.join(REPO, "instances", sset, name + ".src")) as f:
                return V, E, int(f.read().strip())
    raise FileNotFoundError(name)


# --------------------------------------------------------------------------- #
# Gurobi variants
# --------------------------------------------------------------------------- #

def gurobi_model(inst, r, L, orbits, variant, threads, seed):
    """Build the integer model of the reference configuration and apply the
    variant. Returns (model, callback or None)."""
    from gurobipy import GRB
    cfg = Config(threads=threads, seed=seed)
    model, _ = build_model(inst, r, L, cfg, integer=True, orbits=orbits)
    if model is None:
        return None, None
    model.Params.Seed = seed
    if threads:
        model.Params.Threads = threads
    model.Params.Symmetry = 2
    x = model._x
    cb = None
    if variant.startswith("gurobi_ucut") or variant == "gurobi_early":
        from mbt.facets import add_all_13a_static, add_all_13b_static
        before = model.NumConstrs
        add_all_13a_static(model)
        add_all_13b_static(model)
        model.update()
        for c in model.getConstrs()[before:]:
            c.Lazy = -1                           # user cut: pulled in when violated
    else:
        from mbt.callbacks import FacetSeparator
        cb = FacetSeparator(separate_13a=True, separate_13b=True)
        model.Params.PreCrush = 1
    if "prio" in variant:
        for (u, v, k), var in x.items():
            var.BranchPriority = r - k + 1        # early rounds first
    if variant.endswith("_bound"):
        model.Params.MIPFocus = 3
    if variant == "gurobi_early":
        k0 = math.ceil(r / 2)
        for (u, v, k), var in x.items():
            if k > k0:
                var.VType = GRB.CONTINUOUS
            else:
                var.BranchPriority = r - k + 1
    model.update()
    return model, cb


def gurobi_answer(model, relaxation=False):
    from gurobipy import GRB
    status = model.Status
    if status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
        return "infeasible", None
    if status == GRB.OPTIMAL or (model.SolCount > 0 and status in (
            GRB.TIME_LIMIT, GRB.INTERRUPTED)):
        if relaxation:
            return "inconclusive", None
        keys = list(model._x.keys())
        vals = model.getAttr("X", [model._x[k] for k in keys])
        return "feasible", [k for k, val in zip(keys, vals) if val > 0.5]
    if status == GRB.INTERRUPTED:
        return "interrupted", None
    return "unknown", None


# --------------------------------------------------------------------------- #
# CP-SAT
# --------------------------------------------------------------------------- #

def cpsat_model(inst, r, L, orbits):
    from ortools.sat.python import cp_model
    V, s, N, d = inst.V, inst.s, inst.N, inst.d
    A, delta = inst.A, inst.delta
    m = cp_model.CpModel()
    x = {}
    for (u, v) in A:
        for k in range(delta[(u, v)], r - L.get(v, 0) + 1):
            x[(u, v, k)] = m.NewBoolVar("")
    nonsrc = [v for v in V if v != s]
    inc, out = {}, {}
    for (u, v, k), z in x.items():
        inc.setdefault(v, {}).setdefault(k, []).append(z)
        out.setdefault((u, k), []).append(z)
    inf = {}
    for v in nonsrc:
        allinc = [z for lst in inc.get(v, {}).values() for z in lst]
        if not allinc:
            return None, None
        m.AddExactlyOne(allinc)
        for k in range(0, r + 1):
            inf[(v, k)] = m.NewBoolVar("")
            prev = inf[(v, k - 1)] if k >= 1 else 0
            m.Add(inf[(v, k)] == prev + sum(inc[v].get(k, [])))
    for (u, k), lst in out.items():
        if u == s:
            m.AddAtMostOne(lst)
            if k >= 2:
                m.Add(sum(lst) <= sum(out.get((u, k - 1), [])))
            continue
        # clique (13a): u calls in round k, or u is informed in round k or later
        late = [z for kk, zs in inc[u].items() if kk >= k for z in zs]
        m.AddAtMostOne(lst + late)
        for z in lst:
            m.AddImplication(z, inf[(u, k - 1)])
        # u calls in round k only if it was informed, or called, in round k-1
        m.Add(sum(lst) <= sum(inc[u].get(k - 1, [])) + sum(out.get((u, k - 1), [])))
    for k in range(1, r + 1):                       # at most doubling per round
        new_k = [z for v in nonsrc for z in inc[v].get(k, [])]
        if new_k:
            m.Add(sum(new_k) <= sum(inf[(v, k - 1)] for v in nonsrc) + 1)
    if orbits:
        for (a, b, k, ak, bk) in symmetry_index(r, N, set(A), delta, orbits):
            ak = [x[key] for key in ak if key in x]
            bk = [x[key] for key in bk if key in x]
            if ak or bk:
                m.Add(sum(ak) >= sum(bk))
    return m, x


def cpsat_solver(threads, seed, limit):
    from ortools.sat.python import cp_model
    sv = cp_model.CpSolver()
    p = sv.parameters
    p.max_time_in_seconds = max(limit, 0.01)
    p.num_search_workers = threads
    p.random_seed = seed
    p.linearization_level = 1
    return sv


def cpsat_answer(sv, status, x):
    from ortools.sat.python import cp_model
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "feasible", [key for key, var in x.items() if sv.Value(var)]
    if status == cp_model.INFEASIBLE:
        return "infeasible", None
    return "unknown", None


# --------------------------------------------------------------------------- #
# One probe
# --------------------------------------------------------------------------- #

def probe(inst, r, L, orbits, variant, limit, threads, seed):
    """Return (answer, calls, seconds, nodes, who)."""
    t0 = time.time()
    if variant == "cpsat":
        m, x = cpsat_model(inst, r, L, orbits)
        if m is None:
            return "infeasible", None, time.time() - t0, 0, "cpsat"
        sv = cpsat_solver(threads, seed, limit - (time.time() - t0))
        ans, calls = cpsat_answer(sv, sv.Solve(m), x)
        return ans, calls, time.time() - t0, 0, "cpsat"

    if variant == "portfolio":
        half = max(1, threads // 2)
        model, cb = gurobi_model(inst, r, L, orbits, PORTFOLIO_PROVER, half, seed)
        m, x = cpsat_model(inst, r, L, orbits)
        if model is None or m is None:
            return "infeasible", None, time.time() - t0, 0, "model"
        left = limit - (time.time() - t0)
        model.Params.TimeLimit = max(left, 0.01)
        sv = cpsat_solver(max(1, threads - half), seed, left)
        box = {}

        def run_cpsat():
            box["cpsat"] = cpsat_answer(sv, sv.Solve(m), x)
            if box["cpsat"][0] != "unknown":
                model.terminate()

        def run_gurobi():
            model.optimize()
            box["gurobi"] = gurobi_answer(model)
            # an interrupted solve with no answer of its own decides nothing
            if box["gurobi"][0] == "infeasible" or (
                    box["gurobi"][0] == "feasible" and "cpsat" not in box):
                sv.StopSearch()

        ta = threading.Thread(target=run_cpsat)
        tb = threading.Thread(target=run_gurobi)
        ta.start()
        tb.start()
        ta.join()
        tb.join()
        nodes = int(model.NodeCount)
        for who in ("cpsat", "gurobi"):
            if box.get(who, ("unknown",))[0] in ("feasible", "infeasible"):
                ans, calls = box[who]
                model.dispose()
                return ans, calls, time.time() - t0, nodes, who
        model.dispose()
        return "unknown", None, time.time() - t0, nodes, ""

    model, cb = gurobi_model(inst, r, L, orbits, variant, threads, seed)
    if model is None:
        return "infeasible", None, time.time() - t0, 0, "model"
    model.Params.TimeLimit = max(limit - (time.time() - t0), 0.01)
    if cb is not None:
        model.optimize(cb)
    else:
        model.optimize()
    ans, calls = gurobi_answer(model, relaxation=(variant == "gurobi_early"))
    nodes = int(model.NodeCount)
    model.dispose()
    return ans, calls, time.time() - t0, nodes, "gurobi"


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", required=True, help="instance:horizon")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    p.add_argument("--time-limit", type=float, default=600.0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=os.path.join(REPO, "results_probe", "probe.csv"))
    args = p.parse_args()

    import gurobipy as gp
    gp.setParam("OutputFlag", 0)
    print(f"logical cores: {os.cpu_count()}, threads used: {args.threads}", flush=True)
    fields = ["instance", "r", "variant", "answer", "seconds", "nodes", "decided_by",
              "verified", "n", "m", "threads", "seed", "time_limit", "gurobi", "date"]
    done = set()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        with open(args.out, newline="") as f:
            done = {(row["instance"], row["r"], row["variant"], row["time_limit"],
                     row["seed"]) for row in csv.DictReader(f)}
    else:
        with open(args.out, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    for case in args.cases:
        name, r = case.rsplit(":", 1)
        r = int(r)
        V, E, s = load(name)
        inst = _Instance(V, E, s)
        L, _ = cut_vertex_deadlines(V, E, s)
        orbits = source_neighbor_orbits(V, E, s)
        for variant in args.variants:
            if (name, str(r), variant, str(args.time_limit), str(args.seed)) in done:
                continue
            try:
                ans, calls, secs, nodes, who = probe(inst, r, L, orbits, variant,
                                                     args.time_limit, args.threads,
                                                     args.seed)
            except Exception as ex:
                ans, calls, secs, nodes, who = "error: " + repr(ex)[:120], None, 0, 0, ""
            if ans == "interrupted":                # Ctrl+C: record nothing, stop
                print("  interrupted; nothing recorded for this probe")
                return
            ok = ""
            if calls is not None:
                good, mk, _ = verify_broadcast_schedule(V, E, s, calls)
                ok = bool(good and mk is not None and mk <= r)
            row = {"instance": name, "r": r, "variant": variant, "answer": ans,
                   "seconds": round(secs, 1), "nodes": nodes, "decided_by": who,
                   "verified": ok, "n": len(V), "m": len(E), "threads": args.threads,
                   "seed": args.seed, "time_limit": args.time_limit,
                   "gurobi": ".".join(str(a) for a in gp.gurobi.version()),
                   "date": time.strftime("%Y-%m-%d %H:%M")}
            with open(args.out, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(row)
            print(f"  {name:24s} r={r:3d} {variant:24s} {ans:12s} {secs:8.1f}s "
                  f"nodes={nodes} {who}", flush=True)


if __name__ == "__main__":
    main()
