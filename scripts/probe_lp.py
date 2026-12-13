"""
Probe: the Phase-1 LP at one horizon, with different treatments of the clique
inequalities (13a)/(13b).

  off      no clique inequalities
  auto     static rows within a nonzero budget (the pilot's reference setting)
  all      all static rows
  cutloop  only the violated inequalities, added round by round until none is
           violated (same answer as "all" when it converges)

  python scripts/probe_lp.py --cases WS_1000_6_b10_s1:11 SW-1000-6-0d3-trial2:11
                             --time-limit 300 --threads 8

Writes results_probe/probe_lp.csv (resumable).
"""

import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from mbt import graphs                                              # noqa: E402
from mbt.bottomup_rev import Config, _Run                           # noqa: E402
from mbt.deadlines import cut_vertex_deadlines                      # noqa: E402

SETS = ("literature", "revision", "interconnect", "hard", "rgg",
        "literature_large", "revision_large")
VARIANTS = ("off", "auto", "all", "cutloop")


def load(name):
    for sset in SETS:
        path = os.path.join(REPO, "instances", sset, name + ".txt")
        if os.path.exists(path):
            V, E = graphs.load_edge_list(path)
            with open(os.path.join(REPO, "instances", sset, name + ".src")) as f:
                return V, E, int(f.read().strip())
    raise FileNotFoundError(name)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="+", required=True, help="instance:horizon")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    p.add_argument("--time-limit", type=float, default=300.0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--deadlines", default="cut", choices=["cut", "none"])
    p.add_argument("--rounds", type=int, default=None, help="cutloop: round cap")
    p.add_argument("--batch", type=int, default=None, help="cutloop: cuts per round")
    p.add_argument("--tag", default="", help="label stored with the variant name")
    p.add_argument("--out", default=os.path.join(REPO, "results_probe", "probe_lp.csv"))
    args = p.parse_args()

    import gurobipy as gp
    gp.setParam("OutputFlag", 0)
    fields = ["instance", "r", "variant", "deadlines", "answer", "seconds",
              "static_rows", "cuts", "rounds", "incomplete", "n", "m", "threads",
              "time_limit", "gurobi", "date"]
    done = set()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        with open(args.out, newline="") as f:
            done = {(row["instance"], row["r"], row["variant"], row["deadlines"],
                     row["time_limit"]) for row in csv.DictReader(f)}
    else:
        with open(args.out, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    for case in args.cases:
        name, r = case.rsplit(":", 1)
        r = int(r)
        V, E, s = load(name)
        L = cut_vertex_deadlines(V, E, s)[0] if args.deadlines == "cut" else {}
        for variant in args.variants:
            label = variant + args.tag
            if (name, str(r), label, args.deadlines, str(args.time_limit)) in done:
                continue
            cfg = Config(lp_cliques=variant, deadlines=args.deadlines,
                         time_limit=args.time_limit, lp_time=args.time_limit,
                         threads=args.threads)
            if args.rounds is not None:
                cfg.lp_cut_rounds = args.rounds
            if args.batch is not None:
                cfg.lp_cut_batch = args.batch
            run = _Run(V, E, s, cfg)
            run.L = L
            t0 = time.time()
            try:
                ans = run.lp(r)
            except Exception as ex:
                ans = "error: " + repr(ex)[:100]
            secs = time.time() - t0
            st = run.st
            row = {"instance": name, "r": r, "variant": label,
                   "deadlines": args.deadlines, "answer": ans,
                   "seconds": round(secs, 1),
                   "static_rows": st["rows_13a"] + st["rows_13b"],
                   "cuts": st["lp_cuts"], "rounds": st["lp_cut_rounds"],
                   "incomplete": st["n_lp_cut_incomplete"], "n": len(V), "m": len(E),
                   "threads": args.threads, "time_limit": args.time_limit,
                   "gurobi": ".".join(str(a) for a in gp.gurobi.version()),
                   "date": time.strftime("%Y-%m-%d %H:%M")}
            with open(args.out, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(row)
            print(f"  {name:24s} r={r:3d} {label:12s} {ans:10s} {secs:7.1f}s  "
                  f"static rows={row['static_rows']} cuts={row['cuts']} "
                  f"rounds={row['rounds']}", flush=True)


if __name__ == "__main__":
    main()
