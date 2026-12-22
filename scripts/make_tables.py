"""
Print the summary tables from the result files. No solver is needed.

    python scripts/make_tables.py [solved] [components] [bounds] [heuristics] [large]

solved       instances solved and mean times, by instance class
components   effect of single components (relative to the reference runs)
bounds       distance of lower and upper bounds from the optimum
heuristics   our heuristic against published heuristic values
large        graphs with 10,000 vertices

Mean times are shifted geometric means (shift 1 s). Unsolved runs count with the
time limit.
"""

import collections
import csv
import math
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(*path):
    with open(os.path.join(REPO, *path), newline="") as f:
        return list(csv.DictReader(f))


def mean_time(times):
    return math.exp(sum(math.log(t + 1) for t in times) / len(times)) - 1


def seconds(row, limit):
    return min(float(row["t_total"]), limit) if row["proven"] == "True" else limit


CLASSES = (
    ("Interconnection networks",
     r"debruijn|shuffle|cubeconn|hypercube|butterfly|star_|grid|torus"),
    ("Harary and complete bipartite", r"H\d+_|H_\d|Kbip"),
    ("Random regular", r"RR_"),
    ("Small-world, n=100", r"SW-100-"),
    ("Small-world, n=1000", r"SW-1000-"),
    ("Watts-Strogatz", r"WS"),
    ("Geometric, sparse", r"GEO|RGGs"),
    ("Geometric, dense", r"RGG-"),
    ("Synthetic, known optimum", r"BT"),
    ("Graphs with many cut vertices", r""),
)


def class_of(name):
    return next(c for c, pattern in CLASSES if re.match(pattern, name))


def solved():
    ours = {(r["seed"], r["instance"]): r for r in read("results_final", "reference.csv")}
    base = {(r["method"], r["instance"]): r for r in read("results_final", "baselines.csv")}
    names = [i for s, i in ours if s == "0"]
    columns = [("ours", lambda i: ours["0", i]), ("ours, seed 1", lambda i: ours["1", i]),
               ("ours, seed 2", lambda i: ours["2", i]), ("IHT", lambda i: base["iht", i]),
               ("Haugland", lambda i: base["haugland", i]),
               ("de Sousa", lambda i: base["desousa", i])]
    print(f"{'solved / mean time (s)':32s}{'#':>4s}" + "".join(f"{c:>17s}" for c, _ in columns))
    groups = [(c, [i for i in names if class_of(i) == c]) for c, _ in CLASSES]
    groups += [("All", names),
               ("Bounds do not meet", [i for i in names
                                       if ours["0", i]["closed_by"] != "bounds"])]
    for title, group in groups:
        cells = []
        for _, get in columns:
            rows = [get(i) for i in group]
            cells.append(f"{sum(r['proven'] == 'True' for r in rows):8d}"
                         f"{mean_time([seconds(r, 3600.0) for r in rows]):9.1f}")
        print(f"{title:32s}{len(group):4d}" + "".join(cells))


def components(reference="ub_probe_off"):
    """The reference is the variant without the final search for a better upper
    bound. That search never runs on these instances, and the runs were made in the
    same period as those of the other variants."""
    runs = collections.defaultdict(list)
    for r in read("results_final", "ablation.csv"):
        runs[r["config"]].append(r)
    stats = {}
    for config, rows in runs.items():
        times = [seconds(r, 600.0) for r in rows]
        stats[config] = (mean_time(times), sum(times),
                         sum(r["proven"] != "True" for r in rows))
    m0, t0, _ = stats[reference]
    print(f"{'variant':28s}{'mean':>7s}{'total':>7s}{'unsolved':>10s}")
    for config, (m, t, u) in sorted(stats.items(), key=lambda kv: -kv[1][0]):
        print(f"{config:28s}{m / m0:7.2f}{t / t0:7.2f}{u:10d}")


def optima():
    return {r["instance"]: int(r["tau"]) for r in read("results_final", "reference.csv")
            if r["proven"] == "True"}


def bounds():
    tau = optima()
    rows = {r["instance"]: r for r in read("results_final", "bounds.csv")
            if r["instance"] in tau}
    tba = {r["instance"]: r for r in read("results_final", "tba.csv")}
    val = lambda i, k: int(float(rows[i][k]))
    table = (
        ("best published lower bound", lambda i: tau[i] - val(i, "lb_lit")),
        ("cut-vertex bound", lambda i: tau[i] - val(i, "lb_dom")),
        ("LP threshold, no deadlines", lambda i: tau[i] - val(i, "lp_cov")),
        ("LP threshold", lambda i: tau[i] - max(val(i, "lp_win"), val(i, "lb_dom"))),
        ("LP threshold, clique ineq.",
         lambda i: tau[i] - max(val(i, "lp_win_cliques"), val(i, "lb_dom"))),
        ("breadth-first tree", lambda i: val(i, "ub_spt") - tau[i]),
        ("matching heuristic", lambda i: val(i, "ub_mm") - tau[i]),
        ("TBA, one run", lambda i: int(tba[i]["ub_tba"]) - tau[i]),
        ("TBA, 16 runs", lambda i: int(tba[i]["ub_tba16"]) - tau[i]),
        ("our heuristic", lambda i: val(i, "ub_forest") - tau[i]))
    cut = [i for i in rows if int(rows[i]["n_deadlines"]) > 0]
    rest = [i for i in rows if int(rows[i]["n_deadlines"]) == 0]
    groups = (("with cut vertices", cut), ("others", rest), ("all", list(rows)))
    print(f"{'tight / mean / max distance':30s}"
          + "".join(f"{t + f' ({len(g)})':>24s}" for t, g in groups))
    for title, gap in table:
        cells = ""
        for _, g in groups:
            d = [gap(i) for i in g]
            cells += f"{sum(x == 0 for x in d):10d}{sum(d) / len(d):8.2f}{max(d):6d}"
        print(f"{title:30s}{cells}")


def heuristics():
    tau = optima()
    ours = {r["instance"]: int(r["ub_forest"]) for r in read("results_final", "bounds.csv")}
    published = read("results_final", "published_heuristics.csv")
    print(f"{'published method':30s}{'#':>5s}{'better':>8s}{'equal':>7s}{'worse':>7s}"
          f"{'dist. pub.':>12s}{'dist. ours':>12s}{'tight pub.':>12s}{'tight ours':>12s}")
    for method in list(published[0])[1:]:
        v = {r["instance"]: int(r[method]) for r in published if r[method]}
        k = [i for i in v if i in tau]
        print(f"{method:30s}{len(v):5d}{sum(ours[i] < v[i] for i in v):8d}"
              f"{sum(ours[i] == v[i] for i in v):7d}{sum(ours[i] > v[i] for i in v):7d}"
              f"{sum(v[i] - tau[i] for i in k) / len(k):12.2f}"
              f"{sum(ours[i] - tau[i] for i in k) / len(k):12.2f}"
              f"{sum(v[i] == tau[i] for i in k):12d}{sum(ours[i] == tau[i] for i in k):12d}")


def large():
    first = {r["instance"]: r for r in read("results_large", "reference.csv")}
    second = {r["instance"]: r for r in read("results_large", "ablation.csv")}
    print(f"{'instance':24s}{'published':>12s}{'first run':>12s}{'second run':>12s}{'time (s)':>10s}")
    for p in read("instances", "literature_large", "manifest.csv"):
        i = p["name"]
        interval = lambda a, b: f"[{a},{b}]"
        line = (f"{i:24s}{interval(p['pub_lb'], p['pub_ub']):>12s}"
                f"{interval(first[i]['lb'], first[i]['ub']):>12s}")
        if i in second:
            r = second[i]
            line += (f"{r['tau']:>12s}{float(r['t_total']):10.0f}" if r["proven"] == "True"
                     else f"{interval(r['lb'], r['ub']):>12s}{'limit':>10s}")
        print(line)


TABLES = {"solved": solved, "components": components, "bounds": bounds,
          "heuristics": heuristics, "large": large}

if __name__ == "__main__":
    for name in sys.argv[1:] or TABLES:
        print(f"\n== {name}")
        TABLES[name]()
