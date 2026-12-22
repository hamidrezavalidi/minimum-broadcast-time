"""
Configurable bottom-up solver used for all experiments.

One function, ``solve(V, E, s, cfg)``, runs the two-phase bottom-up method and
returns a flat dict of results (one CSV row). Every design choice is a field of
``Config`` so that each component can be switched off on its own:

  deadlines        cut   deadlines L_v from cut vertices (mbt.deadlines); zero on
                         2-connected graphs, Slater's values on trees
                   tree  deadlines on trees only (the submitted version)
                   none  no deadlines (plain release windows)
  model            feasibility  receive equality, no objective
                   coverage     receive inequality, maximize the number informed,
                                stop as soon as n-1 is reached or excluded
  lp_phase         Phase 1: LP infeasibility oracle that raises the lower bound
  lp_search        gallop | linear          (how Phase 1 scans horizons)
  lp_cliques       off | 13a | auto | all | cutloop
                   static clique rows in the Phase-1 LP (auto adds (13a), then
                   (13b), while the rows fit lp_clique_nnz), or cutloop: only the
                   violated clique inequalities are added, for at most
                   lp_cut_rounds rounds. The LP is infeasible in the first rounds
                   or, typically, not at all, so a small cap loses little; a
                   horizon that is not refuted is simply passed on to Phase 2
  ip_search        bottomup | binary        (how Phase 2 scans horizons)
  ip_cuts          use the clique inequalities (13a)/(13b) in branch-and-cut
  ip_cut_mode      usercut   all clique rows as user-cut constraints (Gurobi pulls
                             in the violated ones); falls back to "fast" when the
                             rows exceed ip_usercut_nnz nonzeros
                   fast      callback with the array-based separator
                             (mbt.cliquesep), which also enforces the time limit
                   callback  the original Python callback (mbt.callbacks)
  branch_priority  branch on the calls of early rounds first
  mip_focus        Gurobi MIPFocus
  cap_k            capped finder stage (None = off): on dense graphs, where
                   keeping the cap_k in-arcs of every vertex that come from the
                   neighbors closest to the source leaves at most cap_ratio of
                   the arcs, branch-and-cut first looks for a schedule on this
                   smaller arc set for at most cap_time seconds. A schedule found
                   there is valid; anything else is ignored and the horizon goes
                   to the oracle on the full arc set.
  gurobi_symmetry  Gurobi ``Symmetry`` parameter (-1 default, 2 aggressive)
  static_symmetry  ordering rows for twin source-neighbors (mbt.symmetry)
  precedence       static lifted first-call precedence rows (LP and integer)
  start_bound      comb | lit | lit+dom | lit+dom+jdd
                   comb = max(ecc, log, d+), lit = comb and IHT, dom = cut-vertex
                   bound, jdd = degree-distance LP bound
  ub               greedy (best of BFS-tree schedule and multistart greedy) | tree
                   | forest (adaptive forest heuristic with tree local search,
                   mbt.ub)
  finder           gurobi | cpsat | portfolio   (engine for the integer
                   feasibility question; portfolio runs CP-SAT and branch-and-cut
                   side by side and takes the first definite answer)
  ub_probe_time    when a horizon r cannot be decided and the upper bound exceeds
                   r + 1, this many seconds are kept to look for a schedule of
                   length r + 1 with CP-SAT

No warm start or solution hint is ever passed to a solver.

Correctness. A horizon is discarded only on a certificate: an infeasible LP
relaxation, or an infeasible integer model on the FULL arc set. A time-limited or
otherwise undecided solve never discards a horizon. Every schedule returned is
checked by ``mbt.heuristics_lit.verify_broadcast_schedule``.
"""

import time
from dataclasses import dataclass, asdict
from typing import Optional

import gurobipy as gp
from gurobipy import GRB

from .graphs import adjacency, bfs_distance
from .haugland import build_arc_set
from .bounds import eccentricity_bound, log_bound, ihtv_bound, d_plus_bound
from .deadlines import cut_vertex_deadlines
from .heuristics_lit import verify_broadcast_schedule, spt, ours_ub


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass
class Config:
    deadlines: str = "cut"
    model: str = "feasibility"
    lp_phase: bool = True
    lp_search: str = "gallop"
    lp_cliques: str = "off"
    lp_clique_nnz: int = 2_000_000
    lp_cut_rounds: int = 3            # cutloop: cap on the number of rounds
    lp_cut_batch: int = 2000          # cutloop: cap on the cuts added per round
    ip_search: str = "bottomup"
    ip_cuts: bool = True
    ip_cut_mode: str = "usercut"      # usercut | fast | callback
    ip_usercut_nnz: int = 5_000_000   # usercut: budget for the static clique rows
    branch_priority: bool = True      # branch on early rounds first
    mip_focus: int = 0                # Gurobi MIPFocus (0 = default, 3 = bound)
    cap_k: Optional[int] = 8          # in-degree cap for the capped finder stage
    cap_ratio: float = 0.5            # ... used only if it keeps at most this share
    cap_time: float = 120.0           #     of the arcs, and for at most this long
    gurobi_symmetry: int = 2
    static_symmetry: bool = True
    precedence: bool = False
    start_bound: str = "lit+dom"
    ub: str = "forest"
    ub_probe_time: float = 60.0       # reserve for tightening the upper bound
    finder: str = "portfolio"
    time_limit: float = 3600.0        # total wall-clock budget for one instance
    lp_time: float = 120.0            # cap on a single LP solve
    threads: int = 0                  # 0 = all logical cores
    seed: int = 0
    workers: int = 8                  # CP-SAT workers when finder = cpsat

    def check(self):
        assert self.deadlines in ("cut", "tree", "none")
        assert self.model in ("feasibility", "coverage")
        assert self.lp_search in ("gallop", "linear")
        assert self.lp_cliques in ("off", "13a", "auto", "all", "cutloop")
        assert self.ip_search in ("bottomup", "binary")
        assert self.ip_cut_mode in ("usercut", "fast", "callback")
        assert self.start_bound in ("comb", "lit", "lit+dom", "lit+dom+jdd")
        assert self.ub in ("greedy", "tree", "forest")
        assert self.finder in ("gurobi", "cpsat", "portfolio")
        return self


def pilot_config():
    """An early configuration: branch-and-cut only, greedy upper bound."""
    return Config(lp_cliques="auto", ip_cut_mode="callback", branch_priority=False,
                  mip_focus=0, cap_k=8, cap_ratio=1.0, ub="greedy", ub_probe_time=0.0,
                  finder="gurobi")


def gurobi_version():
    return ".".join(str(a) for a in gp.gurobi.version())


# --------------------------------------------------------------------------- #
# Deadlines
# --------------------------------------------------------------------------- #

def tree_deadlines(V, E, s):
    """Slater's subtree broadcast times on a tree, as {v: L_v > 0}; {} otherwise."""
    from .bottomup_mw import subtree_deadlines
    L = subtree_deadlines(V, E, s)
    if L is None:
        return {}
    return {v: l for v, l in L.items() if v != s and l > 0}


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #

class _Instance:
    """Graph data computed once and shared by all per-horizon models."""

    def __init__(self, V, E, s):
        self.V = list(V)
        self.E = list(E)
        self.s = s
        self.n = len(self.V)
        N = adjacency(V, E)
        self.N = {v: tuple(sorted(N[v])) for v in self.V}
        d = bfs_distance(V, E, s)
        self.d = {v: int(d[v]) for v in self.V}
        self.A = build_arc_set(V, E, s)
        self.delta = {(u, v): self.d[u] + 1 for (u, v) in self.A}

    def capped(self, k):
        """Keep, for each vertex, its k incoming arcs from the neighbors closest to
        the source (ties by index)."""
        by_v = {}
        for (u, v) in self.A:
            by_v.setdefault(v, []).append(u)
        out = []
        for v, us in by_v.items():
            for u in sorted(us, key=lambda w: (self.d[w], w))[:k]:
                out.append((u, v))
        return out


def _clique_nnz(inst, A, r):
    """Rough nonzero counts of the static (13a) and (13b) families at horizon r."""
    indeg = {}
    outdeg = {}
    for (u, v) in A:
        outdeg[u] = outdeg.get(u, 0) + 1
        indeg[v] = indeg.get(v, 0) + 1
    na = 0
    for u in inst.V:
        K = r - inst.d[u] + 1
        if K > 0:
            na += outdeg.get(u, 0) * K + indeg.get(u, 0) * K * (K + 1) // 2
    nb = 0
    for (u, v) in A:
        K = r - inst.d[u] + 1
        if K > 0:
            nb += (K * (K + 1) // 2) * max(indeg.get(u, 0), 1) + K * K
    return na, nb


def build_model(inst, r, L, cfg, integer, A=None, orbits=None):
    """Build the model at horizon r on arc set A (default: the full pruned set).

    Returns ``(model, info)``; ``model`` is None when some vertex has an empty
    window, which already proves that no broadcast of length r exists (on the full
    arc set). ``info`` counts the static rows that were added.
    """
    V, s, N, d = inst.V, inst.s, inst.N, inst.d
    full = A is None
    A = inst.A if full else A
    delta = inst.delta if full else {a: inst.delta[a] for a in A}
    info = {"vars": 0, "rows_13a": 0, "rows_13b": 0, "rows_sym": 0, "rows_prec": 0}

    def hi(v):
        return r - L.get(v, 0)

    has_in = set()
    for (u, v) in A:
        if delta[(u, v)] <= hi(v):
            has_in.add(v)
    if len(has_in) < inst.n - 1:
        return None, info

    model = gp.Model("mbt")
    model.Params.OutputFlag = 0
    vt = GRB.BINARY if integer else GRB.CONTINUOUS
    x = {}
    inc = {v: {} for v in V}          # inc[v][k] = variables x^k_{.,v}
    out = {v: {} for v in V}          # out[u][k] = variables x^k_{u,.}
    for (u, v) in A:
        for k in range(delta[(u, v)], hi(v) + 1):
            var = model.addVar(vtype=vt, lb=0.0, ub=1.0)
            x[u, v, k] = var
            inc[v].setdefault(k, []).append(var)
            out[u].setdefault(k, []).append(var)
    model.update()
    info["vars"] = len(x)

    coverage = (cfg.model == "coverage")
    if coverage:
        model.setObjective(gp.quicksum(x.values()), GRB.MAXIMIZE)
    else:
        model.setObjective(0.0, GRB.MINIMIZE)

    # each non-source vertex is informed exactly once (at most once: coverage)
    for v in V:
        if v == s:
            continue
        expr = gp.quicksum(var for lst in inc[v].values() for var in lst)
        if coverage:
            model.addConstr(expr <= 1)
        else:
            model.addConstr(expr == 1)
    # the source places at most one call in round 1 and never resumes after idling
    if out[s].get(1):
        model.addConstr(gp.quicksum(out[s][1]) <= 1)
    for k in range(2, r + 1):
        if out[s].get(k):
            model.addConstr(gp.quicksum(out[s][k]) <= gp.quicksum(out[s].get(k - 1, [])))
    # a vertex calls in round k only if it was informed, or called, in round k-1
    for u in V:
        if u == s:
            continue
        for k in range(d[u] + 1, r + 1):
            if out[u].get(k):
                model.addConstr(gp.quicksum(out[u][k]) <=
                                gp.quicksum(inc[u].get(k - 1, [])) +
                                gp.quicksum(out[u].get(k - 1, [])))

    # data used by the clique routines (mbt.facets, mbt.callbacks)
    model._x = x
    model._V = V
    model._E = inst.E
    model._source = s
    model._A = A
    model._delta = delta
    model._du = d
    model._r = r
    model._N = N

    if cfg.precedence:
        from .precedence import precedence_index
        for (a, lhs, rhs) in precedence_index(s, r, N, set(A), delta):
            lhs = [x[key] for key in lhs if key in x]
            rhs = [x[key] for key in rhs if key in x]
            if lhs:
                model.addConstr(gp.quicksum(lhs) <= gp.quicksum(rhs))
                info["rows_prec"] += 1

    if integer:
        model._var_key = {var: key for key, var in x.items()}
        if cfg.static_symmetry and orbits:
            from .symmetry import symmetry_index
            for (a, b, k, ak, bk) in symmetry_index(r, N, set(A), delta, orbits):
                ak = [x[key] for key in ak if key in x]
                bk = [x[key] for key in bk if key in x]
                if ak or bk:
                    model.addConstr(gp.quicksum(ak) >= gp.quicksum(bk))
                    info["rows_sym"] += 1
    elif cfg.lp_cliques not in ("off", "cutloop"):
        from .facets import add_all_13a_static, add_all_13b_static
        na, nb = _clique_nnz(inst, A, r)
        mode = cfg.lp_cliques
        if mode in ("13a", "all") or (mode == "auto" and na <= cfg.lp_clique_nnz):
            info["rows_13a"] = add_all_13a_static(model)
        if mode == "all" or (mode == "auto" and na + nb <= cfg.lp_clique_nnz):
            info["rows_13b"] = add_all_13b_static(model)

    model.update()
    return model, info


# --------------------------------------------------------------------------- #
# CP-SAT finder (same model, no hint)
# --------------------------------------------------------------------------- #

def _cpsat_build(inst, r, L, orbits):
    """CP-SAT model at horizon r on the full arc set: (model, x), or None when a
    window is empty. Same constraints as the integer model, written with exactly-one
    and at-most-one constraints; the at-most-one of a caller in round k is extended
    to the clique (13a)."""
    from ortools.sat.python import cp_model
    V, s, N = inst.V, inst.s, inst.N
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
            return None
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
        late = [z for kk, zs in inc[u].items() if kk >= k for z in zs]
        m.AddAtMostOne(lst + late)
        for z in lst:
            m.AddImplication(z, inf[(u, k - 1)])
        m.Add(sum(lst) <= sum(inc[u].get(k - 1, [])) + sum(out.get((u, k - 1), [])))
    for k in range(1, r + 1):                    # at most doubling per round
        new_k = [z for v in nonsrc for z in inc[v].get(k, [])]
        if new_k:
            m.Add(sum(new_k) <= sum(inf[(v, k - 1)] for v in nonsrc) + 1)
    if orbits:
        from .symmetry import symmetry_index
        for (a, b, k, ak, bk) in symmetry_index(r, N, set(A), delta, orbits):
            ak = [x[key] for key in ak if key in x]
            bk = [x[key] for key in bk if key in x]
            if ak or bk:
                m.Add(sum(ak) >= sum(bk))
    return m, x


def _cpsat_solver(workers, seed, limit):
    from ortools.sat.python import cp_model
    sv = cp_model.CpSolver()
    p = sv.parameters
    p.max_time_in_seconds = max(limit, 0.01)
    p.num_search_workers = max(1, workers)
    p.random_seed = seed
    p.linearization_level = 1
    return sv


def _cpsat_answer(sv, status, x):
    from ortools.sat.python import cp_model
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "feasible", [key for key, var in x.items() if sv.Value(var)]
    if status == cp_model.INFEASIBLE:
        return "infeasible", None
    return "unknown", None


def _cpsat_feasible(inst, r, L, cfg, orbits, time_limit, workers=None):
    """Integer feasibility at horizon r with CP-SAT: (status, calls)."""
    built = _cpsat_build(inst, r, L, orbits if cfg.static_symmetry else None)
    if built is None:
        return "infeasible", None
    m, x = built
    sv = _cpsat_solver(workers or cfg.workers, cfg.seed, time_limit)
    return _cpsat_answer(sv, sv.Solve(m), x)


# --------------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------------- #

class _Run:
    def __init__(self, V, E, s, cfg, log=None):
        self.cfg = cfg.check()
        self.inst = _Instance(V, E, s)
        self.log = log or (lambda msg: None)
        self.t0 = time.time()
        self.L = {}
        self.orbits = None
        self.capA = None
        self.st = dict(n_lp=0, n_lp_unknown=0, n_ip=0, n_ip_infeasible=0,
                       n_ip_capped=0, n_cap_fallback=0, t_lp=0.0, t_ip=0.0,
                       vars_peak=0, nodes=0, cuts=0, rows_13a=0, rows_13b=0,
                       rows_sym=0, rows_prec=0, lp_cuts=0, lp_cut_rounds=0,
                       n_lp_cut_incomplete=0, rows_usercut=0, n_by_cpsat=0,
                       n_by_gurobi=0, n_ub_probe=0)

    # -- time ------------------------------------------------------------- #
    def left(self):
        return self.cfg.time_limit - (time.time() - self.t0)

    def _params(self, model, limit):
        model.Params.TimeLimit = max(limit, 0.01)
        model.Params.Seed = self.cfg.seed
        if self.cfg.threads:
            model.Params.Threads = self.cfg.threads

    # -- Phase 1 oracle ---------------------------------------------------- #
    def lp(self, r):
        """LP relaxation at horizon r: 'feasible' | 'infeasible' | 'unknown'."""
        if self.left() <= 0:
            return "unknown"
        t = time.time()
        self.st["n_lp"] += 1
        model, info = build_model(self.inst, r, self.L, self.cfg, integer=False)
        if model is None:
            res = "infeasible"
        else:
            self.st["rows_13a"] = max(self.st["rows_13a"], info["rows_13a"])
            self.st["rows_13b"] = max(self.st["rows_13b"], info["rows_13b"])
            self.st["rows_prec"] = max(self.st["rows_prec"], info["rows_prec"])
            res = self._lp_solve(model, r)
            model.dispose()
        if res == "unknown":
            self.st["n_lp_unknown"] += 1
        self.st["t_lp"] += time.time() - t
        self.log(f"    LP  r={r}: {res}")
        return res

    def _lp_status(self, model):
        status = model.Status
        if self.cfg.model == "coverage":
            if status == GRB.OPTIMAL:
                return ("feasible" if model.ObjVal >= self.inst.n - 1 - 1e-6
                        else "infeasible")
            return "unknown"
        if status == GRB.OPTIMAL:
            return "feasible"
        if status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            return "infeasible"
        return "unknown"

    def _lp_solve(self, model, r):
        """Solve the LP; with lp_cliques = cutloop, add the violated clique
        inequalities and re-solve until none is violated. An LP that is still
        feasible when the round cap is reached is reported as feasible (the
        horizon is simply not ruled out)."""
        t_end = time.time() + min(self.cfg.lp_time, self.left())
        self._params(model, t_end - time.time())
        model.optimize()
        res = self._lp_status(model)
        if self.cfg.lp_cliques != "cutloop" or res != "feasible":
            return res
        from .cliquesep import CliqueSeparator
        keys = list(model._x.keys())
        variables = [model._x[k] for k in keys]
        sep = CliqueSeparator(self.inst.V, self.inst.s, model._A, self.inst.d, r, keys)
        rounds = cuts = 0
        while True:
            found = sep.separate(model.getAttr("X", variables),
                                 self.cfg.lp_cut_batch, 1e-5)
            if not found:
                break
            if rounds >= self.cfg.lp_cut_rounds or time.time() >= t_end:
                self.st["n_lp_cut_incomplete"] += 1
                break
            for _, cols in found:
                model.addConstr(gp.LinExpr([1.0] * len(cols),
                                           [variables[j] for j in cols]) <= 1)
            cuts += len(found)
            rounds += 1
            model.Params.TimeLimit = max(t_end - time.time(), 0.01)
            model.Params.Method = 1                # dual simplex from the old basis
            model.optimize()
            res = self._lp_status(model)
            if res != "feasible":
                break
        self.st["lp_cuts"] = max(self.st["lp_cuts"], cuts)
        self.st["lp_cut_rounds"] = max(self.st["lp_cut_rounds"], rounds)
        return res

    # -- Phase 2 oracle ---------------------------------------------------- #
    def _gurobi_build(self, r, A, threads, deadline, finder=False):
        """Integer model with the configured cut handling: (model, callback), or
        (None, None) when a window is empty. With ``finder`` (the capped stage) the
        prover settings are left out: default MIPFocus, no branching priority, and
        the clique inequalities are separated instead of added as rows."""
        cfg = self.cfg
        n = self.inst.n
        model, info = build_model(self.inst, r, self.L, cfg, integer=True,
                                  A=A, orbits=self.orbits)
        if model is None:
            return None, None
        self.st["vars_peak"] = max(self.st["vars_peak"], info["vars"])
        self.st["rows_sym"] = max(self.st["rows_sym"], info["rows_sym"])
        model.Params.Seed = cfg.seed
        if threads:
            model.Params.Threads = threads
        model.Params.Symmetry = cfg.gurobi_symmetry
        if cfg.mip_focus and not finder:
            model.Params.MIPFocus = cfg.mip_focus
        if cfg.model == "coverage":
            model.Params.BestObjStop = n - 1.5       # a full broadcast was found
            model.Params.BestBdStop = n - 1.5        # a full broadcast is excluded
        cb = None
        if cfg.ip_cuts:
            mode = cfg.ip_cut_mode
            if mode == "usercut" and finder:
                mode = "fast"
            if mode == "usercut":
                na, nb = _clique_nnz(self.inst, model._A, r)
                if na + nb <= cfg.ip_usercut_nnz:
                    from .facets import add_all_13a_static, add_all_13b_static
                    before = model.NumConstrs
                    add_all_13a_static(model)
                    add_all_13b_static(model)
                    model.update()
                    rows = model.getConstrs()[before:]
                    for c in rows:
                        c.Lazy = -1               # user cut: used when violated
                    self.st["rows_usercut"] = max(self.st["rows_usercut"], len(rows))
                else:
                    mode = "fast"                 # too many rows: separate instead
            if mode == "fast":
                from .cliquesep import CliqueSeparator, CliqueCallback
                keys = list(model._x.keys())
                variables = [model._x[k] for k in keys]
                sep = CliqueSeparator(self.inst.V, self.inst.s, model._A,
                                      self.inst.d, r, keys)
                cb = CliqueCallback(sep, variables, deadline=deadline)
                model.Params.PreCrush = 1
            elif mode == "callback":
                from .callbacks import FacetSeparator
                cb = FacetSeparator(separate_13a=True, separate_13b=True)
                model.Params.PreCrush = 1
        if cfg.branch_priority and not finder:
            for (u, v, k), var in model._x.items():
                var.BranchPriority = r - k + 1
        model.update()
        return model, cb

    def _gurobi_answer(self, model, cb):
        n = self.inst.n
        self.st["nodes"] += int(model.NodeCount)
        if cb is not None:
            self.st["cuts"] += cb.cuts_added
        status = model.Status
        res, calls = "unknown", None
        if self.cfg.model == "coverage":
            if model.SolCount > 0 and model.ObjVal >= n - 1 - 1e-6:
                res = "feasible"
            elif status == GRB.INFEASIBLE or (
                    status in (GRB.OPTIMAL, GRB.USER_OBJ_LIMIT, GRB.TIME_LIMIT)
                    and model.ObjBound < n - 1 - 1e-6):
                res = "infeasible"
        elif status == GRB.OPTIMAL or (
                status in (GRB.TIME_LIMIT, GRB.INTERRUPTED) and model.SolCount > 0):
            res = "feasible"
        elif status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            res = "infeasible"
        if res == "feasible":
            keys = list(model._x.keys())
            vals = model.getAttr("X", [model._x[k] for k in keys])
            calls = [k for k, val in zip(keys, vals) if val > 0.5]
        return res, calls

    def _ip_gurobi(self, r, A, limit, finder=False):
        deadline = time.time() + limit
        model, cb = self._gurobi_build(r, A, self.cfg.threads, deadline, finder)
        if model is None:
            return "infeasible", None
        model.Params.TimeLimit = max(deadline - time.time(), 0.01)
        if cb is not None:
            model.optimize(cb)
        else:
            model.optimize()
        res, calls = self._gurobi_answer(model, cb)
        model.dispose()
        return res, calls

    def _ip_portfolio(self, r, limit):
        """CP-SAT and branch-and-cut side by side on the full arc set, half of the
        threads each; the first definite answer stops the other one."""
        import os
        import threading
        cfg = self.cfg
        total = cfg.threads or os.cpu_count() or 8
        half = max(1, total // 2)
        deadline = time.time() + limit
        built = _cpsat_build(self.inst, r, self.L,
                             self.orbits if cfg.static_symmetry else None)
        if built is None:
            return "infeasible", None
        cpm, cpx = built
        model, cb = self._gurobi_build(r, None, half, deadline)
        if model is None:
            return "infeasible", None
        left = deadline - time.time()
        if left <= 0:
            model.dispose()
            return "unknown", None
        sv = _cpsat_solver(max(1, total - half), cfg.seed, left)
        model.Params.TimeLimit = max(left, 0.01)
        stop = threading.Event()
        box = {}

        def guarded(m, where):                    # lets the other thread stop Gurobi
            if stop.is_set():
                m.terminate()
            elif cb is not None:
                cb(m, where)

        def run_cpsat():
            try:
                box["cpsat"] = _cpsat_answer(sv, sv.Solve(cpm), cpx)
            except Exception as ex:               # keep the other engine alive
                box["cpsat"] = ("unknown", None)
                box["cpsat_error"] = repr(ex)

        def run_gurobi():
            try:
                if not stop.is_set():
                    model.optimize(guarded)
                box["gurobi"] = self._gurobi_answer(model, cb)
            except Exception as ex:
                box["gurobi"] = ("unknown", None)
                box["gurobi_error"] = repr(ex)

        ta = threading.Thread(target=run_cpsat)
        tb = threading.Thread(target=run_gurobi)
        ta.start()
        tb.start()
        while ta.is_alive() or tb.is_alive():
            if box.get("cpsat", ("unknown",))[0] != "unknown" and tb.is_alive():
                stop.set()
                model.terminate()
            if box.get("gurobi", ("unknown",))[0] != "unknown" and ta.is_alive():
                sv.StopSearch()
            if time.time() > deadline:            # watchdog: both engines past the limit
                stop.set()
                model.terminate()
                sv.StopSearch()
            time.sleep(0.02)
        a = box.get("cpsat", ("unknown", None))
        g = box.get("gurobi", ("unknown", None))
        model.dispose()
        if {a[0], g[0]} == {"feasible", "infeasible"}:
            raise RuntimeError(f"CP-SAT and Gurobi disagree at horizon {r}")
        if a[0] != "unknown":
            self.st["n_by_cpsat"] += 1
            return a
        if g[0] != "unknown":
            self.st["n_by_gurobi"] += 1
            return g
        return "unknown", None

    def ip(self, r, limit=None):
        """Integer feasibility at horizon r: (status, calls). 'infeasible' is only
        returned for the full arc set."""
        limit = self.left() if limit is None else min(limit, self.left())
        if limit <= 0:
            return "unknown", None
        t = time.time()
        self.st["n_ip"] += 1
        res, calls = "unknown", None
        if self.capA is not None:                 # capped finder stage (dense graphs)
            self.st["n_ip_capped"] += 1
            res, calls = self._ip_gurobi(r, self.capA, min(self.cfg.cap_time, limit),
                                         finder=True)
            self.log(f"    IP  r={r} (capped arcs): {res}")
            if res != "feasible":
                self.st["n_cap_fallback"] += 1
                res, calls = "unknown", None
        rest = limit - (time.time() - t)
        if res != "feasible" and rest > 0:
            if self.cfg.finder == "cpsat":
                res, calls = _cpsat_feasible(self.inst, r, self.L, self.cfg,
                                             self.orbits, rest,
                                             self.cfg.threads or self.cfg.workers)
            elif self.cfg.finder == "portfolio":
                res, calls = self._ip_portfolio(r, rest)
            else:
                res, calls = self._ip_gurobi(r, None, rest)
        if res == "infeasible":
            self.st["n_ip_infeasible"] += 1
        self.st["t_ip"] += time.time() - t
        self.log(f"    IP  r={r}: {res}")
        return res, calls

    def ub_probe(self, r, limit):
        """Look for a schedule of length r with CP-SAT only (used to tighten the
        upper bound when the horizon below r could not be decided)."""
        limit = min(limit, self.left())
        if limit <= 0:
            return "unknown", None
        t = time.time()
        self.st["n_ub_probe"] += 1
        res, calls = _cpsat_feasible(self.inst, r, self.L, self.cfg, self.orbits,
                                     limit, self.cfg.threads or self.cfg.workers)
        self.st["t_ip"] += time.time() - t
        self.log(f"    UB probe r={r}: {res}")
        return res, calls


def lower_bounds(V, E, s):
    """The four literature bounds as a dict."""
    return {"lb_ecc": eccentricity_bound(V, E, s),
            "lb_log": log_bound(V, E, s),
            "lb_dplus": d_plus_bound(V, E, s),
            "lb_iht": ihtv_bound(V, E, s) or 0}


def jdd_bound(V, E, s, start, ub, time_limit=300.0):
    """Smallest k >= start for which the degree-distance LP is feasible (capped at
    ub). An undecided LP stops the scan, so the value returned is always valid."""
    from .jdd import jdd_feasible
    k = start
    while k < ub:
        if jdd_feasible(V, E, s, k, time_limit=time_limit) is False:
            k += 1
        else:
            break
    return k


def solve(V, E, s, cfg=None, log=None):
    """Bottom-up solve. Returns a flat dict (see the module docstring)."""
    cfg = (cfg or Config()).check()
    run = _Run(V, E, s, cfg, log)
    inst, st = run.inst, run.st
    n = inst.n
    res = {"n": n, "m": len(inst.E), "tau": "", "lb": "", "ub": "", "status": "",
           "proven": False, "verified": "", "r_hat": "", "closed_by": ""}

    # ---- bounds ----------------------------------------------------------- #
    t = time.time()
    lbs = lower_bounds(V, E, s)
    comb = max(lbs["lb_ecc"], lbs["lb_log"], lbs["lb_dplus"])
    lb = comb if cfg.start_bound == "comb" else max(comb, lbs["lb_iht"])
    dom = ""
    L_cut = {}
    if cfg.deadlines == "cut" or "dom" in cfg.start_bound:
        L_cut, dom = cut_vertex_deadlines(V, E, s)
        if "dom" in cfg.start_bound:
            lb = max(lb, dom)
    if cfg.deadlines == "cut":
        run.L = L_cut
    elif cfg.deadlines == "tree":
        run.L = tree_deadlines(V, E, s)
    if cfg.ub == "greedy":
        ub, ub_calls = ours_ub(V, E, s)
    elif cfg.ub == "forest":
        from .ub import forest_ub
        ub, ub_calls = forest_ub(V, E, s, lb=lb)
    else:
        ub, ub_calls = spt(V, E, s)
    if ub is None:
        raise ValueError("graph is not connected")
    jdd = ""
    if "jdd" in cfg.start_bound and lb < ub:
        jdd = jdd_bound(V, E, s, lb, ub, time_limit=min(cfg.lp_time, max(run.left(), 1)))
        lb = max(lb, jdd)
    t_bounds = time.time() - t
    res.update(lbs)
    res.update(lb_dom=dom, lb_jdd=jdd, lb_start=lb, ub_start=ub,
               n_deadlines=len(run.L), max_deadline=max(run.L.values(), default=0))
    run.log(f"  bounds: lb={lb} ub={ub} deadlines={len(run.L)}")

    best_calls = ub_calls
    lo, hi = lb, ub                 # tau is in [lo, hi] throughout

    def finish(closed_by):
        proven = (lo == hi)
        ok = ""
        if best_calls is not None:
            good, mk, _ = verify_broadcast_schedule(V, E, s, best_calls)
            ok = bool(good and mk is not None and mk <= hi)
        res.update(tau=(hi if proven else ""), lb=lo, ub=hi, proven=proven,
                   status=("optimal" if proven else "timelimit"), verified=ok,
                   closed_by=(closed_by if proven else ""),
                   t_bounds=round(t_bounds, 3), t_lp=round(st["t_lp"], 3),
                   t_ip=round(st["t_ip"], 3),
                   t_total=round(time.time() - run.t0, 3))
        for key in ("n_lp", "n_lp_unknown", "n_ip", "n_ip_infeasible", "n_ip_capped",
                    "n_cap_fallback", "vars_peak", "nodes", "cuts", "rows_13a",
                    "rows_13b", "rows_sym", "rows_prec", "lp_cuts", "lp_cut_rounds",
                    "n_lp_cut_incomplete", "rows_usercut", "n_by_cpsat",
                    "n_by_gurobi", "n_ub_probe"):
            res[key] = st[key]
        res["cap_active"] = run.capA is not None
        res["n_orbits"] = len(run.orbits or [])
        return res

    if lo >= hi:
        lo = hi
        return finish("bounds")

    # ---- Phase 1: LP oracle ------------------------------------------------ #
    if cfg.lp_phase:
        cache = {}

        def open_(r):               # True unless horizon r is ruled out
            if r not in cache:
                cache[r] = run.lp(r)
            return cache[r] != "infeasible"

        if cfg.lp_search == "linear":
            while lo < hi and not open_(lo):
                lo += 1
        elif not open_(lo):
            base, step, top = lo, 1, hi
            lo += 1
            while True:
                r = base + step
                if r >= hi:
                    break
                if open_(r):
                    top = r
                    break
                lo = r + 1
                step *= 2
            while lo < top:
                mid = (lo + top) // 2
                if open_(mid):
                    top = mid
                else:
                    lo = mid + 1
        res["r_hat"] = lo
        if lo >= hi:
            return finish("lp")

    # ---- Phase 2: integer feasibility --------------------------------------- #
    if cfg.static_symmetry:
        from .symmetry import source_neighbor_orbits
        run.orbits = source_neighbor_orbits(V, E, s)
    if cfg.cap_k:
        capA = inst.capped(cfg.cap_k)
        if len(capA) < len(inst.A) and len(capA) <= cfg.cap_ratio * len(inst.A):
            run.capA = capA

    if cfg.ip_search == "bottomup":
        while lo < hi:
            # keep a reserve to tighten the upper bound if this horizon stalls
            reserve = 0.0
            if cfg.ub_probe_time > 0 and hi > lo + 1:
                reserve = min(cfg.ub_probe_time, 0.2 * max(run.left(), 0.0))
            status, calls = run.ip(lo, run.left() - reserve)
            if status == "feasible":
                hi, best_calls = lo, calls
            elif status == "infeasible":
                lo += 1
            else:
                if reserve > 0:
                    status, calls = run.ub_probe(lo + 1, run.left())
                    if status == "feasible":
                        hi, best_calls = lo + 1, calls
                break
    else:
        while lo < hi:
            mid = (lo + hi) // 2
            status, calls = run.ip(mid)
            if status == "feasible":
                hi, best_calls = mid, calls
            elif status == "infeasible":
                lo = mid + 1
            else:
                break
    return finish("ip")


def lp_threshold(V, E, s, cfg, lb, ub):
    """Smallest r in [lb, ub] that the Phase-1 LP of ``cfg`` does not rule out,
    by a linear scan from lb. Returns (threshold, number of LPs, seconds, exact),
    where exact is False if some LP was left undecided."""
    cfg = cfg.check()
    run = _Run(V, E, s, cfg)
    if cfg.deadlines == "cut":
        run.L, _ = cut_vertex_deadlines(V, E, s)
    elif cfg.deadlines == "tree":
        run.L = tree_deadlines(V, E, s)
    r = lb
    exact = True
    while r < ub:
        status = run.lp(r)
        if status == "infeasible":
            r += 1
            continue
        exact = (status == "feasible")
        break
    return r, run.st["n_lp"], round(time.time() - run.t0, 3), exact


def config_dict(cfg):
    return asdict(cfg)
