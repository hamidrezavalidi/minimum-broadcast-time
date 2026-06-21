"""
M_w: a windowed, objective-free FEASIBILITY model for the bottom-up decision
question  "can G be informed within r rounds?"  (single source).

It is Haugland's pruned-arc system specialized to the bottom-up oracle:

  * constraint (8) is an EQUALITY -- every non-source vertex must be informed
    exactly once by round r -- and there is NO objective. The model asks a pure
    feasibility (CSP) question instead of maximizing coverage and stopping at
    n-1; the solver runs it like a satisfiability search.

  * each receiving vertex v is confined to a DEADLINE window  k in [d(v), r-L_v],
    where L_v is a valid lower bound on the rounds still needed to finish the part
    of the graph that depends on v. On a TREE, L_v is the exact broadcast time of
    v's subtree (Slater, O(n)), and then the LP relaxation is threshold-exact:
    r*_LP = tau (paper, Thm tree-exactness), so trees are certified with ZERO
    integer solves. On non-trees we set L_v = 0 (sound: 0 is always a valid lower
    bound), recovering the plain distance-windowed feasibility model.

Soundness.  The arc set is Haugland's full pruned set, so every broadcast of
length <= r maps to a feasible integral point; hence infeasibility of the model
(LP or integer) at r certifies tau > r. The deadline windows are valid
inequalities (Lemma: any length-<=r broadcast informs v by round r-L_v), so they
never cut off a feasible broadcast.

Requires Gurobi.
"""

import time

import gurobipy as gp
from gurobipy import GRB

from .graphs import adjacency, bfs_distance
from .haugland import build_arc_set, compute_deltas
from .bottomup_cpsat import comb_lb, best_ub, Result


def subtree_deadlines(V, E, s):
    """If (V,E) is a tree (connected, m = n-1), return {v: L_v} with L_v = the
    broadcast time of the subtree rooted at v under Slater's recursion (O(n)).
    Otherwise return None (no deadlines; the model uses plain distance windows)."""
    if len(E) != len(V) - 1:
        return None
    from collections import deque
    N = adjacency(V, E)
    parent = {s: None}; order = [s]; q = deque([s])
    while q:
        u = q.popleft()
        for w in N[u]:
            if w not in parent:
                parent[w] = u; order.append(w); q.append(w)
    if len(order) != len(V):
        return None                       # disconnected -> treat as non-tree
    children = {v: [] for v in V}
    for v in order:
        if parent[v] is not None:
            children[parent[v]].append(v)
    L = {}
    for v in reversed(order):             # post-order
        cs = sorted((L[c] for c in children[v]), reverse=True)
        b = 0
        for i, cb in enumerate(cs, start=1):
            b = max(b, i + cb)
        L[v] = b
    return L


def build_mw(V, E, s, r, integer=True, arcs=None, deadlines=None, silent=True,
             use_symmetry=True):
    """Build M_w at horizon r. Returns (model, x), or (None, None) when some
    non-source vertex has an empty admissible window (structurally infeasible).

    When ``use_symmetry`` and the model is integer and no deadlines are in force
    (i.e. general, non-tree graphs), static neighbor-ordering inequalities are added
    (mbt.symmetry). They are feasibility-preserving here -- if a broadcast of length
    <= r exists, one informing symmetric source-neighbors in order also exists -- and
    they are essential on highly symmetric instances (e.g. the Cayley star S_6)."""
    N = adjacency(V, E)
    A = build_arc_set(V, E, s) if arcs is None else list(arcs)
    delta, du = compute_deltas(V, E, s, A)

    def hi(v):                            # window upper bound (deadline) for receiver v
        if deadlines is not None and v in deadlines:
            return r - deadlines[v]
        return r

    # structural infeasibility: a non-source vertex with no admissible incoming arc
    has_in = {v: False for v in V}
    for (u, v) in A:
        if delta[(u, v)] <= hi(v):
            has_in[v] = True
    for v in V:
        if v != s and not has_in[v]:
            return None, None

    model = gp.Model("mbt_mw")
    if silent:
        model.Params.OutputFlag = 0
    vt = GRB.BINARY if integer else GRB.CONTINUOUS

    # ---- variables x[u,v,k] for (u,v) in A, k in [delta_{u,v}, hi(v)] ----
    x = {}
    for (u, v) in A:
        for k in range(delta[(u, v)], hi(v) + 1):
            x[u, v, k] = model.addVar(vtype=vt, lb=0.0, ub=1.0,
                                      name=f"x[{u},{v},{k}]")
    model.update()
    model.setObjective(0.0, GRB.MINIMIZE)          # feasibility: no objective

    # ---- (8') each non-source informed EXACTLY once ----
    for u in V:
        if u == s:
            continue
        expr = gp.LinExpr()
        for v in N[u]:
            if (v, u) in delta:
                for k in range(delta[(v, u)], hi(u) + 1):
                    if (v, u, k) in x:
                        expr += x[v, u, k]
        model.addConstr(expr == 1, name=f"recv_once[{u}]")

    # ---- (9) source round-1 matching ----
    expr = gp.LinExpr()
    for v in N[s]:
        if (s, v, 1) in x:
            expr += x[s, v, 1]
    if expr.size() > 0:
        model.addConstr(expr <= 1, name="src_round1")

    # ---- (10) source calls non-increasing ----
    for k in range(2, r + 1):
        lhs = gp.LinExpr(); rhs = gp.LinExpr()
        for v in N[s]:
            if (s, v, k) in x:
                lhs += x[s, v, k]
            if (s, v, k - 1) in x:
                rhs += x[s, v, k - 1]
        if lhs.size() > 0 or rhs.size() > 0:
            model.addConstr(lhs <= rhs, name=f"src_nonidle[{k}]")

    # ---- (11) causality for non-source u: u calls at k only if informed by k-1 ----
    for u in V:
        if u == s:
            continue
        for k in range(du[u] + 1, r + 1):
            lhs = gp.LinExpr(); rhs = gp.LinExpr()
            for v in N[u]:
                if (u, v, k) in x:
                    lhs += x[u, v, k]
                if (v, u, k - 1) in x:
                    rhs += x[v, u, k - 1]
                if (u, v, k - 1) in x:
                    rhs += x[u, v, k - 1]
            if lhs.size() > 0 or rhs.size() > 0:
                model.addConstr(lhs <= rhs, name=f"causal[{u},{k}]")

    # ---- attach data for the clique-cut callback and symmetry (integer only) ----
    if integer:
        model._x = x
        model._var_key = {var: key for key, var in x.items()}
        model._V = list(V); model._E = list(E); model._source = s
        model._A = A; model._delta = delta; model._du = du; model._r = r
        model._N = {v: tuple(sorted(N[v])) for v in V}
        # static neighbor-ordering symmetry-breaking on general graphs only (the
        # full distance window holds there, so every referenced key exists; on trees
        # the windows are clipped and these instances are settled by the LP oracle).
        if use_symmetry and deadlines is None:
            try:
                from .symmetry import add_symmetry_breaking
                add_symmetry_breaking(model)
            except Exception:
                pass

    model.update()
    return model, x


def mw_var_count(A, delta, r, deadlines=None):
    """Number of M_w variables at horizon r (deadline windows applied)."""
    t = 0
    for (u, v) in A:
        hi = r - deadlines[v] if (deadlines is not None and v in deadlines) else r
        t += max(0, hi - delta[(u, v)] + 1)
    return t


def haugland_var_count(A, delta, r):
    """Number of variables in Haugland's full coverage model at horizon r."""
    return sum(max(0, r - delta[(u, v)] + 1) for (u, v) in A)


def _lp_feasible(V, E, s, r, deadlines=None, time_limit=30.0, arcs=None):
    """LP-relaxation feasibility of M_w at r: 'feasible' | 'infeasible' | 'unknown'."""
    model, _ = build_mw(V, E, s, r, integer=False, arcs=arcs, deadlines=deadlines)
    if model is None:
        return "infeasible"
    model.Params.TimeLimit = time_limit
    model.optimize()
    st = model.Status
    if st == GRB.OPTIMAL:
        return "feasible"
    if st in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
        return "infeasible"
    return "unknown"


def _feasible(V, E, s, r, deadlines=None, time_limit=60.0, threads=None, arcs=None,
              use_cuts=True):
    """Integer feasibility of M_w at r: 'feasible' | 'infeasible' | 'unknown'."""
    model, _ = build_mw(V, E, s, r, integer=True, arcs=arcs, deadlines=deadlines)
    if model is None:
        return "infeasible"
    model.Params.TimeLimit = time_limit
    # Aggressive built-in symmetry handling. Our static neighbor-ordering cuts only
    # fire on twin-detectable orbits; highly symmetric instances whose automorphisms
    # are not twins (e.g. the Cayley star S_6) need Gurobi's own detection. This is a
    # no-op on asymmetric graphs (e.g. RGG), so it does not regress the dense solves.
    model.Params.Symmetry = 2
    if threads:
        model.Params.Threads = threads
    if use_cuts:
        # Separate Haugland's (13a)/(13b) clique facets dynamically -- the same cuts
        # the original coverage solver uses, valid for the broadcast polytope and
        # hence for M_w. Essential for an apples-to-apples comparison on dense graphs.
        from .callbacks import FacetSeparator
        model.Params.PreCrush = 1
        model.optimize(FacetSeparator(separate_13a=True, separate_13b=True))
    else:
        model.optimize()
    st = model.Status
    if st == GRB.OPTIMAL:                       # found an all-informed schedule
        return "feasible"
    if st in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
        return "infeasible"
    return "unknown"


def forward_arcs(V, E, s):
    """Shortest-path (BFS-layer-advancing) arcs: (u,v) with d(s,u) = d(s,v)-1.
    A ~2-4x smaller arc set that preserves tau on dense graphs (it can lose on
    complete-bipartite). Sound for a FEASIBILITY find: a 'feasible' result on this
    set is a real schedule; an 'infeasible' result must be confirmed on the full
    arc set (solve_mw does)."""
    d = bfs_distance(V, E, s)
    return [(u, v) for (u, v) in build_arc_set(V, E, s) if d[u] == d[v] - 1]


def indegree_cap_arcs(V, E, s, k, arcs=None):
    """For each vertex keep only its ``k`` incoming arcs from the neighbours closest
    to the source (smallest BFS distance, ties by index). Bounds the in-degree to
    ``k``, shrinking the dense model ~(avg-degree / k)x.

    SOUND as a FINDER restriction only: the capped arc set is a subset of the full
    pruned set, so any schedule found on it is valid for G ('feasible' is a
    certificate); 'infeasible' on the capped set is NOT a certificate and must be
    confirmed on the full arc set (solve_mw does this fallback)."""
    d = bfs_distance(V, E, s)
    A = build_arc_set(V, E, s) if arcs is None else list(arcs)
    by_v = {}
    for (u, v) in A:
        by_v.setdefault(v, []).append(u)
    capped = []
    for v, us in by_v.items():
        for u in sorted(us, key=lambda w: (d[w], w))[:k]:
            capped.append((u, v))
    return capped


def _feasible_cpsat(V, E, s, r, deadlines=None, time_limit=60.0, workers=None,
                    hint=None, arcs=None, doubling=True, use_symmetry=True,
                    linearization=2):
    """Best-practice CP-SAT feasibility finder for M_w (objective-free).

    Model: native AddExactlyOne (each vertex informed once) / AddAtMostOne (one call
    per caller per round), informed-by-round channeling, the redundant doubling
    cardinality cut (#new at round k <= #informed by k-1), and feasibility-preserving
    neighbor-ordering symmetry-breaking. An optional greedy schedule is supplied as a
    solution hint.

    Solver (CP-SAT best practices): the portfolio + LNS search (we deliberately do
    NOT pin a fixed branching order, which would disable them), all available cores,
    and linearization_level=2 so CP-SAT builds an LP relaxation -- its analogue of the
    MIP relaxation Gurobi leans on for dense graphs. Returns
    'feasible' | 'infeasible' | 'unknown'.

    SOUNDNESS: pass the FULL arc set (the default). Both 'feasible' and 'infeasible'
    are then certificates. Do NOT pass the forward (shortest-path) arc set -- it is
    LOSSY (can be infeasible at the true tau on RGG and complete-bipartite graphs)."""
    import os as _os
    from ortools.sat.python import cp_model
    from .graphs import adjacency
    N = adjacency(V, E)
    d = bfs_distance(V, E, s)
    A = build_arc_set(V, E, s) if arcs is None else list(arcs)
    delta = {(u, v): int(d[u]) + 1 for (u, v) in A}

    def hi(v):
        return r - deadlines[v] if (deadlines is not None and v in deadlines) else r

    m = cp_model.CpModel()
    x = {}
    for (u, v) in A:
        for k in range(delta[(u, v)], hi(v) + 1):
            x[(u, v, k)] = m.NewBoolVar(f"x{u}_{v}_{k}")
    inf = {}
    for v in V:
        for k in range(0, r + 1):
            inf[(v, k)] = m.NewConstant(1) if v == s else m.NewBoolVar(f"i{v}_{k}")
    inc_at = {}
    for (u, v, k) in x:
        inc_at.setdefault(v, {}).setdefault(k, []).append(x[(u, v, k)])
    nonsrc = [v for v in V if v != s]
    for v in nonsrc:
        allinc = [xx for kk in inc_at.get(v, {}) for xx in inc_at[v][kk]]
        if allinc:
            m.AddExactlyOne(allinc)                # informed exactly once
        else:
            m.Add(inf[(v, r)] == 0)                # unreachable by r -> forces infeasible
        for k in range(0, r + 1):                  # channel inf = running sum of arrivals
            new = inc_at.get(v, {}).get(k, [])
            prev = inf[(v, k - 1)] if k - 1 >= 0 else 0
            m.Add(inf[(v, k)] == prev + sum(new)) if new else m.Add(inf[(v, k)] == prev)
    out = {}
    for (u, v, k) in x:
        out.setdefault((u, k), []).append(x[(u, v, k)])
    for (u, k), lst in out.items():
        m.AddAtMostOne(lst)                        # caller places <=1 call per round
        if u != s:
            for xx in lst:
                if k - 1 >= 0:
                    m.AddImplication(xx, inf[(u, k - 1)])   # caller informed first
                else:
                    m.Add(xx == 0)
    m.Add(sum(inf[(v, r)] for v in nonsrc) == len(nonsrc))   # ALL informed by r
    if doubling:
        for k in range(1, r + 1):
            new_k = [xx for v in nonsrc for xx in inc_at.get(v, {}).get(k, [])]
            if new_k:
                m.Add(sum(new_k) <= sum(inf[(v, k - 1)] for v in nonsrc) + 1)
    if use_symmetry and deadlines is None:
        # feasibility-preserving neighbor-ordering inequalities (validated); only on
        # general graphs, where the full distance window holds so every key exists.
        try:
            from .symmetry import source_neighbor_orbits, symmetry_index
            orbits = source_neighbor_orbits(V, E, s)
            Ntup = {v: tuple(sorted(N[v])) for v in V}
            for (a, b, k, ak, bk) in symmetry_index(r, Ntup, set(A), delta, orbits):
                ak = [key for key in ak if key in x]
                bk = [key for key in bk if key in x]
                if ak or bk:
                    m.Add(sum(x[key] for key in ak) >= sum(x[key] for key in bk))
        except Exception:
            pass
    if hint:
        for (u, v, k) in hint:
            if (u, v, k) in x:
                m.AddHint(x[(u, v, k)], 1)
    sv = cp_model.CpSolver()
    p = sv.parameters
    p.max_time_in_seconds = time_limit
    p.num_search_workers = workers or (_os.cpu_count() or 8)
    p.linearization_level = linearization        # LP relaxation inside CP-SAT (dense)
    st = sv.Solve(m)
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "feasible"
    if st == cp_model.INFEASIBLE:
        return "infeasible"
    return "unknown"


def solve_mw(V, E, s, lb=None, ub=None, time_per_round=60.0, lp_time=30.0,
             threads=None, verbose=False, finder="gurobi", workers=8,
             cap_indegree=None, cap_time=120.0):
    """Bottom-up solve using M_w. Phase 1 finds r* = min{r>=lb : M_w-LP feasible}
    by galloping; on TREES the LP is threshold-exact (r* = tau, certified with no
    integer solve). On non-trees, Phase 2 runs the integer feasibility from r*.
    Returns a Result with lp_threshold/n_lp/n_feas attached (see bottomup_cpsat).

    With ``verbose=True`` each bottom-up iteration prints the M_w variable count at
    that horizon next to Haugland's full coverage-model count for comparison."""
    t0 = time.time()
    n = len(V)
    if lb is None:
        lb = comb_lb(V, E, s)
    if ub is None:
        ub, _ = best_ub(V, E, s)
    deadlines = subtree_deadlines(V, E, s)         # tree -> exact L_v, else None
    is_tree_inst = deadlines is not None

    # arc set + deltas computed ONCE and reused across all per-horizon builds
    A = build_arc_set(V, E, s)
    delta, _du = compute_deltas(V, E, s, A)

    # CP-SAT finder: greedy schedule as a solution hint. We use the FULL arc set
    # (not forward/shortest-path arcs -- those are lossy: infeasible at the true tau
    # on RGG/bipartite, which would force an expensive re-solve). On the full arc set
    # the CP-SAT result is a certificate, so no fallback is needed.
    hint = None
    if finder == "cpsat":
        _ub2, hint = best_ub(V, E, s)

    # In-degree-capped arc set for the Gurobi finder: a much smaller model that, when
    # feasible, certifies tau on the full graph (capped arcs are a subset). When the
    # capped model is NOT feasible we re-solve on the full arc set, so the result is
    # always sound. Best case (the capped set holds an optimal schedule, common on
    # dense RGG where informers are close to the source) the small model solves fast.
    capA = (indegree_cap_arcs(V, E, s, cap_indegree, arcs=A)
            if (finder == "gurobi" and cap_indegree) else None)
    if verbose and capA is not None:
        print(f"  [M_w] in-degree cap k={cap_indegree}: |A_cap|={len(capA)} "
              f"of |A|={len(A)} ({len(capA)/max(len(A),1):.0%})", flush=True)

    def F(rr):
        if finder == "cpsat":
            return _feasible_cpsat(V, E, s, rr, deadlines, time_per_round, workers,
                                   hint=hint, arcs=A)
        if capA is not None:
            st = _feasible(V, E, s, rr, deadlines, min(cap_time, time_per_round),
                           threads, arcs=capA)
            if st == "feasible":                     # sound: capped schedule is valid for G
                return "feasible"
            # capped infeasible/undecided is NOT a certificate -> confirm on full arcs
            return _feasible(V, E, s, rr, deadlines, time_per_round, threads, arcs=A)
        return _feasible(V, E, s, rr, deadlines, time_per_round, threads, arcs=A)
    if verbose:
        print(f"  [M_w] {'tree' if is_tree_inst else 'general'} instance, "
              f"|A|={len(A)}, lb={lb}, ub={ub}", flush=True)

    n_lp = 0
    _cache = {}
    var_log = []          # (phase, r, M_w vars, Haugland-full vars) per iteration

    def _report(tag, rr):
        mwv = mw_var_count(A, delta, rr, deadlines)
        hgv = haugland_var_count(A, delta, rr)
        var_log.append((tag, rr, mwv, hgv))
        if verbose:
            ratio = (mwv / hgv) if hgv else 1.0
            print(f"    [{tag} r={rr}] M_w vars={mwv}  Haugland-full vars={hgv}  "
                  f"({ratio:.2f}x)", flush=True)

    def _finish(res):
        """Attach variable-count statistics (and finder/tree flags) to the Result."""
        if var_log:
            res.mw_var_peak = max(v[2] for v in var_log)
            res.haug_var_peak = max(v[3] for v in var_log)
            res.mw_var_total = sum(v[2] for v in var_log)
            res.haug_var_total = sum(v[3] for v in var_log)
            res.var_detail = ";".join(f"{t}{r}:mw{mwv}/h{hgv}"
                                      for (t, r, mwv, hgv) in var_log)
        else:
            res.mw_var_peak = res.haug_var_peak = 0
            res.mw_var_total = res.haug_var_total = 0
            res.var_detail = ""
        res.is_tree = is_tree_inst
        res.finder = finder
        return res

    def lp_ok(rr):
        nonlocal n_lp
        if rr not in _cache:
            n_lp += 1
            _report("LP", rr)
            _cache[rr] = (_lp_feasible(V, E, s, rr, deadlines, lp_time, arcs=A)
                          != "infeasible")
        return _cache[rr]

    # ---- Phase 1: gallop + binary search for r* (LP feasibility is monotone in r) ----
    if lp_ok(lb):
        r_star = lb
    else:
        prev, hi, step = lb, ub, 1
        while True:
            r = lb + step
            if r >= ub:
                hi = ub; break
            if lp_ok(r):
                hi = r; break
            prev = r; step *= 2
        lo, r_star = prev + 1, hi
        while lo <= hi:
            mid = (lo + hi) // 2
            if lp_ok(mid):
                r_star = mid; hi = mid - 1
            else:
                lo = mid + 1

    # ---- Trees: LP is threshold-exact => r* = tau, ZERO integer solves ----
    if is_tree_inst:
        res = Result(r_star, lb, (r_star, r_star), "optimal", True, n_lp,
                     time.time() - t0)
        res.lp_threshold = r_star; res.n_lp = n_lp; res.n_feas = 0
        return _finish(res)

    # ---- Phase 2: integer feasibility from r* (general graphs) ----
    n_feas = 0
    lb_proven = r_star
    for rr in range(r_star, ub):
        n_feas += 1
        _report("IP", rr)
        st = F(rr)
        if st == "feasible":
            res = Result(rr, lb, (rr, rr), "optimal", True, n_lp + n_feas,
                         time.time() - t0)
            res.lp_threshold = r_star; res.n_lp = n_lp; res.n_feas = n_feas
            return _finish(res)
        if st == "infeasible":
            lb_proven = rr + 1
            continue
        res = Result(None, lb, (lb_proven, ub), "timelimit", False,
                     n_lp + n_feas, time.time() - t0)
        res.lp_threshold = r_star; res.n_lp = n_lp; res.n_feas = n_feas
        return _finish(res)

    res = Result(ub, lb, (ub, ub), "optimal", True, n_lp + n_feas,
                 time.time() - t0)
    res.lp_threshold = r_star; res.n_lp = n_lp; res.n_feas = n_feas
    return _finish(res)
