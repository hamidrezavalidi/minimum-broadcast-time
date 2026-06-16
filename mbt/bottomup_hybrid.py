"""
LP-filtered hybrid bottom-up solver for single-source MBT.

Combines the cheapest available infeasibility *oracle* (the coverage LP
relaxation) with a feasibility *finder* (Gurobi or CP-SAT):

  Phase 1 (LP sweep).  For r = lb, lb+1, ... solve the LP relaxation of
      Haugland's coverage model and read nu_LP(r). Because nu_LP(r) is an upper
      bound on the number of vertices that can be informed by round r, any r with
      nu_LP(r) < n-1 is *proven infeasible* by a single LP solve -- no search.
      Stop at r* = the first horizon the LP cannot rule out. r* is a valid lower
      bound on tau (often tighter than ecc / log2 / d^+; e.g. it certifies 7 for
      the complete bipartite K_{10,30}, which the combinatorial bounds miss).

  Phase 2 (feasibility find).  For r = r*, r*+1, ... solve the *integer*
      feasibility question with the chosen engine until the first feasible
      horizon, which is the optimal tau.

Why this is fast.  The LP sweep disposes of the many low horizons cheaply -- the
exact case (dense / complete-bipartite graphs) where pure SAT/CP search stalls
trying to *prove* infeasibility. The integer feasibility solve is then only
invoked at the threshold (and at most across the formulation's integrality gap
r* .. tau), where a feasible schedule actually has to be exhibited.

Soundness.  A horizon is skipped in Phase 1 only when a *valid upper bound* on
nu_LP(r) (the LP optimum, or its dual bound under a time limit) is below n-1.
In Phase 2 a horizon is skipped only when integer-infeasibility is proven. A
horizon left undecided by the time limit returns proven=False with a bracket.

Requires Gurobi (LP sweep); Phase-2 engine is 'gurobi' (default) or 'cpsat'
(needs ortools).
"""

import time

import gurobipy as gp
from gurobipy import GRB

from .haugland import build_haugland_ip
from .bottomup_cpsat import comb_lb, greedy_ub, best_ub, Result


def _lp_upper_bound(V, E, s, r, lp_time, cuts=False):
    """Return a valid UPPER bound on nu_LP(G,s,r) (LP relaxation coverage).

    OPTIMAL  -> the exact LP optimum.
    TIME_LIMIT -> the dual bound (still a valid upper bound for the maximisation).
    otherwise -> +inf (cannot certify anything).

    With ``cuts=True`` the clique (13a/13b) and first-call precedence inequalities
    are added statically before solving. They are valid for the integer hull, so the
    value remains an upper bound on nu(G,s,r); the tighter relaxation can only LOWER
    it, which can only RAISE the threshold r* = min{r : value = n-1}. This lifts the
    lower bound on the loose (tree/spider) instances and certifies more instances
    with no integer solve.

    NOTE: this single-shot builder is kept for the binary-search solver. The
    bottom-up hybrid uses ``_HorizonLP`` instead, which builds the LP once and reuses
    it across all probed horizons (see below)."""
    model, x, info = build_haugland_ip(V, E, s, r, integer=False, silent=True)
    if cuts:
        _add_static_cuts(model)
    model.Params.TimeLimit = lp_time
    model.optimize()
    if model.Status == GRB.OPTIMAL:
        return model.ObjVal
    try:
        ob = model.ObjBound
        if ob == ob:                                # not NaN
            return ob
    except Exception:
        pass
    return float("inf")


def _add_static_cuts(model):
    """Add the clique (13a/13b) + first-call precedence inequalities statically.
    All are valid for the integer hull, so they tighten any relaxation/feasibility
    model without removing an integer-feasible broadcast at any horizon."""
    try:
        from .facets import add_all_13a_static, add_all_13b_static
        from .precedence import add_all_precedence_static
        add_all_13a_static(model)
        add_all_13b_static(model)
        add_all_precedence_static(model)
    except Exception:
        pass


# ===========================================================================
# Build-once / reuse LP oracle (Phase 1).
#
# Key identity.  Build Haugland's LP relaxation at the *largest* horizon ``ub`` once,
# then evaluate any horizon ``r <= ub`` by fixing every variable x_{u,v}^k with k > r
# to zero (UB := 0). The result is *exactly* the horizon-r LP:
#   * objective: the k>r terms are 0, so the value equals the horizon-r coverage;
#   * (8) recv-once: the k>r terms drop, leaving the horizon-r sum <= 1;
#   * (9) source round 1: untouched (k=1);
#   * (10) source non-idle and (11) causality for k>r: every term is a fixed-0
#     variable, so the row becomes 0 <= (>=0) -- trivially slack, no restriction;
#   * static cuts for k>r: likewise collapse to a weaker copy of the horizon-r row.
# Gurobi presolve removes the fixed-0 variables and slack rows, so a low-horizon
# probe on the big model costs about the same as the freshly built small model --
# while the LP *build* happens once and each probe re-solves warm from the previous
# simplex basis. (The Phase-2 IP is built fresh per horizon instead: building it once
# at ub regressed the hard symmetric instances -- see the Phase-2 note in solve_hybrid
# -- and it does only a handful of solves, so the rebuild cost is negligible.)
# ===========================================================================


class _HorizonLP:
    """Haugland coverage LP built ONCE at horizon ``ub`` and reused for every probe
    by fixing the k>r variables to 0. Re-solves warm from the previous simplex basis
    (a plain LP basis reuse -- not a MIP warm start), so the galloping/binary-search
    sweep over horizons costs one build plus a handful of fast re-optimisations."""

    def __init__(self, V, E, s, ub, lp_time, cuts):
        self.model, self.x, _ = build_haugland_ip(V, E, s, ub, integer=False,
                                                  silent=True)
        if cuts:
            _add_static_cuts(self.model)
        self.model.Params.TimeLimit = lp_time
        self.n1 = len(V) - 1
        self.by_k = {}
        for (u, v, k), var in self.x.items():
            self.by_k.setdefault(k, []).append(var)
        self._cur = None

    def _set_horizon(self, r):
        if self._cur == r:
            return
        for k, vars_ in self.by_k.items():
            b = 1.0 if k <= r else 0.0
            for var in vars_:
                if var.UB != b:
                    var.UB = b
        self._cur = r

    def nu(self, r):
        """Valid UPPER bound on nu_LP(G,s,r): exact optimum (OPTIMAL), dual bound
        (TIME_LIMIT), or +inf otherwise -- identical contract to _lp_upper_bound."""
        self._set_horizon(r)
        self.model.optimize()
        if self.model.Status == GRB.OPTIMAL:
            return self.model.ObjVal
        try:
            ob = self.model.ObjBound
            if ob == ob:
                return ob
        except Exception:
            pass
        return float("inf")


def solve_hybrid(V, E, s, lb=None, ub=None, feas_engine="gurobi",
                 time_per_round=60.0, lp_time=30.0, use_cuts=True,
                 workers=8, threads=None):
    """LP-filtered bottom-up. Returns a Result with extra attributes
    ``lp_threshold`` (r*), ``n_lp``, ``n_feas``."""
    t0 = time.time()
    n = len(V)
    n1 = n - 1
    if lb is None:
        lb = comb_lb(V, E, s)
    if ub is None:
        ub, _ = best_ub(V, E, s)          # UB used only as a bound, never as a warm start

    # ---- Phase 1: EXPONENTIAL (galloping) search for the LP threshold r* -------
    # nu_LP(r) is non-decreasing in r and capped at n-1, so "nu_LP(r) = n-1" is a
    # monotone predicate; r* is the smallest r the LP cannot rule out.
    #
    # We check lb FIRST: in the common case r* = lb (e.g. dense RGG, where the
    # combinatorial bound is already tight) this is a single LP solve. Only when
    # lb is loose do we gallop lb+1, lb+2, lb+4, ... and then binary-search the
    # final bracket. This is O(log(r*-lb)) solves while keeping probe horizons
    # small -- crucial because LP cost grows with the horizon, so probing high
    # horizons (as a plain binary search over [lb,ub] would) is expensive.
    # ub >= tau (greedy_ub is a real schedule) so the LP allows ub; r* defaults
    # to ub. Disproof uses a valid UPPER bound on nu_LP, so "< n-1" certifies
    # infeasibility; any over-eager r* (rare LP timeout) is fixed by Phase 2.
    # Cut-strengthen the LP threshold WHERE THE RELAXATION IS LOOSE. The clique
    # (13a/13b) + first-call precedence inequalities are valid for the integer hull,
    # so the LP value still upper-bounds nu(G,s,r); the tighter relaxation can only
    # RAISE r* = min{r : value = n-1}, never lower it -- which lifts the lower bound
    # on the loose tree/spider instances and certifies them with no integer solve.
    # This is governed by a single rule, not a per-instance choice: the cuts are
    # added exactly when the average degree is small (sparse graphs). On dense graphs
    # the plain LP threshold is already tight (r* = lb = tau), so the cuts cannot
    # raise r*, while the *static* clique family is O(|E| r) -- building it there adds
    # a large LP for zero benefit (measured 2-4x slowdown on the dense RGG/WSrw set).
    # The sparse regime is precisely where the clique family is small AND where it
    # closes the LB gap (e.g. every spider becomes r* = tau), so one threshold gives
    # both the extra no-MIP certifications and the fast dense solves.
    lp_cuts = (2.0 * len(E) / max(n, 1)) < 8.0
    n_lp = 0
    _lpcache = {}
    # Build the coverage LP ONCE at the largest horizon (ub) and probe every r by
    # fixing the k>r variables to 0 (see _HorizonLP / the build-once identity above).
    _lp = _HorizonLP(V, E, s, ub, lp_time, cuts=lp_cuts)

    def _allows(rr):
        nonlocal n_lp
        if rr not in _lpcache:
            n_lp += 1
            _lpcache[rr] = _lp.nu(rr) >= n1 - 1e-4
        return _lpcache[rr]

    if _allows(lb):
        r_star = lb
    else:
        prev, hi, step = lb, ub, 1                  # gallop to bracket r*
        while True:
            r = lb + step
            if r >= ub:
                hi = ub
                break
            if _allows(r):
                hi = r
                break
            prev = r
            step *= 2
        lo, r_star = prev + 1, hi                    # binary-search (prev, hi]
        while lo <= hi:
            mid = (lo + hi) // 2
            if _allows(mid):
                r_star = mid
                hi = mid - 1
            else:
                lo = mid + 1

    # ---- Phase 2: integer feasibility find from r* ----------------------------
    if feas_engine == "cpsat":
        # CP-SAT builds its own per-horizon model (no Gurobi model to reuse).
        from .bottomup_cpsat import _feasible as _feas
        def F(rr):
            return _feas(V, E, s, rr, time_per_round, workers)
    else:
        # The feasibility IP is built FRESH at each probed horizon r (bottomup_gurobi
        # ._feasible). We tried building it once at horizon ub and probing down by
        # fixing the k>r variables -- but that REGRESSED the hard symmetric instances
        # (the Cayley star S_6 timed out: the oversized model carries the symmetry-
        # breaking rows generated at ub, and Gurobi's symmetry handling is slower on
        # it). Phase 2 only ever does a handful of solves (the gap r*..tau is small,
        # usually 0-1), so the per-horizon build cost is negligible next to the solve,
        # and building at the exact horizon keeps the validated S_6 behaviour. (Phase 1
        # still builds the LP once -- _HorizonLP -- where reuse is a clean win.)
        # A density-gated shortest-path "two-phase" finder was also tried and REVERTED
        # (it was ~1.4-1.5x slower than the full model with cuts on large dense RGG).
        from .bottomup_gurobi import _feasible as _feasg
        def F(rr):
            return _feasg(V, E, s, rr, n, time_per_round, use_cuts, threads)

    # Phase 2 ranges only up to ub-1: ub is the length of a real schedule (best_ub),
    # hence always feasible, so it is never worth an integer solve. When r* = ub
    # (the LP threshold meets the upper bound) the loop is empty and tau = ub is
    # certified with NO integer solve at all -- as on the structured/bipartite
    # families where the bounds already coincide.
    n_feas = 0
    lb_proven = r_star
    for rr in range(r_star, ub):
        n_feas += 1
        st = F(rr)
        if st == "feasible":
            res = Result(rr, lb, (rr, rr), "optimal", True, n_lp + n_feas,
                         time.time() - t0)
            res.lp_threshold = r_star; res.n_lp = n_lp; res.n_feas = n_feas
            return res
        if st == "infeasible":
            lb_proven = rr + 1
            continue
        res = Result(None, lb, (lb_proven, ub), "timelimit", False,
                     n_lp + n_feas, time.time() - t0)
        res.lp_threshold = r_star; res.n_lp = n_lp; res.n_feas = n_feas
        return res

    res = Result(ub, lb, (ub, ub), "optimal", True, n_lp + n_feas,
                 time.time() - t0)            # all r < ub infeasible => tau = ub (no solve at ub)
    res.lp_threshold = r_star; res.n_lp = n_lp; res.n_feas = n_feas
    return res
