"""
Binary-search (bisection) exact solver for single-source MBT.

This is the top-down counterpart of the bottom-up solver. It reuses the same two
ingredients---the LP infeasibility oracle and the warm-started integer feasibility
finder---but instead of climbing from the lower bound it bisects the interval
$[\\mathrm{lb}, \\mathrm{ub}]$ for the smallest horizon at which a broadcast schedule
exists. Unlike the bottom-up solver, its work scales with the interval width: the
number of decision solves is $O(\\log(\\mathrm{ub}-\\mathrm{lb}))$, so a tight upper
bound (from the multistart graph-greedy heuristic, ``best_ub``) directly reduces the
search depth and keeps every probe near $\\tau$.

At each probed horizon ``mid`` we first try the cheap LP oracle: if
$\\nu_{LP}(\\mathrm{mid})<n-1$, ``mid`` is infeasible and we move the lower end up
without an integer solve. Only when the LP cannot rule out ``mid`` do we solve the
integer feasibility problem (warm-started by the heuristic schedule). The upper end
``ub`` is the length of a real schedule (``best_ub``), so it is always feasible; the
invariant $\\tau\\in[\\mathrm{lo},\\mathrm{hi}]$ with ``hi`` feasible is maintained,
and the returned ``lo`` equals $\\tau$.
"""

import time

from .bottomup_cpsat import comb_lb, best_ub, Result
from .bottomup_hybrid import _lp_upper_bound
from .bottomup_gurobi import _feasible


def solve_binary_search(V, E, s, lb=None, ub=None, time_per_round=60.0,
                        lp_time=30.0, use_cuts=True, threads=None,
                        use_lp_filter=True):
    """Bisection solver. Returns a Result with extra attributes ``n_lp``,
    ``n_feas`` (LP and integer-feasibility solve counts)."""
    t0 = time.time()
    n = len(V)
    n1 = n - 1
    if lb is None:
        lb = comb_lb(V, E, s)
    if ub is None:
        ub, _ = best_ub(V, E, s)        # UB used only as the search bracket, not a warm start

    lo, hi = lb, ub                 # invariant: tau in [lo, hi]; hi is feasible
    n_lp = n_feas = 0
    while lo < hi:
        mid = (lo + hi) // 2
        if use_lp_filter:
            n_lp += 1
            if _lp_upper_bound(V, E, s, mid, lp_time) < n1 - 1e-4:
                lo = mid + 1        # LP certifies mid infeasible
                continue
        n_feas += 1
        st = _feasible(V, E, s, mid, n, time_per_round, use_cuts, threads)
        if st == "feasible":
            hi = mid
        elif st == "infeasible":
            lo = mid + 1
        else:                        # undecided within the time limit
            res = Result(None, lb, (lo, hi), "timelimit", False,
                         n_lp + n_feas, time.time() - t0)
            res.n_lp = n_lp; res.n_feas = n_feas; res.lp_threshold = ""
            return res

    res = Result(lo, lb, (lo, lo), "optimal", True, n_lp + n_feas,
                 time.time() - t0)
    res.n_lp = n_lp; res.n_feas = n_feas; res.lp_threshold = ""
    return res
