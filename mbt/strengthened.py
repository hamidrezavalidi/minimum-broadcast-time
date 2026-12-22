"""
Strengthened master solver for MBT.

Same pipeline as ``mbt.solver.solve`` (combinatorial bounds -> disjunctive
screening -> binary search over r with Haugland's IP), augmented with the
formulation strengthenings listed below. With
only the clique cuts switched on, it is the baseline of Haugland (2024):

  * warm start    : a greedy normal-form schedule supplies the incumbent
                    (``mbt.warmstart``); also tightens the upper bound.
  * symmetry      : static neighbor-ordering inequalities (``mbt.symmetry``).
  * precedence    : lifted first-call precedence inequalities, added statically
                    by default or separated dynamically (``mbt.precedence``).
  * clique cuts   : (13a)/(13b) separated dynamically (``mbt.callbacks``).

Gurobi is invoked ONLY when the bounds do not match (``lb < ub``). The default
per-IP time limit is 30 minutes.
"""

import time

from .graphs import greedy_broadcast_time
from .bounds import eccentricity_bound, log_bound, ihtv_bound, d_plus_bound
from .haugland import build_haugland_ip
from .disjunctive import disjunctive_rules_out
from .callbacks import FacetSeparator
from .precedence import add_all_precedence_static
from .symmetry import add_symmetry_breaking
from .warmstart import best_schedule, set_warm_start
from .solver import SolveResult

from gurobipy import GRB


def solve_strengthened(V, E, source,
                       use_disjunctive=True,
                       use_facet_callback=True,
                       use_precedence=True,
                       precedence_dynamic=False,
                       use_symmetry=True,
                       use_warm_start=True,
                       max_cuts_per_call=50,
                       ip_time_limit=1800,
                       disjunctive_time_limit=30,
                       silent=True,
                       verbose=False,
                       log_file=None,
                       deadline=None):
    """Compute ``tau(G, source)`` with all strengthenings. See module docstring.

    Returns a ``SolveResult`` (with extra fields attached: ``n_sym``,
    ``n_prec``, ``sym_orbits``, ``ub_warmstart``).

    ``deadline`` (optional, a ``time.time()`` value) caps the total wall-clock time;
    it only shortens the per-solve limit and changes nothing else.
    """
    result = SolveResult(n=len(V), m=len(E))
    t0_total = time.time()

    # ---- combinatorial bounds ----
    t0 = time.time()
    result.lb_ecc = eccentricity_bound(V, E, source)
    result.lb_log = log_bound(V, E, source)
    result.lb_ihtv = ihtv_bound(V, E, source) or 0
    result.lb_dplus = d_plus_bound(V, E, source)
    result.lb_combinatorial = max(result.lb_ecc, result.lb_log,
                                  result.lb_ihtv, result.lb_dplus)
    result.ub_greedy = greedy_broadcast_time(V, E, source) or len(V) - 1

    # ---- warm-start schedule (also a valid upper bound) ----
    ws_calls = None
    ws_makespan = None
    if use_warm_start:
        ws_calls, ws_makespan, _ = best_schedule(V, E, source)
    result.ub_warmstart = ws_makespan if ws_makespan is not None else result.ub_greedy
    ub = result.ub_greedy if ws_makespan is None else min(result.ub_greedy, ws_makespan)
    lb = result.lb_combinatorial
    result.time_bounds = time.time() - t0
    if verbose:
        print(f"  bounds: lb={lb} ub_greedy={result.ub_greedy} "
              f"ub_warmstart={result.ub_warmstart} -> ub={ub}")

    if lb >= ub:
        result.tau = lb
        result.lb_disjunctive = lb
        result.lb_final = result.ub_final = lb
        result.proven = True
        result.timed_out = False
        result.time_total = time.time() - t0_total
        result.notes = "closed by bounds (no IP)"
        return result

    # ---- disjunctive screening (preprocessing lower bound) ----
    if use_disjunctive:
        t0 = time.time()
        lb_disj = lb
        for r_test in range(lb, ub + 1):
            # raise the lower bound only when the disjunctive test *proves*
            # tau > r_test (sound); early-terminates + reuses the LP model.
            if disjunctive_rules_out(V, E, source, r_test,
                                     time_limit=disjunctive_time_limit,
                                     silent=silent):
                lb_disj = r_test + 1
            else:
                break
        result.lb_disjunctive = lb_disj
        result.time_disjunctive = time.time() - t0
        lb = max(lb, lb_disj)
    else:
        result.lb_disjunctive = lb

    if lb >= ub:
        result.tau = lb
        result.lb_final = result.ub_final = lb
        result.proven = True
        result.timed_out = False
        result.time_total = time.time() - t0_total
        result.notes = "closed by disjunctive screening (no IP)"
        return result

    # ---- binary search over r with the strengthened IP ----
    result.binary_search_path = []
    result.timed_out = False
    sep = None
    if use_facet_callback:
        sep = FacetSeparator(max_cuts_per_call=max_cuts_per_call,
                             separate_precedence=(use_precedence and precedence_dynamic))
    cb_calls = cb_cuts = 0
    n_sym_last = n_prec_last = 0
    orbits = None

    # Probe r = lb first (the cheapest, smallest-r solve): if it is feasible then
    # tau = lb at once, since lb is a valid lower bound. This finishes in a single
    # IP solve whenever the lower bound is tight (common on dense instances),
    # instead of log(ub-lb) solves of progressively larger models. If r = lb is
    # infeasible we fall back to binary search on [lb+1, ub].
    probe_lb = True
    while lb < ub:
        mid = lb if probe_lb else (lb + ub) // 2
        probe_lb = False
        if deadline is not None and time.time() >= deadline:
            result.timed_out = True
            result.notes = f"total time limit; tau in [{lb}, {ub}]"
            break
        result.binary_search_path.append(mid)
        if verbose:
            print(f"  IP at r={mid} (lb={lb}, ub={ub})")
        t0 = time.time()
        model, x, info = build_haugland_ip(V, E, source, mid, integer=True,
                                           silent=silent)

        # ---- inject strengthenings ----
        if use_symmetry:
            n_sym_last, orbits = add_symmetry_breaking(model)
        if use_precedence and not precedence_dynamic:
            n_prec_last = add_all_precedence_static(model)
        if use_warm_start:
            set_warm_start(model, calls=ws_calls)

        # Save the full Gurobi branch-and-bound log to a file WITHOUT printing
        # it to the console (logs from every r for this instance are appended).
        if log_file:
            model.Params.OutputFlag = 1
            model.Params.LogToConsole = 0
            model.Params.LogFile = log_file

        model.Params.TimeLimit = ip_time_limit
        if deadline is not None:
            model.Params.TimeLimit = max(0.01, min(ip_time_limit,
                                                   deadline - time.time()))
        if sep is not None:
            model.Params.PreCrush = 1
            c0, k0 = sep.callback_calls, sep.cuts_added
            model.optimize(sep)
            cb_calls += sep.callback_calls - c0
            cb_cuts += sep.cuts_added - k0
        else:
            model.optimize()
        result.time_ip += time.time() - t0
        result.ip_status = model.status

        target = (len(V) - 1) - 1e-6
        if model.status == GRB.OPTIMAL:
            # nu(r=mid) computed exactly.
            if model.objVal >= target:
                ub = mid                       # tau <= mid (sound)
            else:
                lb = mid + 1                   # tau > mid  (sound)
        elif model.status == GRB.TIME_LIMIT:
            has_inc = model.SolCount > 0
            inc = model.objVal if has_inc else None
            bound = model.ObjBound             # upper bound on nu at r=mid
            if has_inc and inc >= target:
                ub = mid                       # SOUND: feasible schedule found
                result.notes = f"r={mid} feasible (incumbent nu=n-1) under time limit"
            elif bound < target:
                lb = mid + 1                   # SOUND: max nu proven < n-1
                result.notes = f"r={mid} infeasible (dual bound nu<n-1) under time limit"
            else:
                # Genuinely undecided: do NOT guess. Report the proven bracket.
                result.timed_out = True
                result.notes = (
                    f"time limit at r={mid}: UNDECIDED "
                    f"(incumbent nu={inc}, dual bound nu={bound:.3f}, target={len(V)-1}); "
                    f"tau in [{lb}, {ub}]"
                )
                break
        else:
            result.timed_out = True
            result.notes = f"unexpected status {model.status} at r={mid}; tau in [{lb}, {ub}]"
            break

    # ---- report bounds; tau is exact only if the bracket closed ----
    result.lb_final = lb
    result.ub_final = ub
    result.proven = (lb == ub) and not getattr(result, "timed_out", False)
    result.tau = lb if result.proven else None
    if not result.proven and not result.notes:
        result.notes = f"unproven; tau in [{lb}, {ub}]"
    result.callback_stats = {"total_calls": cb_calls, "total_cuts": cb_cuts}
    result.n_sym = n_sym_last
    result.n_prec = n_prec_last
    result.sym_orbits = orbits
    result.time_total = time.time() - t0_total
    return result
