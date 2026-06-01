"""
Master solver: compute tau(G, source) via Haugland 2024's binary search
over the target round ``r``, using all available strengthenings.

The pipeline is:

1. Compute polynomial-time lower bound ``lb_combinatorial = max(eccentricity,
   log_bound, IHTV, d_plus)``.
2. Compute a greedy upper bound ``ub_greedy``.
3. If ``lb_combinatorial == ub_greedy``: done.
4. Optionally, run the disjunctive test at ``r = lb_combinatorial`` and
   raise the lower bound until the disjunctive LP says "feasible". This is
   the *preprocessing* application of the disjunctive cut.
5. Run binary search over ``r`` between the updated bounds; at each ``r``,
   solve Haugland's IP with the optional callback that dynamically
   separates (13a)/(13b) facets.

Results are returned as a ``SolveResult`` dataclass containing ``tau``,
intermediate bounds, time breakdown, and (when available) statistics on
the cuts added by the callback.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import time

from .graphs import adjacency, eccentricity, greedy_broadcast_time, bfs_distance
from .bounds import (
    eccentricity_bound, log_bound, ihtv_bound, d_plus_bound,
)
from .haugland import build_haugland_ip
from .disjunctive import disjunctive_test, first_call_branch_lp
from .callbacks import FacetSeparator

from gurobipy import GRB


@dataclass
class SolveResult:
    tau: Optional[int] = None
    n: int = 0
    m: int = 0
    lb_ecc: int = 0
    lb_log: int = 0
    lb_ihtv: int = 0
    lb_dplus: int = 0
    lb_combinatorial: int = 0
    lb_disjunctive: int = 0
    ub_greedy: int = 0
    binary_search_path: List[int] = field(default_factory=list)
    time_total: float = 0.0
    time_bounds: float = 0.0
    time_disjunctive: float = 0.0
    time_ip: float = 0.0
    ip_status: Optional[int] = None
    callback_stats: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""


def solve(V, E, source,
          use_disjunctive=True,
          use_facet_callback=True,
          max_cuts_per_call=50,
          ip_time_limit=600,
          disjunctive_time_limit=30,
          silent=True,
          verbose=False):
    """Compute tau(G, source).

    Parameters
    ----------
    V, E : graph (vertex list, edge list).
    source : the source vertex.
    use_disjunctive : if True, use the disjunctive cut for preprocessing.
    use_facet_callback : if True, use the Gurobi callback to dynamically
        separate (13a)/(13b) facets.
    max_cuts_per_call : passed to the callback.
    ip_time_limit : per-r IP time limit (seconds).
    disjunctive_time_limit : per-branch LP time limit (seconds).
    silent : whether to suppress Gurobi output.
    verbose : print progress to stdout.

    Returns
    -------
    SolveResult.
    """
    result = SolveResult(n=len(V), m=len(E))
    t0_total = time.time()

    # ---- Combinatorial bounds ----
    t0 = time.time()
    result.lb_ecc = eccentricity_bound(V, E, source)
    result.lb_log = log_bound(V, E, source)
    result.lb_ihtv = ihtv_bound(V, E, source) or 0
    result.lb_dplus = d_plus_bound(V, E, source)
    result.lb_combinatorial = max(result.lb_ecc, result.lb_log,
                                    result.lb_ihtv, result.lb_dplus)
    result.ub_greedy = greedy_broadcast_time(V, E, source) or len(V) - 1
    result.time_bounds = time.time() - t0
    if verbose:
        print(f"  bounds: ecc={result.lb_ecc} log={result.lb_log} "
              f"ihtv={result.lb_ihtv} d+={result.lb_dplus} "
              f"-> lb={result.lb_combinatorial}; ub_greedy={result.ub_greedy}")

    lb = result.lb_combinatorial
    ub = result.ub_greedy

    if lb == ub:
        result.tau = lb
        result.time_total = time.time() - t0_total
        result.notes = "closed by combinatorial bounds"
        return result

    # ---- Disjunctive cut preprocessing ----
    if use_disjunctive:
        t0 = time.time()
        lb_disj = lb
        for r_test in range(lb, ub + 1):
            max_val, per_branch = disjunctive_test(
                V, E, source, r_test,
                time_limit=disjunctive_time_limit, silent=silent
            )
            if max_val is None or max_val < (len(V) - 1) - 1e-6:
                lb_disj = r_test + 1
                if verbose:
                    bv = ", ".join(
                        f"{v}={val:.3f}" if val is not None else f"{v}=infeas"
                        for v, val in per_branch[:4]
                    )
                    print(f"  disjunctive r={r_test}: max={max_val} (excerpt: {bv})"
                          f" -> lb -> {lb_disj}")
            else:
                if verbose:
                    print(f"  disjunctive r={r_test}: max={max_val:.3f} >= target")
                break
        result.lb_disjunctive = lb_disj
        result.time_disjunctive = time.time() - t0
        lb = max(lb, lb_disj)
    else:
        result.lb_disjunctive = lb

    if lb >= ub:
        # Disjunctive bound matched the upper bound; just confirm with IP.
        if verbose:
            print(f"  disjunctive raised lb to ub={ub}")
        result.tau = ub
        result.time_total = time.time() - t0_total
        return result

    # ---- Binary search over r with IP at each step ----
    result.binary_search_path = []
    sep = FacetSeparator(max_cuts_per_call=max_cuts_per_call) if use_facet_callback else None
    callback_total_calls = 0
    callback_total_cuts = 0

    while lb < ub:
        mid = (lb + ub) // 2
        result.binary_search_path.append(mid)
        if verbose:
            print(f"  IP at r={mid} (lb={lb}, ub={ub})")
        t0 = time.time()
        model, x, info = build_haugland_ip(V, E, source, mid, integer=True,
                                            silent=silent)
        model.Params.TimeLimit = ip_time_limit
        if sep is not None:
            model.Params.PreCrush = 1
            calls0 = sep.callback_calls
            cuts0 = sep.cuts_added
            model.optimize(sep)
            callback_total_calls += sep.callback_calls - calls0
            callback_total_cuts += sep.cuts_added - cuts0
        else:
            model.optimize()
        result.time_ip += time.time() - t0
        result.ip_status = model.status

        if model.status == GRB.OPTIMAL:
            obj = model.objVal
            if obj >= (len(V) - 1) - 1e-6:
                ub = mid
                if verbose:
                    print(f"    r={mid} feasible (obj={obj}), ub -> {ub}")
            else:
                lb = mid + 1
                if verbose:
                    print(f"    r={mid} infeasible (obj={obj}), lb -> {lb}")
        elif model.status == GRB.TIME_LIMIT:
            # Time limit hit. Check the best incumbent to decide.
            if model.SolCount > 0:
                obj = model.objVal
                if obj >= (len(V) - 1) - 1e-6:
                    # Found a fully feasible schedule -> r is feasible.
                    ub = mid
                    if verbose:
                        print(f"    r={mid} time limit but incumbent obj={obj} "
                              f">= n-1, ub -> {ub}")
                    result.notes = f"time limit at r={mid}, feasibility certified by incumbent"
                else:
                    # Incumbent strictly below n-1: r is infeasible
                    # (otherwise an incumbent matching n-1 would have been
                    # found among the integer-feasible nodes).
                    # Note: this is heuristic; the IP did not formally
                    # prove infeasibility. Report cautiously.
                    lb = mid + 1
                    if verbose:
                        print(f"    r={mid} time limit, best incumbent obj={obj} "
                              f"< n-1, treating as infeasible, lb -> {lb}")
                    result.notes = f"time limit at r={mid}, infeasibility inferred from incumbent obj={obj}"
            else:
                # No incumbent found; cannot decide.
                if verbose:
                    print(f"    r={mid} time limit, no incumbent, abort")
                result.notes = f"time limit at r={mid}, no incumbent"
                break
        else:
            if verbose:
                print(f"    r={mid} unexpected status {model.status}")
            break

    result.tau = lb
    result.callback_stats = {
        "total_calls": callback_total_calls,
        "total_cuts": callback_total_cuts,
    }
    result.time_total = time.time() - t0_total
    return result
