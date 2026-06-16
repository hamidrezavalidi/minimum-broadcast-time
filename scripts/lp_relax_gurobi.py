"""
Gurobi reproduction of the LP-relaxation strict-separation witnesses.

Drives the ACTUAL repo builders (mbt.haugland, mbt.facets, mbt.precedence,
mbt.iht) so the numbers can be confirmed against the self-contained CBC version
in scripts/lp_relaxation_compare.py.  For each small instance it reports, as a
max-violation over the weaker polytope:

  prune  > 0 : P_IHT(full arcs) puts mass on arcs Haugland prunes -> P_Haug ⊊ P_IHT
  clique > 0 : a (13a)/(13b) LHS exceeds 1 over P_Haug            -> P_(H+cl) ⊊ P_Haug
  prec   > 0 : precedence violated over P_(Haug+clique)           -> P_ours ⊊ P_(H+cl)

Run:  PYTHONPATH=. python scripts/lp_relax_gurobi.py
Expected to match formulations table in scripts/lp_relaxation_compare.py.
"""

import gurobipy as gp
from gurobipy import GRB

from mbt.haugland import build_haugland_ip, build_arc_set
from mbt.facets import enumerate_13a, enumerate_13b, add_all_13a_static, add_all_13b_static
from mbt.precedence import _model_index
from mbt.iht import build_iht


def _opt(model, expr):
    model.setObjective(expr, GRB.MAXIMIZE)
    model.optimize()
    return model.objVal if model.status == GRB.OPTIMAL else float("nan")


def clique_sep(V, E, s, r):
    """max (LHS-1) of any (13a)/(13b) over the Haugland telephone LP (no cuts)."""
    best = 0.0
    m, x, _ = build_haugland_ip(V, E, s, r, integer=False)
    for _, _, terms in enumerate_13a(m):
        if len(terms) > 1:
            best = max(best, _opt(m, gp.quicksum(c * v for v, c in terms)) - 1.0)
    for _, _, _, terms in enumerate_13b(m):
        if len(terms) > 1:
            best = max(best, _opt(m, gp.quicksum(c * v for v, c in terms)) - 1.0)
    return best


def prec_sep(V, E, s, r):
    """max precedence violation over the Haugland+clique LP."""
    m, x, _ = build_haugland_ip(V, E, s, r, integer=False)
    add_all_13a_static(m); add_all_13b_static(m)
    best = 0.0
    for a, lhs, rhs in _model_index(m):
        expr = gp.quicksum(x[k] for k in lhs) - gp.quicksum(x[k] for k in rhs)
        best = max(best, _opt(m, expr))
    return best


def prune_sep(V, E, s, r):
    """max mass on full-only arcs over the IHT (full-arc) telephone LP."""
    A_pruned = set(build_arc_set(V, E, s))
    m, x = build_iht(V, E, s, r)              # builds BINARY; relax to LP
    for v in m.getVars():
        v.VType = GRB.CONTINUOUS
    m.update()
    extra = [x[k] for k in x if (k[0], k[1]) not in A_pruned]
    if not extra:
        return 0.0
    return _opt(m, gp.quicksum(extra))


def path(n): return list(range(n)), [(i, i + 1) for i in range(n - 1)], 0
def cycle(n): return list(range(n)), [(i, (i + 1) % n) for i in range(n)], 0
def star(k): return list(range(k + 1)), [(0, i) for i in range(1, k + 1)], 0
def cbip(p, q): return list(range(p + q)), [(a, b) for a in range(p) for b in range(p, p + q)], 0
def broom(t, k):
    E = [(i, i + 1) for i in range(t - 1)] + [(t - 1, t + j) for j in range(k)]
    return list(range(t + k)), E, 0
def wheel(k):
    E = [(0, i) for i in range(1, k + 1)] + [(i, i + 1) for i in range(1, k)] + [(k, 1)]
    return list(range(k + 1)), E, 0


INST = {"path6": path(6), "cycle6": cycle(6), "star5": star(5),
        "broom(3,4)": broom(3, 4), "broom(2,5)": broom(2, 5),
        "K2,4": cbip(2, 4), "K3,3": cbip(3, 3), "wheel6": wheel(6)}


def main():
    gp.setParam("OutputFlag", 0)
    print(f"{'instance':11s}{'r':>3s} | {'prune>0':>9s} {'clique>0':>10s} {'prec>0':>9s}")
    print("-" * 46)
    for name, (V, E, s) in INST.items():
        r = len(V) - 1
        bp = max(prune_sep(V, E, s, rr) for rr in range(2, r + 1))
        bc = max(clique_sep(V, E, s, rr) for rr in range(2, r + 1))
        pr = max(prec_sep(V, E, s, rr) for rr in range(2, r + 1))
        g = lambda v: f"{v:.3f}" + ("*" if v > 1e-4 else " ")
        print(f"{name:11s}{r:3d} | {g(bp):>9s} {g(bc):>10s} {g(pr):>9s}")
    print("\nStarred (>0) entries witness strict containment at that level;")
    print("compare against scripts/lp_relaxation_compare.py (CBC).")


if __name__ == "__main__":
    main()
