"""
Strict-separation witness for the four MBT LP relaxations (CBC / PuLP; no Gurobi).

Polyhedral chain (single source, fixed horizon r):

    conv(S_r) ⊆ P_ours ⊆ P_(Haug+clique) ⊆ P_Haug ⊆ P_IHT = P_deSousa.

The four polytopes differ only by:
  IHT/deSousa : telephone LP (8)-(11) on the FULL directed-arc set
  Haugland    : same, on Haugland's PRUNED arc set A (arc (u,v) dropped if every
                s->u path uses v)
  +clique     : Haugland + the (13a)/(13b) clique facets
  ours        : +clique + our first-call precedence facets

Equal optimal *coverage* values do NOT reveal the separation (Haugland's LP is
integral for the max-coverage objective on small graphs).  To witness STRICT
containment we maximise each family's violation over the *weaker* polytope:

  prune  :  max sum of (full-only) arc mass over P_IHT      > 0  =>  P_Haug ⊊ P_IHT
  clique :  max (LHS_of_(13a/b) - 1) over P_Haug            > 0  =>  P_(H+cl) ⊊ P_Haug
  prec   :  max precedence-violation over P_(Haug+clique)   > 0  =>  P_ours ⊊ P_(H+cl)

All constraint/cut logic is ported verbatim from mbt/haugland.py, mbt/facets.py,
mbt/precedence.py.  A gurobipy reproduction is scripts/lp_relax_gurobi.py.
"""

from collections import deque
import pulp


# --------------------------------------------------------------------------- #
# graph + arc-set utilities (mirror mbt/graphs.py, mbt/haugland.py)           #
# --------------------------------------------------------------------------- #
def adjacency(V, E):
    N = {v: set() for v in V}
    for a, b in E:
        N[a].add(b); N[b].add(a)
    return {v: sorted(N[v]) for v in V}


def bfs_distance(V, E, s):
    N = adjacency(V, E); dist = {s: 0}; q = deque([s])
    while q:
        w = q.popleft()
        for u in N[w]:
            if u not in dist:
                dist[u] = dist[w] + 1; q.append(u)
    return {v: dist.get(v, 10 ** 9) for v in V}


def arcs_pruned(V, E, s):
    N = adjacency(V, E); A = []
    for v in V:
        if v == s:
            continue
        reach = {s}; q = deque([s])
        while q:
            w = q.popleft()
            for u in N[w]:
                if u != v and u not in reach:
                    reach.add(u); q.append(u)
        A += [(u, v) for u in N[v] if u in reach and u != v]
    return A


def arcs_full(V, E, s):
    N = adjacency(V, E); d = bfs_distance(V, E, s)
    return [(u, v) for v in V if v != s for u in N[v]
            if u != v and d[u] < 10 ** 9]


def deltas(V, E, s, A):
    d = bfs_distance(V, E, s)
    return {(u, v): int(d[u]) + 1 for u, v in A}, {v: int(d[v]) for v in V}


# --------------------------------------------------------------------------- #
# clique facets (13a)/(13b) and precedence facets -- verbatim ports           #
# --------------------------------------------------------------------------- #
def enum_13a(V, N, dl, du, r, xk):
    for u in V:
        for k in range(du[u], r + 1):
            t = []
            for v in N[u]:
                if (u, v) in dl and dl[(u, v)] <= k and (u, v, k) in xk:
                    t.append((u, v, k))
                if (v, u) in dl:
                    for e in range(max(k, dl[(v, u)]), r + 1):
                        if (v, u, e) in xk:
                            t.append((v, u, e))
            if len(t) > 1:
                yield t


def enum_13b(V, E, N, dl, du, r, xk):
    for a, b in E:
        for u, v in ((a, b), (b, a)):
            if (u, v) not in dl:
                continue
            for k in range(du[u], r + 1):
                t = [(u, v, e) for e in range(dl[(u, v)], k + 1) if (u, v, e) in xk]
                if (v, u) in dl:
                    t += [(v, u, e) for e in range(dl[(v, u)], r + 1) if (v, u, e) in xk]
                for w in N[u]:
                    if w == v or (w, u) not in dl:
                        continue
                    t += [(w, u, e) for e in range(max(k, dl[(w, u)]), r + 1)
                          if (w, u, e) in xk]
                if len(t) > 1:
                    yield t


def prec_index(s, r, N, Aset, dl):
    out = []
    if r < 2:
        return out
    for a in N[s]:
        if (s, a) not in Aset:
            continue
        lhs = []
        for u in N[a]:
            if (u, a) in Aset:
                for k in range(max(2, dl[(u, a)]), r + 1):
                    lhs.append((u, a, k))
        rhs = [(s, v, 1) for v in N[s] if v != a and (s, v) in Aset and dl[(s, v)] <= 1]
        if lhs and rhs:
            out.append((a, lhs, rhs))
    return out


# --------------------------------------------------------------------------- #
# telephone polytope (8)-(11), optionally + clique facets                      #
# --------------------------------------------------------------------------- #
def build(V, E, s, r, pruned, clique):
    N = adjacency(V, E)
    A = arcs_pruned(V, E, s) if pruned else arcs_full(V, E, s)
    dl, du = deltas(V, E, s, A)
    x = {(u, v, k): pulp.LpVariable(f"x_{u}_{v}_{k}", 0, 1)
         for u, v in A for k in range(dl[(u, v)], r + 1)}
    xk = set(x)
    p = pulp.LpProblem("p", pulp.LpMaximize)
    for u in V:                                                       # (8)
        if u == s:
            continue
        t = [x[v, u, k] for v in N[u] if (v, u) in dl
             for k in range(dl[(v, u)], r + 1) if (v, u, k) in xk]
        if t:
            p += pulp.lpSum(t) <= 1
    t = [x[s, v, 1] for v in N[s] if (s, v) in dl and dl[(s, v)] <= 1 and (s, v, 1) in xk]
    if t:                                                            # (9)
        p += pulp.lpSum(t) <= 1
    for k in range(2, r + 1):                                        # (10)
        L = [x[s, v, k] for v in N[s] if (s, v) in dl and dl[(s, v)] <= k and (s, v, k) in xk]
        R = [x[s, v, k - 1] for v in N[s] if (s, v) in dl and dl[(s, v)] <= k - 1 and (s, v, k - 1) in xk]
        if L or R:
            p += pulp.lpSum(L) <= pulp.lpSum(R)
    for u in V:                                                       # (11)
        if u == s:
            continue
        for k in range(du[u] + 1, r + 1):
            L = [x[u, v, k] for v in N[u] if (u, v) in dl and dl[(u, v)] <= k and (u, v, k) in xk]
            R = [x[v, u, k - 1] for v in N[u] if (v, u) in dl and dl[(v, u)] <= k - 1 and (v, u, k - 1) in xk]
            R += [x[u, v, k - 1] for v in N[u] if (u, v) in dl and dl[(u, v)] <= k - 1 and (u, v, k - 1) in xk]
            if L or R:
                p += pulp.lpSum(L) <= pulp.lpSum(R)
    if clique:
        for t in enum_13a(V, N, dl, du, r, xk):
            p += pulp.lpSum(x[i] for i in t) <= 1
        for t in enum_13b(V, E, N, dl, du, r, xk):
            p += pulp.lpSum(x[i] for i in t) <= 1
    return p, x, N, A, dl, du, xk


def maxobj(p, obj):
    p.setObjective(obj); p.solve(pulp.PULP_CBC_CMD(msg=0))
    return pulp.value(p.objective)


def integer_tau(V, E, s):
    n = len(V)
    N = adjacency(V, E); A = arcs_full(V, E, s); dl, du = deltas(V, E, s, A)
    for r in range(1, n + 1):
        x = {(u, v, k): pulp.LpVariable(f"y_{u}_{v}_{k}", 0, 1, cat="Integer")
             for u, v in A for k in range(dl[(u, v)], r + 1)}
        xk = set(x); p = pulp.LpProblem("t", pulp.LpMaximize)
        p += pulp.lpSum(x.values())
        for u in V:
            if u == s:
                continue
            t = [x[v, u, k] for v in N[u] if (v, u) in dl
                 for k in range(dl[(v, u)], r + 1) if (v, u, k) in xk]
            if t:
                p += pulp.lpSum(t) <= 1
        t = [x[s, v, 1] for v in N[s] if (s, v) in dl and dl[(s, v)] <= 1 and (s, v, 1) in xk]
        if t:
            p += pulp.lpSum(t) <= 1
        for k in range(2, r + 1):
            L = [x[s, v, k] for v in N[s] if (s, v) in dl and dl[(s, v)] <= k and (s, v, k) in xk]
            R = [x[s, v, k - 1] for v in N[s] if (s, v) in dl and dl[(s, v)] <= k - 1 and (s, v, k - 1) in xk]
            if L or R:
                p += pulp.lpSum(L) <= pulp.lpSum(R)
        for u in V:
            if u == s:
                continue
            for k in range(du[u] + 1, r + 1):
                L = [x[u, v, k] for v in N[u] if (u, v) in dl and dl[(u, v)] <= k and (u, v, k) in xk]
                R = [x[v, u, k - 1] for v in N[u] if (v, u) in dl and dl[(v, u)] <= k - 1 and (v, u, k - 1) in xk]
                R += [x[u, v, k - 1] for v in N[u] if (u, v) in dl and dl[(u, v)] <= k - 1 and (u, v, k - 1) in xk]
                if L or R:
                    p += pulp.lpSum(L) <= pulp.lpSum(R)
        p.solve(pulp.PULP_CBC_CMD(msg=0))
        if pulp.value(p.objective) >= n - 1 - 1e-6:
            return r
    return None


# --------------------------------------------------------------------------- #
# instances                                                                    #
# --------------------------------------------------------------------------- #
def path(n): return list(range(n)), [(i, i + 1) for i in range(n - 1)], 0
def cycle(n): return list(range(n)), [(i, (i + 1) % n) for i in range(n)], 0
def star(k): return list(range(k + 1)), [(0, i) for i in range(1, k + 1)], 0
def cbip(p, q): return list(range(p + q)), [(a, b) for a in range(p) for b in range(p, p + q)], 0
def grid(p, q):
    V = list(range(p * q)); E = []
    for i in range(p):
        for j in range(q):
            u = i * q + j
            if j + 1 < q: E.append((u, u + 1))
            if i + 1 < p: E.append((u, u + q))
    return V, E, 0
def broom(t, k):
    E = [(i, i + 1) for i in range(t - 1)] + [(t - 1, t + j) for j in range(k)]
    return list(range(t + k)), E, 0
def wheel(k):
    E = [(0, i) for i in range(1, k + 1)] + [(i, i + 1) for i in range(1, k)] + [(k, 1)]
    return list(range(k + 1)), E, 0
def petersen():
    return list(range(10)), ([(i, (i + 1) % 5) for i in range(5)] +
        [(i, i + 5) for i in range(5)] + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]), 0
def rgg(n, rad, seed):
    import random
    R = random.Random(seed); P = [(R.random(), R.random()) for _ in range(n)]
    E = [(i, j) for i in range(n) for j in range(i + 1, n)
         if (P[i][0] - P[j][0]) ** 2 + (P[i][1] - P[j][1]) ** 2 <= rad * rad]
    return list(range(n)), E, 0

INST = {"path6": path(6), "cycle6": cycle(6), "star5": star(5),
        "broom(3,4)": broom(3, 4), "broom(2,5)": broom(2, 5),
        "K2,4": cbip(2, 4), "K3,3": cbip(3, 3), "wheel6": wheel(6),
        "petersen": petersen(), "grid3x3": grid(3, 3), "grid3x4": grid(3, 4),
        "rgg9": rgg(9, 0.62, 1), "rgg11": rgg(11, 0.60, 7)}


def main():
    print("Strict-separation witnesses (max violation over the weaker polytope).")
    print("A starred value > 0 proves that family strictly tightens the relaxation.\n")
    h = f"{'instance':11s}{'n':>3s}{'tau':>4s} | {'prune>0':>9s} {'clique>0':>10s} {'prec>0':>9s}"
    print(h); print("-" * len(h))
    chain_ok = True
    for name, (V, E, s) in INST.items():
        tau = integer_tau(V, E, s)
        if tau is None:
            print(f"{name:11s}{len(V):3d}  -- disconnected, skipped"); continue
        bp = bc = bpr = 0.0
        for r in range(2, tau + 2):
            ph, xh, Nh, Ah, dlh, duh, xkh = build(V, E, s, r, True, False)
            for t in list(enum_13a(V, Nh, dlh, duh, r, xkh)) + list(enum_13b(V, E, Nh, dlh, duh, r, xkh)):
                bc = max(bc, maxobj(ph, pulp.lpSum(xh[i] for i in t)) - 1.0)
            pc, xc, Nc, Ac, dlc, duc, xkc = build(V, E, s, r, True, True)
            for a, lhs, rhs in prec_index(s, r, Nc, set(Ac), dlc):
                bpr = max(bpr, maxobj(pc, pulp.lpSum(xc[i] for i in lhs) - pulp.lpSum(xc[i] for i in rhs)))
            pf, xf, Nf, Af, dlf, duf, xkf = build(V, E, s, r, False, False)
            pr = set(arcs_pruned(V, E, s))
            ex = [xf[k] for k in xf if (k[0], k[1]) not in pr]
            if ex:
                bp = max(bp, maxobj(pf, pulp.lpSum(ex)))
        g = lambda v: f"{v:.3f}" + ("*" if v > 1e-4 else " ")
        print(f"{name:11s}{len(V):3d}{tau:4d} | {g(bp):>9s} {g(bc):>10s} {g(bpr):>9s}")
    print("\n  prune  > 0 : P_IHT(full arcs) puts mass on arcs Haugland prunes  -> P_Haug ⊊ P_IHT")
    print("  clique > 0 : a (13a)/(13b) LHS exceeds 1 over P_Haug             -> P_(H+clique) ⊊ P_Haug")
    print("  prec   > 0 : precedence violated over P_(Haug+clique)            -> P_ours ⊊ P_(H+clique)")


if __name__ == "__main__":
    main()
