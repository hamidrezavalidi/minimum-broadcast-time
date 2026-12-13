"""
Fast separation of Haugland's clique inequalities (13a) and (13b).

For a point x of the time-indexed model at horizon r, write

    out[u][k]   = sum_v x^k_{u,v}                 calls placed by u in round k
    in[u][k]    = sum_w x^k_{w,u}                 arrivals at u in round k
    tail[u][k]  = sum_{l >= k} in[u][l]           u informed in round k or later

    (13a)  out[u][k] + tail[u][k]                                    <= 1
    (13b)  sum_{l <= k} x^l_{u,v} + sum_l x^l_{v,u}
           + tail[u][k] - sum_{l >= k} x^l_{v,u}                     <= 1

for every vertex u (arc (u, v)) and every round k >= dist(s, u). With prefix sums
along the rounds, the left-hand sides of ALL inequalities are obtained by a few
array operations, so one separation costs O(|A| r) arithmetic instead of a Python
loop over every inequality. Variables that do not exist (outside a window) count
as zero.

``CliqueSeparator`` is solver-independent: it takes the values of the variables
in a fixed order and returns the most violated inequalities as lists of variable
positions. ``CliqueCallback`` wraps it for Gurobi branch-and-cut and also stops
the solve when a wall-clock deadline has passed.
"""

import time

import numpy as np


class CliqueSeparator:
    def __init__(self, V, s, A, d, r, keys):
        """``A``: arcs (u, v); ``d``: distance from the source; ``keys``: the
        variable keys (u, v, k) in the order in which values will be passed."""
        self.r = r
        R1 = r + 1
        self.n = len(V)
        self.nA = len(A)
        vid = {v: i for i, v in enumerate(V)}
        aid = {a: i for i, a in enumerate(A)}
        self.V = list(V)
        self.A = list(A)
        self.tail = np.array([vid[u] for (u, v) in A], dtype=np.int64)
        self.head = np.array([vid[v] for (u, v) in A], dtype=np.int64)
        rev = np.array([aid.get((v, u), -1) for (u, v) in A], dtype=np.int64)
        self.has_rev = rev >= 0
        self.rev = np.where(self.has_rev, rev, 0)
        self.pos = np.array([aid[(u, v)] * R1 + k for (u, v, k) in keys],
                            dtype=np.int64)
        # rows exist for rounds k >= dist(s, u) (and k >= 1)
        rounds = np.arange(R1)
        dv = np.array([max(d[v], 1) for v in V], dtype=np.int64)
        self.ok_a = rounds[None, :] >= dv[:, None]
        self.ok_b = rounds[None, :] >= dv[self.tail][:, None]
        # for building rows: variable positions by arc and round
        self.var_of = [dict() for _ in range(self.nA)]
        for j, (u, v, k) in enumerate(keys):
            self.var_of[aid[(u, v)]][k] = j
        self.out_arcs = [[] for _ in range(self.n)]
        self.in_arcs = [[] for _ in range(self.n)]
        for i in range(self.nA):
            self.out_arcs[self.tail[i]].append(i)
            self.in_arcs[self.head[i]].append(i)
        self.rev_of = [int(rev[i]) for i in range(self.nA)]

    # ------------------------------------------------------------------ #
    def violations(self, x):
        """Violation arrays (lhs - 1) of all (13a) rows, shape (n, r+1), and of
        all (13b) rows, shape (|A|, r+1); -inf where no row exists."""
        R1 = self.r + 1
        M = np.zeros(self.nA * R1)
        M[self.pos] = x
        M = M.reshape(self.nA, R1)
        out = np.zeros((self.n, R1))
        np.add.at(out, self.tail, M)
        inc = np.zeros((self.n, R1))
        np.add.at(inc, self.head, M)
        tail_in = np.cumsum(inc[:, ::-1], axis=1)[:, ::-1]
        va = out + tail_in - 1.0
        va[~self.ok_a] = -np.inf
        cum = np.cumsum(M, axis=1)
        tail_arc = np.cumsum(M[:, ::-1], axis=1)[:, ::-1]
        tot_rev = np.where(self.has_rev, tail_arc[self.rev, 0], 0.0)
        tail_rev = np.where(self.has_rev[:, None], tail_arc[self.rev], 0.0)
        vb = cum + tot_rev[:, None] - tail_rev + tail_in[self.tail] - 1.0
        vb[~self.ok_b] = -np.inf
        return va, vb

    def row(self, kind, i, k):
        """Variable positions of row (kind, i, k): kind 'a' with vertex index i,
        or kind 'b' with arc index i."""
        r = self.r
        cols = []
        if kind == "a":
            for a in self.out_arcs[i]:
                j = self.var_of[a].get(k)
                if j is not None:
                    cols.append(j)
            for a in self.in_arcs[i]:
                cols += [j for l, j in self.var_of[a].items() if l >= k]
            return cols
        u = self.tail[i]
        cols += [j for l, j in self.var_of[i].items() if l <= k]
        rv = self.rev_of[i]
        if rv >= 0:
            cols += list(self.var_of[rv].values())
        for a in self.in_arcs[u]:
            if a != rv:
                cols += [j for l, j in self.var_of[a].items() if l >= k]
        return cols

    def separate(self, x, max_cuts=50, tol=1e-6):
        """The most violated rows at x, as a list of (violation, columns)."""
        va, vb = self.violations(np.asarray(x, dtype=float))
        found = []
        ia = np.argwhere(va > tol)
        ib = np.argwhere(vb > tol)
        if len(ia):
            found += [(float(va[i, k]), "a", int(i), int(k)) for i, k in ia]
        if len(ib):
            found += [(float(vb[i, k]), "b", int(i), int(k)) for i, k in ib]
        if not found:
            return []
        found.sort(reverse=True)
        cuts = []
        seen = set()
        for viol, kind, i, k in found:
            cols = self.row(kind, i, k)
            key = frozenset(cols)
            if len(cols) < 2 or key in seen:
                continue
            seen.add(key)
            cuts.append((viol, cols))
            if len(cuts) >= max_cuts:
                break
        return cuts

    def max_violation(self, x):
        va, vb = self.violations(np.asarray(x, dtype=float))
        return float(max(va.max(initial=-np.inf), vb.max(initial=-np.inf)))


class CliqueCallback:
    """Gurobi callback: separates (13a)/(13b) at branch-and-bound nodes with a
    ``CliqueSeparator`` and stops the solve at ``deadline`` (a ``time.time()``
    value), which Gurobi's own limit cannot do while a callback is running."""

    def __init__(self, separator, variables, max_cuts=20, tol=1e-6, deadline=None):
        self.sep = separator
        self.vars = variables
        self.max_cuts = max_cuts
        self.tol = tol
        self.deadline = deadline
        self.cuts_added = 0
        self.callback_calls = 0

    def __call__(self, model, where):
        from gurobipy import GRB, LinExpr
        if self.deadline is not None and time.time() > self.deadline:
            model.terminate()
            return
        if where != GRB.Callback.MIPNODE:
            return
        if model.cbGet(GRB.Callback.MIPNODE_STATUS) != GRB.OPTIMAL:
            return
        self.callback_calls += 1
        x = model.cbGetNodeRel(self.vars)
        for _, cols in self.sep.separate(x, self.max_cuts, self.tol):
            model.cbCut(LinExpr([1.0] * len(cols), [self.vars[j] for j in cols]) <= 1)
            self.cuts_added += 1
