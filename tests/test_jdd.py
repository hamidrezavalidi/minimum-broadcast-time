"""Tests for the JDD / JDD+ / IHTV_LP LP-feasibility bounds.

The broom family B_{p, m} is the headline strict-improvement witness:
    JDD(B_{p, m}, 0) = tau(B_{p, m}, 0) = p + m,
while
    max(d+(B_{p, m}, 0), IHTV_LP(B_{p, m}, 0)) <= max(p + 1, m + 1).
"""
import unittest

from mbt.graphs import path, star, broom, cycle
from mbt.bounds import d_plus_bound, ihtv_bound, eccentricity_bound
from mbt.jdd import (
    ihtv_lp_feasible, jdd_feasible, jdd_plus_feasible,
    compute_ihtv_lp, compute_jdd, compute_jdd_plus,
)


class TestFeasibilityBasic(unittest.TestCase):
    """Spot-check feasibility on tiny instances where the answer is known."""

    def test_path_p5_jdd(self):
        # tau(P_5, 0) = 4. JDD(k=4) feasible, JDD(k=3) infeasible.
        V, E = path(5)
        self.assertTrue(jdd_feasible(V, E, 0, 4))
        self.assertFalse(jdd_feasible(V, E, 0, 3))

    def test_star_jdd(self):
        # tau(K_{1, n-1}, center) = n - 1. JDD(k=n-1) feasible.
        V, E = star(5)
        self.assertTrue(jdd_feasible(V, E, 0, 4))
        self.assertFalse(jdd_feasible(V, E, 0, 3))

    def test_jdd_dominates_ihtv_lp(self):
        # JDD adds causality + binomial on top of IHTV_LP, so any k feasible
        # for JDD must be feasible for IHTV_LP.
        V, E = broom(3, 4)
        for k in range(3, 10):
            if jdd_feasible(V, E, 0, k):
                self.assertTrue(ihtv_lp_feasible(V, E, 0, k),
                                f"k={k}: JDD feasible but IHTV_LP infeasible")

    def test_jdd_plus_dominates_jdd(self):
        # JDD+ adds neighborhood-aggregated layer constraints on top of JDD.
        V, E = broom(3, 4)
        for k in range(3, 10):
            if jdd_plus_feasible(V, E, 0, k):
                self.assertTrue(jdd_feasible(V, E, 0, k),
                                f"k={k}: JDD+ feasible but JDD infeasible")


class TestBroomStrictImprovement(unittest.TestCase):
    """Theorem 4.6 (paper_v7): broom family witnesses strict improvement
    of JDD over max(d+, IHTV_LP). Specifically:

      (a) For every p >= 2 and m >= 3,
              JDD(B_{p,m}, 0) = tau(B_{p,m}, 0) = p + m
          and JDD - max(d+, IHTV_LP) >= 1.

      (b) Along the diagonal p = m, for every p >= 3,
              JDD(B_{p,p}, 0) = 2p
              d+(B_{p,p}, 0)    = p + 2
              IHTV_LP(B_{p,p}, 0) <= p + 1
          so the gap JDD - max(d+, IHTV_LP) = p - 2,
          which grows unboundedly with p.
    """

    # Strict-improvement regime: p >= 2 and m >= 3 (subset for unit-test speed).
    BROOM_PARAMS = [(2, 3), (2, 4), (2, 5), (3, 3), (3, 4), (3, 5),
                    (4, 3), (4, 4), (5, 3)]

    # Diagonal subfamily B_{p, p} witnessing unbounded gap.
    DIAGONAL_PARAMS = [3, 4, 5]

    def test_jdd_equals_tau_equals_p_plus_m(self):
        # JDD(B_{p, m}, 0) = p + m for the entire family.
        for p, m in self.BROOM_PARAMS + [(p, p) for p in self.DIAGONAL_PARAMS]:
            V, E = broom(p, m)
            jdd = compute_jdd(V, E, 0)
            self.assertEqual(jdd, p + m,
                             f"B_{{{p},{m}}}: expected JDD={p+m}, got {jdd}")

    def test_strict_gap_at_least_one(self):
        # For p >= 2, m >= 3: JDD - max(d+, IHTV_LP) >= 1.
        for p, m in self.BROOM_PARAMS:
            V, E = broom(p, m)
            jdd = compute_jdd(V, E, 0)
            d_plus = d_plus_bound(V, E, 0)
            ihtv_lp = compute_ihtv_lp(V, E, 0)
            classical = max(d_plus, ihtv_lp)
            gap = jdd - classical
            self.assertGreaterEqual(
                gap, 1,
                f"B_{{{p},{m}}}: gap {gap} < 1"
                f" (JDD={jdd}, d+={d_plus}, IHTV_LP={ihtv_lp})",
            )

    def test_diagonal_gap_equals_p_minus_2(self):
        # B_{p, p} for p >= 3: JDD = 2p, d+ = p+2, IHTV_LP <= p+1,
        # so gap = 2p - (p + 2) = p - 2.
        for p in self.DIAGONAL_PARAMS:
            V, E = broom(p, p)
            jdd = compute_jdd(V, E, 0)
            d_plus = d_plus_bound(V, E, 0)
            ihtv_lp = compute_ihtv_lp(V, E, 0)
            self.assertEqual(jdd, 2 * p)
            self.assertEqual(d_plus, p + 2,
                             f"B_{{{p},{p}}}: d+ = {d_plus} != p+2 = {p+2}")
            self.assertLessEqual(ihtv_lp, p + 1,
                                 f"B_{{{p},{p}}}: IHTV_LP = {ihtv_lp} > p+1 = {p+1}")
            self.assertEqual(jdd - max(d_plus, ihtv_lp), p - 2,
                             f"B_{{{p},{p}}}: gap should equal p-2 = {p-2}")


class TestValidityAsLowerBound(unittest.TestCase):
    """JDD, JDD+, IHTV_LP must all be <= tau on instances where tau is
    known by direct construction."""

    def test_path_p4(self):
        # tau(P_4, 0) = 3
        V, E = path(4)
        self.assertLessEqual(compute_ihtv_lp(V, E, 0), 3)
        self.assertLessEqual(compute_jdd(V, E, 0), 3)
        self.assertLessEqual(compute_jdd_plus(V, E, 0), 3)

    def test_cycle_c5(self):
        # tau(C_5, 0) = 3
        V, E = cycle(5)
        self.assertLessEqual(compute_ihtv_lp(V, E, 0), 3)
        self.assertLessEqual(compute_jdd(V, E, 0), 3)
        self.assertLessEqual(compute_jdd_plus(V, E, 0), 3)

    def test_broom_validity(self):
        # For B_{p, m} with p, m small, tau = p + m (Slater's recurrence on
        # the path-with-leaves tree). JDD bounds must be <= p + m.
        for p, m in [(2, 3), (3, 4)]:
            V, E = broom(p, m)
            tau = p + m
            self.assertLessEqual(compute_ihtv_lp(V, E, 0), tau)
            self.assertLessEqual(compute_jdd(V, E, 0), tau)
            self.assertLessEqual(compute_jdd_plus(V, E, 0), tau)


if __name__ == "__main__":
    unittest.main()
