"""Tests for the disjunctive cut."""
import unittest
from mbt.graphs import path, cycle, star, hypercube, harary
from mbt.disjunctive import first_call_branch_lp, disjunctive_test, disjunctive_lower_bound


class TestFirstCallBranch(unittest.TestCase):

    def test_star_branch(self):
        # K_{1,3}: branch on any leaf gives LP value < 3 for r < 3.
        V, E = star(4)
        # r=3 with first call to v=1: source then informs v=2 at r=2 and v=3 at r=3.
        val = first_call_branch_lp(V, E, 0, r=3, fix_neighbor=1)
        self.assertEqual(val, 3)
        # r=2: only 2 sends possible; not all leaves informed.
        val2 = first_call_branch_lp(V, E, 0, r=2, fix_neighbor=1)
        self.assertLess(val2, 3)

    def test_path_branch(self):
        # P_3 source 0: tau=2. Branch on v=1: must succeed at r=2.
        V, E = path(3)
        val = first_call_branch_lp(V, E, 0, r=2, fix_neighbor=1)
        self.assertEqual(val, 2)


class TestDisjunctiveTest(unittest.TestCase):

    def test_star(self):
        V, E = star(5)
        # tau = 4. At r=4, max branch should achieve 4.
        max_val, _ = disjunctive_test(V, E, 0, r=4)
        self.assertEqual(max_val, 4)
        # At r=3, should be < 4.
        max_val, _ = disjunctive_test(V, E, 0, r=3)
        self.assertLess(max_val, 4)

    def test_cycle_symmetry(self):
        # C_5: all branches give the same value by symmetry.
        V, E = cycle(5)
        max_val, per_branch = disjunctive_test(V, E, 0, r=3)
        vals = [v for _, v in per_branch if v is not None]
        # All branch values should be equal.
        if len(vals) > 1:
            for v in vals:
                self.assertAlmostEqual(v, vals[0], places=4)


class TestDisjunctiveLowerBound(unittest.TestCase):

    def test_path(self):
        V, E = path(5)
        lb = disjunctive_lower_bound(V, E, 0, lb_start=1, ub_cap=10)
        self.assertEqual(lb, 4)

    def test_star(self):
        V, E = star(5)
        lb = disjunctive_lower_bound(V, E, 0, lb_start=1, ub_cap=10)
        self.assertEqual(lb, 4)


if __name__ == "__main__":
    unittest.main()
