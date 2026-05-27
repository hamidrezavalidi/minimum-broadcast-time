"""Tests for Haugland's IP formulation."""
import unittest
from mbt.graphs import (
    path, cycle, star, hypercube, harary, cube_connected_cycles,
)
from mbt.haugland import build_arc_set, build_haugland_ip, solve_at_r


class TestArcSet(unittest.TestCase):

    def test_path_arcs(self):
        # P_4 source 0: arcs should be (0,1), (1,2), (2,3) only.
        V, E = path(4)
        A = build_arc_set(V, E, 0)
        self.assertIn((0, 1), A)
        self.assertIn((1, 2), A)
        self.assertIn((2, 3), A)
        # The reverse arcs are excluded because there's no path
        # from source 0 to v=1 avoiding u=2, etc.
        # Actually (2, 1) needs path from 0 to 2 avoiding 1: not possible in a path.
        self.assertNotIn((2, 1), A)

    def test_cycle_arcs(self):
        # C_5 source 0: most arcs in both directions.
        V, E = cycle(5)
        A = build_arc_set(V, E, 0)
        # (1, 2) valid: 0 -> 1 (avoiding 2)
        self.assertIn((1, 2), A)
        # (2, 1) valid: 0 -> 4 -> 3 -> 2 (avoiding 1)
        self.assertIn((2, 1), A)


class TestSolveAtR(unittest.TestCase):

    def test_path(self):
        # P_4 source 0: tau = 3.
        V, E = path(4)
        val, status, _ = solve_at_r(V, E, 0, r=3, integer=True)
        self.assertEqual(val, 3)
        val, status, _ = solve_at_r(V, E, 0, r=2, integer=True)
        self.assertLess(val, 3)

    def test_cycle(self):
        V, E = cycle(5)
        val, _, _ = solve_at_r(V, E, 0, r=3, integer=True)
        self.assertEqual(val, 4)

    def test_star(self):
        # K_{1, 4}: tau = 4.
        V, E = star(5)
        val, _, _ = solve_at_r(V, E, 0, r=4, integer=True)
        self.assertEqual(val, 4)
        val, _, _ = solve_at_r(V, E, 0, r=3, integer=True)
        self.assertLess(val, 4)

    def test_hypercube(self):
        # Q_3: tau = 3.
        V, E = hypercube(3)
        val, _, _ = solve_at_r(V, E, 0, r=3, integer=True)
        self.assertEqual(val, 7)

    def test_lp_relaxation_bounds_ip(self):
        # LP relaxation value >= IP value.
        V, E = star(6)
        ip_val, _, _ = solve_at_r(V, E, 0, r=4, integer=True)
        lp_val, _, _ = solve_at_r(V, E, 0, r=4, integer=False)
        self.assertGreaterEqual(lp_val + 1e-6, ip_val)


if __name__ == "__main__":
    unittest.main()
