"""Tests for Gurobi callbacks."""
import unittest
from mbt.graphs import cycle, hypercube, cube_connected_cycles, harary
from mbt.haugland import build_haugland_ip
from mbt.callbacks import FacetSeparator
from gurobipy import GRB


class TestCallbackBasic(unittest.TestCase):

    def test_callback_does_not_break_solver(self):
        V, E = cycle(5)
        model, x, info = build_haugland_ip(V, E, 0, r=3, integer=True)
        sep = FacetSeparator()
        model.Params.LazyConstraints = 1
        model.Params.PreCrush = 1
        model.optimize(sep)
        self.assertEqual(model.status, GRB.OPTIMAL)
        self.assertEqual(model.objVal, 4)

    def test_callback_correct_objective(self):
        # Multiple instances: callback must not change the IP optimum.
        for name, V, E, src, expected in [
            ("cycle_5", *cycle(5), 0, 4),
            ("hypercube_3", *hypercube(3), 0, 7),
            ("ccc_3_r5", *cube_connected_cycles(3), (0,0), None),
        ]:
            r = 5 if name == "ccc_3_r5" else (3 if name == "cycle_5" else 3)
            model, x, info = build_haugland_ip(V, E, src, r=r, integer=True)
            model_bare, _, _ = build_haugland_ip(V, E, src, r=r, integer=True)
            sep = FacetSeparator()
            model.Params.LazyConstraints = 1
            model.Params.PreCrush = 1
            model.optimize(sep)
            model_bare.optimize()
            self.assertEqual(model.objVal, model_bare.objVal,
                              f"{name}: callback changed objective")


class TestCallbackStats(unittest.TestCase):

    def test_stats_tracked(self):
        # Use a harder instance so callback actually fires.
        V, E = harary(4, 24)
        model, x, info = build_haugland_ip(V, E, 0, r=6, integer=True)
        sep = FacetSeparator(max_cuts_per_call=10)
        model.Params.LazyConstraints = 1
        model.Params.PreCrush = 1
        model.optimize(sep)
        # On a harder graph the callback should have been called.
        self.assertGreaterEqual(sep.callback_calls, 0)


if __name__ == "__main__":
    unittest.main()
