"""Integration tests for the full solver pipeline."""
import unittest
from mbt.graphs import (
    path, cycle, star, hypercube, harary, cube_connected_cycles,
    de_bruijn, shuffle_exchange, watts_strogatz,
)
from mbt.solver import solve


# Known tau values from the literature (Ivanova et al. 2023 + standard analysis)
KNOWN_TAU = {
    "P_4_0": (path(4), 0, 3),
    "P_5_0": (path(5), 0, 4),
    "C_4_0": (cycle(4), 0, 2),
    "C_5_0": (cycle(5), 0, 3),
    "C_6_0": (cycle(6), 0, 3),
    "K1_3_0": (star(4), 0, 3),
    "K1_4_0": (star(5), 0, 4),
    "Q_3_0": (hypercube(3), 0, 3),
    "Q_4_0": (hypercube(4), 0, 4),
    "dB(2,3)_0": (de_bruijn(3), 0, 4),
    "SE_3_0": (shuffle_exchange(3), 0, 5),
    "H_4_10_0": (harary(4, 10), 0, 4),
    "H_4_16_0": (harary(4, 16), 0, 5),
    "CCC_3_0": (cube_connected_cycles(3), (0, 0), 6),
    "WS_10_4_0": (watts_strogatz(10, 4), 0, 4),
}


class TestSolverCorrectness(unittest.TestCase):

    def test_known_tau_values(self):
        for name, ((V, E), source, expected_tau) in KNOWN_TAU.items():
            r = solve(V, E, source, ip_time_limit=120)
            self.assertEqual(r.tau, expected_tau,
                              f"{name}: expected tau={expected_tau}, got tau={r.tau}")


class TestSolverOptions(unittest.TestCase):

    def test_without_disjunctive(self):
        V, E = cycle(5)
        r1 = solve(V, E, 0, use_disjunctive=False)
        r2 = solve(V, E, 0, use_disjunctive=True)
        self.assertEqual(r1.tau, r2.tau)

    def test_without_callback(self):
        V, E = harary(4, 10)
        r1 = solve(V, E, 0, use_facet_callback=False)
        r2 = solve(V, E, 0, use_facet_callback=True)
        self.assertEqual(r1.tau, r2.tau)

    def test_consistent_under_all_options(self):
        V, E = hypercube(3)
        configs = [
            dict(use_disjunctive=False, use_facet_callback=False),
            dict(use_disjunctive=True, use_facet_callback=False),
            dict(use_disjunctive=False, use_facet_callback=True),
            dict(use_disjunctive=True, use_facet_callback=True),
        ]
        taus = []
        for cfg in configs:
            r = solve(V, E, 0, **cfg)
            taus.append(r.tau)
        # All should agree.
        self.assertEqual(len(set(taus)), 1)


if __name__ == "__main__":
    unittest.main()
