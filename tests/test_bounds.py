"""Tests for combinatorial lower bounds."""
import unittest
from mbt.graphs import (
    path, cycle, star, complete, hypercube, harary,
    cube_connected_cycles,
)
from mbt.bounds import (
    eccentricity_bound, log_bound, ihtv_bound, d_plus_bound, best_bound,
)


class TestEccentricityBound(unittest.TestCase):

    def test_path(self):
        self.assertEqual(eccentricity_bound(*path(5), 0), 4)

    def test_star(self):
        self.assertEqual(eccentricity_bound(*star(5), 0), 1)

    def test_complete(self):
        self.assertEqual(eccentricity_bound(*complete(5), 0), 1)


class TestLogBound(unittest.TestCase):

    def test_powers_of_two(self):
        self.assertEqual(log_bound(list(range(8)), [], 0), 3)
        self.assertEqual(log_bound(list(range(16)), [], 0), 4)

    def test_off_powers(self):
        self.assertEqual(log_bound(list(range(7)), [], 0), 3)  # ceil(log2 7) = 3


class TestIHTVBound(unittest.TestCase):

    def test_star_tight(self):
        # IHTV(K_{1,n-1}, centre) = n - 1
        self.assertEqual(ihtv_bound(*star(5), 0), 4)
        self.assertEqual(ihtv_bound(*star(8), 0), 7)

    def test_path(self):
        self.assertEqual(ihtv_bound(*path(5), 0), 4)

    def test_hypercube(self):
        # IHTV(Q_3, *) = 3
        self.assertEqual(ihtv_bound(*hypercube(3), 0), 3)


class TestDPlusBound(unittest.TestCase):

    def test_path(self):
        # d+(P_n, endpoint) = n - 1
        self.assertEqual(d_plus_bound(*path(5), 0), 4)

    def test_star(self):
        # d+(K_{1, n-1}, centre) = ceil(log2 n) (Haugland Table 1)
        self.assertEqual(d_plus_bound(*star(8), 0), 3)
        self.assertEqual(d_plus_bound(*star(5), 0), 3)  # ceil(log2 5) = 3

    def test_hypercube(self):
        self.assertEqual(d_plus_bound(*hypercube(3), 0), 3)


class TestBestBound(unittest.TestCase):

    def test_consistency(self):
        # best_bound should equal max of the four bounds.
        for builder, src in [(lambda: path(5), 0), (lambda: cycle(6), 0),
                              (lambda: star(7), 0), (lambda: hypercube(3), 0),
                              (lambda: harary(4, 10), 0),
                              (lambda: cube_connected_cycles(3), (0, 0))]:
            V, E = builder()
            best = best_bound(V, E, src)
            bounds = [
                eccentricity_bound(V, E, src),
                log_bound(V, E, src),
                ihtv_bound(V, E, src) or 0,
                d_plus_bound(V, E, src),
            ]
            self.assertEqual(best, max(bounds))


if __name__ == "__main__":
    unittest.main()
