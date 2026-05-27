"""Tests for graph builders and utilities."""
import unittest
import math
from mbt.graphs import (
    adjacency, bfs_distance, eccentricity, is_connected,
    greedy_broadcast_time, path, cycle, star, complete, hypercube,
    de_bruijn, shuffle_exchange, harary, cube_connected_cycles,
    watts_strogatz, random_geometric, broom,
)


class TestBasicBuilders(unittest.TestCase):

    def test_path(self):
        V, E = path(5)
        self.assertEqual(len(V), 5)
        self.assertEqual(len(E), 4)
        self.assertTrue(is_connected(V, E))

    def test_cycle(self):
        V, E = cycle(6)
        self.assertEqual(len(V), 6)
        self.assertEqual(len(E), 6)
        N = adjacency(V, E)
        for v in V:
            self.assertEqual(len(N[v]), 2)

    def test_star(self):
        V, E = star(5)
        N = adjacency(V, E)
        self.assertEqual(len(N[0]), 4)
        for i in range(1, 5):
            self.assertEqual(len(N[i]), 1)

    def test_complete(self):
        V, E = complete(4)
        N = adjacency(V, E)
        for v in V:
            self.assertEqual(len(N[v]), 3)

    def test_hypercube(self):
        V, E = hypercube(3)
        self.assertEqual(len(V), 8)
        self.assertEqual(len(E), 12)
        N = adjacency(V, E)
        for v in V:
            self.assertEqual(len(N[v]), 3)


class TestSpecialBuilders(unittest.TestCase):

    def test_de_bruijn(self):
        V, E = de_bruijn(3)
        self.assertEqual(len(V), 8)
        self.assertTrue(is_connected(V, E))

    def test_shuffle_exchange(self):
        V, E = shuffle_exchange(3)
        self.assertEqual(len(V), 8)
        self.assertTrue(is_connected(V, E))

    def test_harary(self):
        V, E = harary(4, 10)
        self.assertEqual(len(V), 10)
        # Harary H_{4, n} is 4-regular
        N = adjacency(V, E)
        for v in V:
            self.assertEqual(len(N[v]), 4)

    def test_cube_connected_cycles(self):
        V, E = cube_connected_cycles(3)
        self.assertEqual(len(V), 24)
        # CCC_n is 3-regular
        N = adjacency(V, E)
        for v in V:
            self.assertEqual(len(N[v]), 3)

    def test_watts_strogatz(self):
        V, E = watts_strogatz(10, 4)
        self.assertEqual(len(V), 10)
        N = adjacency(V, E)
        for v in V:
            self.assertEqual(len(N[v]), 4)

    def test_random_geometric(self):
        V, E = random_geometric(20, seed=42)
        self.assertEqual(len(V), 20)

    def test_broom_structure(self):
        # B_{3, 4}: path 0-1-2-3 plus 4 leaves attached to 3
        V, E = broom(3, 4)
        self.assertEqual(len(V), 3 + 1 + 4)
        self.assertEqual(len(E), 3 + 4)
        N = adjacency(V, E)
        # Hub (vertex p = 3) has degree 1 (path neighbor) + 4 (leaves) = 5
        self.assertEqual(len(N[3]), 5)
        # Source (vertex 0) is a leaf of the handle
        self.assertEqual(len(N[0]), 1)
        # Each appended leaf has degree 1
        for leaf in range(4, 8):
            self.assertEqual(len(N[leaf]), 1)
        self.assertTrue(is_connected(V, E))

    def test_broom_eccentricity(self):
        # ecc(0) = p + 1 in B_{p, m}: longest path is 0 -> ... -> p -> leaf
        for p in range(1, 5):
            for m in range(1, 5):
                V, E = broom(p, m)
                self.assertEqual(eccentricity(V, E, 0), p + 1)


class TestDistances(unittest.TestCase):

    def test_path_distance(self):
        V, E = path(5)
        d = bfs_distance(V, E, 0)
        for i in range(5):
            self.assertEqual(d[i], i)

    def test_star_distance(self):
        V, E = star(5)
        d = bfs_distance(V, E, 0)
        self.assertEqual(d[0], 0)
        for i in range(1, 5):
            self.assertEqual(d[i], 1)

    def test_eccentricity(self):
        self.assertEqual(eccentricity(*path(5), 0), 4)
        self.assertEqual(eccentricity(*cycle(6), 0), 3)
        self.assertEqual(eccentricity(*star(5), 0), 1)
        self.assertEqual(eccentricity(*hypercube(3), 0), 3)


class TestGreedy(unittest.TestCase):

    def test_path(self):
        # tau(P_5, 0) = 4
        V, E = path(5)
        self.assertEqual(greedy_broadcast_time(V, E, 0), 4)

    def test_star(self):
        # tau(K_{1,4}, 0) = 4
        V, E = star(5)
        self.assertEqual(greedy_broadcast_time(V, E, 0), 4)

    def test_hypercube(self):
        # tau(Q_3, 0) = 3
        V, E = hypercube(3)
        self.assertLessEqual(greedy_broadcast_time(V, E, 0), 3)


if __name__ == "__main__":
    unittest.main()
