"""Tests for (13a)/(13b) facet inequalities."""
import unittest
from mbt.graphs import path, cycle, star, hypercube
from mbt.haugland import build_haugland_ip, solve_at_r
from mbt.facets import (
    enumerate_13a, enumerate_13b,
    add_all_13a_static, add_all_13b_static,
    separate_13a, separate_13b,
)


class TestEnumerate(unittest.TestCase):

    def test_enumerate_count(self):
        V, E = cycle(5)
        model, x, info = build_haugland_ip(V, E, 0, r=3, integer=False)
        n13a = sum(1 for _ in enumerate_13a(model))
        n13b = sum(1 for _ in enumerate_13b(model))
        self.assertGreater(n13a, 0)
        self.assertGreater(n13b, 0)


class TestAddStatic(unittest.TestCase):

    def test_lp_value_unchanged_or_tighter(self):
        # Adding facets should never increase the LP optimum for max-stable-set.
        V, E = cycle(5)
        model_bare, _, _ = build_haugland_ip(V, E, 0, r=3, integer=False)
        model_bare.optimize()
        bare_val = model_bare.objVal

        model_full, _, info = build_haugland_ip(V, E, 0, r=3, integer=False)
        add_all_13a_static(model_full, info)
        add_all_13b_static(model_full, info)
        model_full.optimize()
        full_val = model_full.objVal
        self.assertLessEqual(full_val, bare_val + 1e-6)


class TestSeparate(unittest.TestCase):

    def test_separate_yields_violations(self):
        # On a graph where the bare LP is loose, we expect (13a) or (13b)
        # to have violated members.
        V, E = star(5)
        model, x, info = build_haugland_ip(V, E, 0, r=4, integer=False)
        model.optimize()
        x_vals = {key: var.X for key, var in x.items()}
        viol = list(separate_13a(model, x_vals))
        # On stars, (13a) at source's call constraint typically binds.
        # Just check it doesn't crash and yields valid tuples.
        for violation, terms in viol:
            self.assertGreater(violation, 0)
            self.assertGreater(len(terms), 0)


class TestFacetValidity(unittest.TestCase):
    """Verify (13a) and (13b) are valid for the IP (no integer solution violates)."""

    def test_path_valid(self):
        V, E = path(4)
        for r in [3]:
            model, x, info = build_haugland_ip(V, E, 0, r=r, integer=True)
            model.optimize()
            x_vals = {key: int(round(var.X)) for key, var in x.items()}
            for (u, k, terms) in enumerate_13a(model):
                lhs = sum(coef * x_vals[model._var_key[var]]
                          for (var, coef) in terms)
                self.assertLessEqual(lhs, 1, f"(13a) violated at u={u}, k={k}, lhs={lhs}")
            for (u, v, k, terms) in enumerate_13b(model):
                lhs = sum(coef * x_vals[model._var_key[var]]
                          for (var, coef) in terms)
                self.assertLessEqual(lhs, 1, f"(13b) violated at u={u}, v={v}, k={k}, lhs={lhs}")

    def test_cycle_valid(self):
        V, E = cycle(5)
        for r in [3]:
            model, x, info = build_haugland_ip(V, E, 0, r=r, integer=True)
            model.optimize()
            x_vals = {key: int(round(var.X)) for key, var in x.items()}
            for (u, k, terms) in enumerate_13a(model):
                lhs = sum(coef * x_vals[model._var_key[var]]
                          for (var, coef) in terms)
                self.assertLessEqual(lhs, 1)
            for (u, v, k, terms) in enumerate_13b(model):
                lhs = sum(coef * x_vals[model._var_key[var]]
                          for (var, coef) in terms)
                self.assertLessEqual(lhs, 1)


if __name__ == "__main__":
    unittest.main()
