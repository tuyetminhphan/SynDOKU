"""Tests for :mod:`syndoku.solvers.partial`."""

import inspect
import unittest

from syndoku.models.problem import Problem
from syndoku.solvers.factory import make_solver
from syndoku.solvers.backtrack import BacktrackSolver
from syndoku.solvers.exhaustive import ExhaustiveSolver
from syndoku.solvers.partial import PartialSolver
from syndoku.solvers.milp import MILPSolver


class TestPartialSolver(unittest.TestCase):
    def test_solvers_expose_atom_and_temp_validators(self):
        for solver_type in (
            BacktrackSolver,
            PartialSolver,
            MILPSolver,
            ExhaustiveSolver,
        ):
            parameters = inspect.signature(solver_type).parameters
            self.assertIn("atom", parameters)
            self.assertIn("temp", parameters)
            self.assertNotIn("constraints", parameters)

    def test_unknown_options_are_not_in_standard_backtracker_api(self):
        parameters = inspect.signature(BacktrackSolver).parameters

        for name in (
            "allow_unknown",
            "unknown_token",
            "allow_generated",
            "allow_rule_gaps",
            "stop_when_frontier_exhausted",
            "invert_template",
            "map_backwards",
        ):
            self.assertNotIn(name, parameters)

        self.assertIn("propagate_temp", parameters)
        self.assertIn("rule_backend", parameters)

    def test_factory_builds_partial_solver(self):
        solver = make_solver("partial")

        self.assertIsInstance(solver, PartialSolver)
        self.assertTrue(solver.allow_unknown)

    def test_partial_solver_uses_distinct_backend_name(self):
        problem = Problem.parse(
            reactions=["A>>A"],
            fpool=["H2"],
            detect_symmetry=False,
        )
        result = PartialSolver(
            mass=False,
            io=False,
        ).solve(problem, stop_at_first=True)

        self.assertEqual(result.backend, "partial")
        self.assertEqual(len(result.solutions), 1)


if __name__ == "__main__":
    unittest.main()
