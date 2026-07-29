"""Tests for :mod:`syndoku.solvers.backtrack`."""

import logging
import unittest
from unittest.mock import patch

from syndoku.solvers.backtrack import BacktrackSolver
from syndoku.validation.atom_balance import AtomBalance
from syndoku.validation.base import Constraint
from syndoku.models.problem import Problem
from syndoku.templates.backend import (
    CompositeReactionBackend,
    ReactionBackend,
    SynReactorBackend,
)


class _OneWayBackend(ReactionBackend):
    def apply(self, rule, reactants, direction="forward"):
        if direction == "forward" and tuple(reactants) == ("C",):
            return {("N",)}
        return set()


class _MatchingTemplateConstraint(Constraint):
    name = "TemplateValidation"

    def check(self, reaction, assignment, rxn2temp, **kwargs):
        return assignment.get("A") == "C" and assignment.get("B") == "N"


class _StaticBackend(ReactionBackend):
    def __init__(self, outputs):
        self.outputs = set(outputs)

    def apply(self, rule, reactants, direction="forward"):
        return set(self.outputs)


class TestBacktrackSolver(unittest.TestCase):
    def setUp(self):
        self.problem = Problem.parse(
            reactions=["2A>>B"],
            fpool=["H2", "H4"],
            detect_symmetry=False,
        )
        self.ground_truth = {"A": "H2", "B": "H4"}
        self.solver = BacktrackSolver(atom=AtomBalance())

    def test_ground_truth(self):
        """The provided ground-truth problem should admit >=1 solution."""
        res = self.solver.solve(self.problem, stop_at_first=False)

        # solver backend and info presence
        self.assertEqual(res.backend, "backtrack")
        self.assertIn("solution_count", res.info)

        # Expect at least one solution for the ground truth instance
        self.assertGreaterEqual(res.info["solution_count"], 1)
        self.assertGreaterEqual(len(res.solutions), 1)

        # Each solution must map each letter to a pool key present in fpool.
        pool_keys = set(self.problem.fpool.keys())
        for sol in res.solutions:
            self.assertEqual(set(sol.keys()), set(self.problem.letters))
            for v in sol.values():
                self.assertIn(v, pool_keys)

        # Ensure that one of the found solutions matches the provided ground-truth assignment.
        self.assertIn(self.ground_truth, res.solutions)
        self.assertEqual(
            res.info["max_assigned_species"],
            len(self.problem.letters),
        )
        self.assertEqual(
            res.info["stats"]["max_assigned_species"],
            len(self.problem.letters),
        )

    def test_logs_assigned_species_progress(self):
        with self.assertLogs("syndoku.solvers.backtrack", level="INFO") as captured:
            self.solver.solve(self.problem, stop_at_first=True)

        messages = "\n".join(captured.output)
        self.assertIn("Assignment progress: 0/2 species assigned", messages)
        self.assertIn("Assignment progress: 1/2 species assigned", messages)
        self.assertIn("Assignment progress: 2/2 species assigned", messages)

    def test_closed_domain_template_propagation_preserves_solution(self):
        problem = Problem.parse(
            reactions=["A>>B"],
            spool=["C", "N"],
            tpool={"T": "[C:1]>>[N:1]"},
            detect_symmetry=False,
        )
        common = dict(
            temp=_MatchingTemplateConstraint(),
            io=False,
            mass=False,
            sbds=False,
            sbdd=False,
            lex_leader=False,
            rule_backend=_OneWayBackend(),
        )

        baseline = BacktrackSolver(
            **common,
            propagate_temp=False,
        ).solve(problem)
        optimized = BacktrackSolver(
            **common,
            propagate_temp=True,
        ).solve(problem)

        expected = [{"A": "C", "B": "N"}]
        self.assertEqual(baseline.solutions, expected)
        self.assertEqual(optimized.solutions, expected)
        self.assertTrue(optimized.info["propagate_temp"])
        self.assertGreater(
            optimized.info["stats"]["rule_propagation_events"],
            0,
        )
        self.assertLess(
            optimized.info["stats"]["full_reaction_failures"],
            baseline.info["stats"]["full_reaction_failures"],
        )

    def test_composite_backend_unions_member_outputs(self):
        backend = CompositeReactionBackend(
            (
                _StaticBackend({("C",)}),
                _StaticBackend({("N",)}),
            )
        )
        self.assertEqual(
            backend.apply("rule", ("C",)),
            {("C",), ("N",)},
        )

    def test_synreactor_lazy_mapping_info_is_suppressed(self):
        disable_levels = []

        class _LazySynReactor:
            def __init__(self, **kwargs):
                pass

            @property
            def smarts_list(self):
                disable_levels.append(logging.root.manager.disable)
                return []

        previous_disable = logging.root.manager.disable
        with (
            patch(
                "syndoku.templates.backend.SynReactor",
                _LazySynReactor,
            ),
            patch(
                "syndoku.templates.backend.canonicalize_many",
                return_value=("C",),
            ),
        ):
            output = SynReactorBackend(suppress_info=True).apply(
                "[C:1]>>[C:1]",
                ("C",),
            )

        self.assertEqual(output, set())
        self.assertEqual(disable_levels, [logging.INFO])
        self.assertEqual(logging.root.manager.disable, previous_disable)


if __name__ == "__main__":
    unittest.main()
