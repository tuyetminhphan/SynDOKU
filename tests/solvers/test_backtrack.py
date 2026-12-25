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
    def test_mass_pruning_preserves_atom_balanced_assignments_after_scaling(self) -> None:
        problem = Problem.parse(
            reactions=["2A>>B"], molecular_formulas={"atom": "H", "molecule": "H2"}
        )
        result = BacktrackSolver(atom=AtomBalance()).solve(problem)
        self.assertEqual(result.solutions, [{"A": "atom", "B": "molecule"}])

    def setUp(self):
        self.problem = Problem.parse(
            reactions=["2A>>B"],
            molecular_formulas=["H2", "H4"],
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

        # Each solution maps every entity to a molecule candidate ID.
        pool_keys = set(self.problem.molecules)
        for sol in res.solutions:
            self.assertEqual(set(sol.keys()), set(self.problem.entities))
            for v in sol.values():
                self.assertIn(v, pool_keys)

        # One solution must match the provided ground-truth assignment.
        self.assertIn(self.ground_truth, res.solutions)
        self.assertEqual(
            res.info["max_assigned_entities"],
            len(self.problem.entities),
        )
        self.assertEqual(
            res.info["stats"]["max_assigned_entities"],
            len(self.problem.entities),
        )

    def test_logs_assigned_entity_progress(self):
        with self.assertLogs("syndoku.solvers.backtrack", level="INFO") as captured:
            self.solver.solve(self.problem, stop_at_first=True)

        messages = "\n".join(captured.output)
        self.assertIn("Assignment progress: 0/2 entities assigned", messages)
        self.assertIn("Assignment progress: 1/2 entities assigned", messages)
        self.assertIn("Assignment progress: 2/2 entities assigned", messages)

    def test_fixed_assignment_checks_for_an_atom_balanced_completion(self) -> None:
        """Find a completion for a valid pin and reject an incompatible pin."""
        compatible = self.solver.solve(
            self.problem, stop_at_first=True, fixed_assignment={"A": "H2"}
        )
        self.assertEqual(compatible.solutions, [self.ground_truth])

        incompatible = self.solver.solve(
            self.problem, stop_at_first=True, fixed_assignment={"A": "H4"}
        )
        self.assertEqual(incompatible.solutions, [])

    def test_fixed_assignment_preserves_entity_labels_under_symmetry(self) -> None:
        """Keep the supplied labeling when equivalent entities can be swapped."""
        problem = Problem.parse(
            reactions=["A + B >> C"],
            molecular_formulas={"m1": "H2", "m2": "H2", "m3": "H4"},
        )
        result = self.solver.solve(
            problem, stop_at_first=True, fixed_assignment={"A": "m2"}
        )

        self.assertEqual(result.solutions, [{"A": "m2", "B": "m1", "C": "m3"}])
        self.assertEqual(self.solver.last_analysis.symmetry_orbits, ())
        self.solver.solve(problem, stop_at_first=True)
        self.assertTrue(self.solver.last_analysis.symmetry_orbits)

    def test_fixed_assignment_rejects_invalid_input(self) -> None:
        """Reject unknown labels, unknown IDs, and repeated use of one ID."""
        cases = (
            ({"Z": "H2"}, "Unknown entity"),
            ({"A": "H8"}, "Unknown candidate"),
            ({"A": "H2", "B": "H2"}, "fixed to multiple entities"),
        )
        for fixed, message in cases:
            with self.subTest(fixed=fixed), self.assertRaisesRegex(ValueError, message):
                self.solver.solve(self.problem, fixed_assignment=fixed)

    def test_coupled_swaps_preserve_every_solution_class(self) -> None:
        """Return one representative for each simultaneous pair swap."""
        problem = Problem.parse(
            reactions=["A >> C", "B >> D", "C + D >> A + B"],
            molecular_structures=["CCCCO", "CCC(C)O", "CC(C)CO", "CC(C)(C)O"],
        )

        def symmetry_class(solution: dict[str, str]) -> tuple[str, ...]:
            """Choose the smaller tuple under the two valid permutations."""
            original = tuple(solution[entity_label] for entity_label in "ABCD")
            swapped = tuple(solution[entity_label] for entity_label in "BADC")
            return min(original, swapped)

        baseline = BacktrackSolver(
            atom=AtomBalance(), sbds=False, sbdd=False, lex_leader=False
        ).solve(problem)
        expected_classes = {symmetry_class(solution) for solution in baseline.solutions}
        self.assertEqual(len(baseline.solutions), 24)
        self.assertEqual(len(expected_classes), 12)

        for options in (
            {},
            {"sbds": False, "sbdd": False, "lex_leader": True},
            {"sbds": False, "sbdd": True, "lex_leader": False},
        ):
            with self.subTest(options=options):
                solver = BacktrackSolver(atom=AtomBalance(), **options)
                result = solver.solve(problem, traces=True)
                self.assertEqual(len(result.solutions), 12)
                self.assertEqual(
                    {symmetry_class(solution) for solution in result.solutions},
                    expected_classes,
                )
                self.assertTrue(
                    any(
                        trace.event == "automorphism_order"
                        and len(trace.assignment) < len(problem.entities)
                        for trace in solver.last_traces
                    )
                )
                self.assertTrue(
                    all(solution["A"] < solution["B"] for solution in result.solutions)
                )

    def test_directed_cycle_uses_rotations_without_reflections(self) -> None:
        """Keep two rotational classes when no individual swap is valid."""
        problem = Problem.parse(
            reactions=["A >> B", "B >> C", "C >> A"],
            molecular_formulas={"m1": "H2", "m2": "H2", "m3": "H2"},
        )
        result = self.solver.solve(problem)

        self.assertCountEqual(
            result.solutions,
            [
                {"A": "m1", "B": "m2", "C": "m3"},
                {"A": "m1", "B": "m3", "C": "m2"},
            ],
        )

    def test_nonconservative_network_terminates_before_search(self) -> None:
        """Verify that the early exit reports its reason without starting search."""
        problem = Problem.parse(
            reactions=["A >> B + C", "A >> C"],
            molecular_formulas=["H2", "H4", "H6"],
        )
        self.solver.solve(self.problem)
        self.assertIsNotNone(self.solver.last_analysis)

        with (
            patch("syndoku.solvers.backtrack.SearchState.initial") as initial,
            self.assertLogs("syndoku.solvers.backtrack", level="INFO") as logs,
        ):
            result = self.solver.solve(problem, traces=True)
            initial.assert_not_called()

        self.assertEqual(result.solutions, [])
        self.assertEqual(result.info["termination"], "nonconservative_network")
        self.assertEqual(result.info["stats"]["nodes"], 0)
        self.assertEqual(result.info["stats"]["domain_pruner_calls"], 0)
        self.assertIsNone(self.solver.last_analysis)
        reason = result.info["termination_reason"]
        self.assertIn("No strictly positive entity masses", reason)
        self.assertIn(reason, "\n".join(logs.output))
        self.assertEqual(result.info["trace_count"], 1)
        (trace,) = self.solver.last_traces
        self.assertEqual(trace.event, result.info["termination"])
        self.assertEqual(trace.reason, reason)
        self.assertIs(trace.result, False)

        result = self.solver.solve(problem)
        self.assertNotIn("trace_count", result.info)
        self.assertEqual(self.solver.last_traces, [])

    def test_closed_domain_template_propagation_preserves_solution(self):
        problem = Problem.parse(
            reactions=["A>>B"],
            molecular_structures=["C", "N"],
            rules={"T": "[C:1]>>[N:1]"},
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
