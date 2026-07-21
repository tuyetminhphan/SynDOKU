import unittest
from syndoku.Solver.solver_backtrack_disjoint_edited import BacktrackSolver
from syndoku.Constraint.atom_balance import AtomBalance
from syndoku.Constraint.base import Constraint
from syndoku.Opt.problem import Problem
from syndoku.TempConstraint.backend import (
    CompositeReactionBackend,
    ReactionBackend,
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
            build_mass_poset=False,
        )
        self.ground_truth = {"A": "H2", "B": "H4"}
        self.solver = BacktrackSolver(constraints=[AtomBalance()])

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

    def test_closed_domain_template_propagation_preserves_solution(self):
        problem = Problem.parse(
            reactions=["A>>B"],
            spool=["C", "N"],
            tpool={"T": "[C:1]>>[N:1]"},
            detect_symmetry=False,
            build_mass_poset=False,
        )
        common = dict(
            constraints=[_MatchingTemplateConstraint()],
            use_weighted_degree=False,
            io_pruning=False,
            use_mass_pruning=False,
            split_merge_pruning=False,
            use_poset_pruning=False,
            use_range_pruning=False,
            use_symmetry_no_good=False,
            use_symmetry_dominance=False,
            use_symmetry_lex_leader=False,
            rule_backend=_OneWayBackend(),
        )

        baseline = BacktrackSolver(
            **common,
            use_template_propagation=False,
        ).solve(problem)
        optimized = BacktrackSolver(
            **common,
            use_template_propagation=True,
        ).solve(problem)

        expected = [{"A": "C", "B": "N"}]
        self.assertEqual(baseline.solutions, expected)
        self.assertEqual(optimized.solutions, expected)
        self.assertTrue(optimized.info["template_propagation"])
        self.assertGreater(
            optimized.info["stats"]["rule_propagation_events"],
            0,
        )
        self.assertLess(
            optimized.info["stats"]["full_reaction_failures"],
            baseline.info["stats"]["full_reaction_failures"],
        )

    def test_io_selector_bonus_follows_io_pruning_by_default(self):
        self.assertFalse(
            BacktrackSolver(
                constraints=[AtomBalance()],
                io_pruning=False,
            ).use_io_selector_bonus
        )
        self.assertTrue(
            BacktrackSolver(
                constraints=[AtomBalance()],
                io_pruning=True,
            ).use_io_selector_bonus
        )
        self.assertFalse(
            BacktrackSolver(
                constraints=[AtomBalance()],
                io_pruning=True,
                use_io_selector_bonus=False,
            ).use_io_selector_bonus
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


if __name__ == "__main__":
    unittest.main()
