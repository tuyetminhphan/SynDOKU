"""Tests for :mod:`syndoku.solvers.milp`."""

import importlib.util
import unittest

from syndoku.validation.atom_balance import AtomBalance
from syndoku.chem.reaction import Reaction
from syndoku.models.problem import Problem
from syndoku.models.problem_analysis import ProblemAnalyzer
from syndoku.solvers.factory import make_solver
from syndoku.solvers.exhaustive import ExhaustiveSolver
from syndoku.solvers.milp import MILPSolver, _ExactValidationOutcome


@unittest.skipUnless(
    importlib.util.find_spec("pulp") is not None,
    "PuLP is required for MILP solver tests",
)
class TestMILPSolver(unittest.TestCase):
    def setUp(self):
        self.problem = Problem.parse(
            reactions=["A+B>>C"],
            molecular_formulas=["H2", "H4", "H6"],
        )

    def test_factory_returns_working_milp_solver(self):
        solver = make_solver(
            "milp",
            atom=AtomBalance(),
            lex_leader=False,
            use_orbit_invariant_nogoods=False,
            sbdd=False,
        )
        result = solver.solve(self.problem)

        self.assertEqual(result.backend, "milp")
        self.assertEqual(
            {tuple(solution.items()) for solution in result.solutions},
            {
                (("A", "H2"), ("B", "H4"), ("C", "H6")),
                (("A", "H4"), ("B", "H2"), ("C", "H6")),
            },
        )

    def test_encoded_mass_balance_preserves_atom_balanced_assignments_after_scaling(self):
        problem = Problem.parse(
            reactions=["2A>>B"], molecular_formulas=["H", "H2", "H3", "H6"]
        )
        solver = MILPSolver(
            atom=AtomBalance(), encode_atom_balance=False, encode_mass_balance=True
        )
        result = solver.solve(problem)
        self.assertCountEqual(
            result.solutions, [{"A": "H", "B": "H2"}, {"A": "H3", "B": "H6"}]
        )
        self.assertEqual(result.info["n_mass_balance_constraints"], 1)

    def test_matches_exhaustive_solver(self):
        expected = ExhaustiveSolver(
            atom=AtomBalance(),
        ).solve(self.problem)
        actual = make_solver(
            "milp",
            atom=AtomBalance(),
            lex_leader=False,
            use_orbit_invariant_nogoods=False,
            sbdd=False,
        ).solve(self.problem)

        def canonical(result):
            return {tuple(sorted(solution.items())) for solution in result.solutions}

        self.assertEqual(canonical(actual), canonical(expected))

    def test_singleton_domains_bypass_external_solver(self):
        problem = Problem.parse(
            reactions=["2A>>B"],
            molecular_formulas=["H2", "H4"],
        )
        result = make_solver(
            "milp",
            atom=AtomBalance(),
        ).solve(problem)

        self.assertEqual(result.solutions, [{"A": "H2", "B": "H4"}])
        self.assertTrue(result.info["singleton_fast_path"])
        self.assertEqual(result.info["solve_rounds"], 0)
        self.assertEqual(result.info["n_binary_variables"], 0)

    def test_coupled_group_orbits_are_not_used_as_independent_swaps(self):
        problem = Problem.parse(
            reactions=["A>>B", "C>>D"],
            molecular_formulas=["H2", "H4", "H6", "H8"],
        )
        # Swapping the two disconnected reactions is an automorphism, but
        # swapping A/C or B/D alone is not.
        solver = make_solver(
            "milp",
            atom=AtomBalance(),
        )
        solver.last_analysis = ProblemAnalyzer().analyze(
            problem,
            find_conservation_law=False,
        )

        self.assertEqual(solver._safe_symmetry_orbits(problem), tuple())

    def test_reaction_nogood_cut_excludes_only_failed_local_tuple(self):
        import pulp

        solver = make_solver(
            "milp",
            atom=AtomBalance(),
        )
        model = pulp.LpProblem("reaction_nogood_scope")
        variables = {
            (entity_label, candidate): pulp.LpVariable(
                f"x_{entity_label}_{candidate}",
                cat="Binary",
            )
            for entity_label, candidate in (
                ("A", "a"),
                ("B", "b"),
                ("C", "c"),
                ("D", "d"),
            )
        }

        added = solver._add_reaction_nogood_cut(
            model,
            variables,
            {"A": "a", "B": "b", "C": "c", "D": "d"},
            reaction=Reaction.parse("A+B>>C"),
            cut_idx=0,
            pulp=pulp,
        )

        self.assertTrue(added)
        constraint = next(iter(model.constraints.values()))
        self.assertEqual(
            {variable.name for variable in constraint.keys()},
            {"x_A_a", "x_B_b", "x_C_c"},
        )

    def test_failed_exact_reaction_uses_reaction_nogood_in_solve_loop(self):
        solver = make_solver(
            "milp",
            atom=AtomBalance(),
            lex_leader=False,
            use_orbit_invariant_nogoods=False,
            sbdd=False,
        )
        original_check = solver._check_full_assignment
        calls = 0

        def reject_first_candidate(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return _ExactValidationOutcome(
                    valid=False,
                    failed_reaction=self.problem.network[0],
                )
            return original_check(*args, **kwargs)

        solver._check_full_assignment = reject_first_candidate
        result = solver.solve(
            self.problem,
            stop_at_first=True,
            max_solutions=1,
        )

        self.assertEqual(len(result.solutions), 1)
        self.assertEqual(result.info["reaction_nogood_cuts"], 1)
        self.assertEqual(result.info["invalid_milp_candidates"], 1)
        self.assertEqual(result.info["solve_rounds"], 2)


if __name__ == "__main__":
    unittest.main()
