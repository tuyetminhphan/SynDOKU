import importlib.util
import unittest

from syndoku.Constraint.atom_balance import AtomBalance
from syndoku.Opt.problem import Problem
from syndoku.Solver.solver import make_solver
from syndoku.Solver.solver_enum import ExhaustiveSolver


@unittest.skipUnless(
    importlib.util.find_spec("pulp") is not None,
    "PuLP is required for MILP solver tests",
)
class TestMILPSolver(unittest.TestCase):
    def setUp(self):
        self.problem = Problem.parse(
            reactions=["A+B>>C"],
            fpool=["H2", "H4", "H6"],
            detect_symmetry=False,
            build_mass_poset=False,
        )

    def test_factory_returns_working_milp_solver(self):
        solver = make_solver(
            "milp",
            constraints=[AtomBalance()],
            decompose_disjoint=False,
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

    def test_matches_exhaustive_solver(self):
        expected = ExhaustiveSolver(
            constraints=[AtomBalance()],
        ).solve(self.problem)
        actual = make_solver(
            "milp",
            constraints=[AtomBalance()],
            decompose_disjoint=False,
            use_symmetry_lex_leader=False,
            use_orbit_invariant_nogoods=False,
            use_symmetry_dominance_detection=False,
        ).solve(self.problem)

        canonical = lambda result: {
            tuple(sorted(solution.items()))
            for solution in result.solutions
        }
        self.assertEqual(canonical(actual), canonical(expected))

    def test_singleton_domains_bypass_external_solver(self):
        problem = Problem.parse(
            reactions=["2A>>B"],
            fpool=["H2", "H4"],
            detect_symmetry=False,
            build_mass_poset=True,
        )
        result = make_solver(
            "milp",
            constraints=[AtomBalance()],
            decompose_disjoint=False,
        ).solve(problem)

        self.assertEqual(result.solutions, [{"A": "H2", "B": "H4"}])
        self.assertTrue(result.info["singleton_fast_path"])
        self.assertEqual(result.info["solve_rounds"], 0)
        self.assertEqual(result.info["n_binary_variables"], 0)

    def test_coupled_group_orbits_are_not_used_as_independent_swaps(self):
        problem = Problem.parse(
            reactions=["A>>B", "C>>D"],
            fpool=["H2", "H4", "H6", "H8"],
            detect_symmetry=False,
            build_mass_poset=False,
        )
        # Swapping the two disconnected reactions is an automorphism, but
        # swapping A/C or B/D alone is not.
        problem.symmetry_orbits = (
            frozenset({"A", "C"}),
            frozenset({"B", "D"}),
        )
        solver = make_solver(
            "milp",
            constraints=[AtomBalance()],
            decompose_disjoint=False,
        )

        self.assertEqual(solver._safe_symmetry_orbits(problem), tuple())


if __name__ == "__main__":
    unittest.main()
