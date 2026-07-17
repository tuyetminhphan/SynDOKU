import unittest
from syndoku.Solver.solver_backtrack_disjoint_edited import BacktrackSolver
from syndoku.Constraint.atom_balance import AtomBalance
from syndoku.Opt.problem import Problem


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


if __name__ == "__main__":
    unittest.main()
