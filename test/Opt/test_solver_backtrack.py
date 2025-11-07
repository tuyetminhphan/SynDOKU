import unittest
from syndoku.Opt.solver_backtrack import BacktrackingSolver
from syndoku.Constraint.atom_balance import AtomBalance
from syndoku.Constraint.chx_feasible import CHxFeasible
from syndoku.Constraint.dbe_identity import DBEIdentity
from syndoku.Benchmark.load_data import from_json


class TestBacktrackingSolver(unittest.TestCase):
    def setUp(self):
        # Create the canonical ground-truth problem from Problem.ground_truth_problem()
        self.problem, self.ground_truth = from_json(
            path="Data/examples.json", example_id="ex_2"
        )
        self.solver = BacktrackingSolver(
            constraints=[AtomBalance(), CHxFeasible(), DBEIdentity()]
        )

    def test_ground_truth(self):
        """The provided ground-truth problem should admit >=1 solution."""
        res = self.solver.solve(self.problem, stop_at_first=False)

        # solver backend and info presence
        self.assertEqual(res.backend, "backtracking")
        self.assertIn("count", res.info)

        # Expect at least one solution for the ground truth instance
        self.assertGreaterEqual(res.info["count"], 1)
        self.assertGreaterEqual(len(res.solutions), 1)

        # Each solution must map each letter to a pool key present in problem.pool
        pool_keys = set(self.problem.pool.keys())
        for sol in res.solutions:
            self.assertEqual(set(sol.keys()), set(self.problem.letters))
            for v in sol.values():
                self.assertIn(v, pool_keys)

        # Ensure that one of the found solutions matches the provided ground-truth assignment.
        self.assertIn(self.ground_truth, res.solutions)


if __name__ == "__main__":
    unittest.main()
