import unittest
from syndoku.Opt.solver_enum import ExhaustiveSolver
from syndoku.Opt.problem import Problem
from syndoku.Constraint.atom_balance import AtomBalance
from syndoku.Constraint.chx_feasible import CHxFeasible
from syndoku.Constraint.dbe_identity import DBEIdentity


class ExhaustiveSolverProblemTests(unittest.TestCase):
    def setUp(self):
        # Create the canonical ground-truth problem from Problem.ground_truth_problem()
        self.problem = Problem.ground_truth_problem()
        self.solver = ExhaustiveSolver(
            constraints=[AtomBalance(), CHxFeasible(), DBEIdentity()]
        )

    def test_ground_truth(self):
        """The provided ground-truth problem should admit >=1 solution."""
        res = self.solver.solve(self.problem, stop_at_first=False)
        # solver backend and info presence
        self.assertEqual(res.backend, "exhaustive")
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

    # def test_stop_at_first_reduces_number_of_returned_solutions(self):
    #     """stop_at_first=True should cause solver to return only one solution (if any)."""
    #     res_all = self.solver.solve(self.problem, stop_at_first=False)
    #     res_first = self.solver.solve(self.problem, stop_at_first=True)
    #     # If there are any solutions at all, the 'first' run must return exactly 1.
    #     if res_all.info["count"] > 0:
    #         self.assertEqual(res_first.info["count"], 1)
    #         self.assertEqual(len(res_first.solutions), 1)
    #     else:
    #         # no solutions at all => both zero
    #         self.assertEqual(res_first.info["count"], 0)
    #         self.assertEqual(len(res_first.solutions), 0)


if __name__ == "__main__":
    unittest.main()
