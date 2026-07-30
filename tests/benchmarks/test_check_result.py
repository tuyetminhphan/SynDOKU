"""Tests for :mod:`syndoku.benchmarks.check_result`."""

import unittest

from syndoku.benchmarks.check_result import (
    _build_orbit_index,
    _extract_orbits,
    assess_solve_result,
    compare_with_orbits,
    normalize_assignment,
)
from syndoku.models.result import SolveResult
from syndoku.symmetry.base import Orbit


class TestCheckResult(unittest.TestCase):
    """Test orbit-aware assignment and result comparison."""

    def test_orbit_normalization_and_validation(self) -> None:
        """Normalize Orbit objects and iterable representations."""
        orbit = Orbit.from_any("AB")
        self.assertEqual(
            _extract_orbits([orbit, ("C", "D"), ()]), [("A", "B"), ("C", "D")]
        )
        self.assertEqual(_extract_orbits(None), [])
        normalized = normalize_assignment(
            {"A": "x", "B": "y", "C": "z"},
            [("A", "B")],
        )
        self.assertEqual(normalized.fixed, (("C", "z"),))
        self.assertEqual(normalized.orbit_values[0][1], (("x", 1), ("y", 1)))
        with self.assertRaises(ValueError):
            _build_orbit_index([("A", "B"), ("A", "C")])

    def test_comparison_reports_all_mismatch_kinds(self) -> None:
        """Report missing, extra, fixed, and orbit mismatches."""
        truth = {"A": "x", "B": "y", "C": "z"}
        self.assertTrue(
            compare_with_orbits(
                truth,
                {"A": "y", "B": "x", "C": "z"},
                [("A", "B")],
            ).ok
        )
        report = compare_with_orbits(
            truth,
            {"A": "x", "B": "wrong", "D": "extra"},
            [("A", "B")],
        )
        self.assertFalse(report.ok)
        self.assertEqual(report.missing_in_solution, ["C"])
        self.assertEqual(report.extra_in_solution, ["D"])
        self.assertTrue(report.orbit_mismatches)
        fixed = compare_with_orbits(truth, {**truth, "C": "wrong"}, [])
        self.assertEqual(fixed.fixed_mismatches, [("C", "z", "wrong")])

    def test_assess_result(self) -> None:
        """Identify the unique orbit-equivalent solution."""
        result = SolveResult(
            [
                {"A": "y", "B": "x"},
                {"A": "bad", "B": "x"},
            ],
            0,
            "test",
            info={"orbits": [Orbit.from_any("AB")]},
        )
        summary = assess_solve_result({"A": "x", "B": "y"}, result)
        self.assertEqual(summary["correct_solution_indices"], [0])
        self.assertTrue(summary["is_unique_correct"])
        self.assertEqual(summary["n_solutions"], 2)


if __name__ == "__main__":
    unittest.main()
