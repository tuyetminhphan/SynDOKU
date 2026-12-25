"""Tests for :mod:`syndoku.models.result`."""

import unittest

from syndoku.models.result import SolveResult


class TestSolveResult(unittest.TestCase):
    """Test canonicalization and solution summaries."""

    def test_solution_summaries(self) -> None:
        """Collapse values and distinguish fixed from ambiguous entity labels."""
        result = SolveResult(
            solutions=[
                {"B": "2", "A": "1"},
                {"A": "1", "B": "3"},
            ],
            elapsed_sec=0.1,
            backend="test",
        )
        self.assertEqual(list(result.solutions[0]), ["A", "B"])
        self.assertEqual(result.collapsed(), {"A": ["1"], "B": ["2", "3"]})
        self.assertEqual(result.candidate_counts(), {"A": 1, "B": 2})
        self.assertEqual(result.fixed_entity_labels(), {"A": "1"})
        self.assertEqual(result.ambiguous_entity_labels(), {"B": ["2", "3"]})
        empty = SolveResult([], 0, "test")
        self.assertEqual(empty.collapsed(), {})
        self.assertEqual(empty.fixed_entity_labels(), {})


if __name__ == "__main__":
    unittest.main()
