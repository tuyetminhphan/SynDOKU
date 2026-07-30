"""Tests for :mod:`syndoku.search.tuple_constraint`."""

import unittest

from syndoku.search.tuple_constraint import TupleConstraint


class TestTupleConstraint(unittest.TestCase):
    """Test tuple filtering, projection, and satisfaction."""

    def test_constraint(self) -> None:
        """Preserve only tuples compatible with assignments and domains."""
        constraint = TupleConstraint(
            "pair",
            ("A", "B"),
            {("x", "y"), ("z", "q")},
            "test",
        )
        filtered = constraint.filtered(
            {"A": "x"},
            {"A": {"x", "z"}, "B": {"y"}},
        )
        self.assertEqual(filtered.tuples, {("x", "y")})
        self.assertEqual(
            constraint.supported_domains(
                {"A": "x"},
                {"A": {"x", "z"}, "B": {"y"}},
            ),
            {"A": {"x"}, "B": {"y"}},
        )
        self.assertTrue(constraint.is_satisfied_by({"A": "x"}))
        self.assertTrue(constraint.is_satisfied_by({"A": "x", "B": "y"}))
        self.assertFalse(constraint.is_satisfied_by({"A": "x", "B": "q"}))


if __name__ == "__main__":
    unittest.main()
