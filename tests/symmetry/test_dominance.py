"""Tests for :mod:`syndoku.symmetry.dominance`."""

import unittest

from syndoku.symmetry.base import Orbit
from syndoku.symmetry.dominance import SBDDDominance


class TestDominance(unittest.TestCase):
    """Test canonical partial states and dominance tracking."""

    def test_canonicalization_and_tracking(self) -> None:
        """Canonicalize symmetric full and partial assignments."""
        dominance = SBDDDominance((Orbit.from_any("AB"),))
        self.assertEqual(
            dominance.canonical_key({"B": "x"}),
            (("A", "x"),),
        )
        self.assertEqual(
            dominance.canonical_key({"A": "z", "B": "a", "C": "c"}),
            (("A", "a"), ("B", "z"), ("C", "c")),
        )
        dominance.mark_done({"B": "x"})
        self.assertTrue(dominance.should_prune({"A": "x"}))
        dominance.enabled = False
        self.assertFalse(dominance.should_prune({"A": "x"}))
        before = set(dominance.visited)
        dominance.mark_done({"A": "other"})
        self.assertEqual(dominance.visited, before)


if __name__ == "__main__":
    unittest.main()
