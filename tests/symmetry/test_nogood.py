"""Tests for :mod:`syndoku.symmetry.nogood`."""

import unittest

from syndoku.symmetry.base import Orbit
from syndoku.symmetry.nogood import NoGood, SBDSNoGoodStore


class TestNoGood(unittest.TestCase):
    """Test no-good matching, indexing, and symmetric learning."""

    def test_matching_and_initial_index(self) -> None:
        """Match complete forbidden subsets and deduplicate initial entries."""
        nogood = NoGood.from_mapping({"A": "x", "B": "y"})
        self.assertTrue(nogood.violated_by({"A": "x", "B": "y", "C": "z"}))
        self.assertFalse(nogood.violated_by({"A": "x"}))
        store = SBDSNoGoodStore((Orbit.from_any("AB"),), nogoods=[nogood, nogood])
        self.assertEqual(len(store.nogoods), 1)
        self.assertTrue(store.violated({"A": "x", "B": "y"}, focus_entity_label="A"))
        self.assertFalse(store.violated({"A": "x", "B": "y"}, focus_entity_label="C"))

    def test_learning_swaps_and_permutations(self) -> None:
        """Learn pairwise entity permutations and capped larger-orbit permutations."""
        pair = SBDSNoGoodStore((Orbit.from_any("AB"),))
        pair.on_failure({"A": "x", "B": "y", "C": "context"}, focus_entity_label="A")
        self.assertTrue(pair.violated({"A": "y", "B": "x", "C": "context"}))
        count = len(pair.nogoods)
        pair.on_failure({"A": "x", "B": "x"})
        pair.on_failure({"A": "x"}, focus_entity_label="A")
        pair.on_failure({"A": "x", "B": "y"}, focus_entity_label="C")
        self.assertEqual(len(pair.nogoods), count)

        triple = SBDSNoGoodStore((Orbit.from_any("ABC"),), max_permutations=2)
        triple.on_failure({"A": "1", "B": "2", "C": "3"})
        self.assertLessEqual(len(triple.nogoods), 2)
        triple.enabled = False
        triple.on_failure({"A": "3", "B": "2", "C": "1"})
        self.assertFalse(triple.violated({"A": "1"}))


if __name__ == "__main__":
    unittest.main()
