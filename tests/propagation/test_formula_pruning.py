"""Tests for :mod:`syndoku.propagation.formula_pruning`."""

import unittest
from collections import defaultdict
from fractions import Fraction

from syndoku.chem.conservation_law import IOGroup
from syndoku.propagation.formula_pruning import IOGroupPruner


class TestIOGroupPruner(unittest.TestCase):
    """Test same-level and integer cross-level formula pruning."""

    def setUp(self) -> None:
        """Create formula metadata with isomer and dimer candidates."""
        self.counts = {
            "h2": {"H": 2},
            "h2_alt": {"H": 2},
            "o": {"O": 1},
            "h4": {"H": 4},
            "o2": {"O": 2},
        }
        self.keys = {
            candidate: (counts.get("H", 0), counts.get("O", 0))
            for candidate, counts in self.counts.items()
        }
        self.working = {
            "A": ["h2", "o", "__UNKNOWN__"],
            "B": ["h2_alt", "__UNKNOWN__"],
            "C": ["h4", "o2", "__UNKNOWN__"],
        }
        self.index = {}
        for entity_label in self.working:
            IOGroupPruner._refresh_entity_label_index(
                entity_label,
                self.working,
                self.keys,
                self.index,
            )

    def test_indexes_and_isomer_pruning(self) -> None:
        """Refresh indexes and retain only shared same-level formula keys."""
        self.assertNotIn("__UNKNOWN__", self.index["A"])
        updates = IOGroupPruner._prune_isomer_level(
            ("A", "B"),
            self.working,
            self.index,
            self.keys,
        )
        self.assertEqual(updates["A"], ["h2", "__UNKNOWN__"])
        self.assertEqual(
            IOGroupPruner._prune_isomer_level(
                ("missing",),
                self.working,
                self.index,
                self.keys,
            ),
            {},
        )
        changed = {"A"}
        index = defaultdict(dict)
        IOGroupPruner._refresh_changed_indexes(
            changed,
            self.working,
            self.keys,
            index,
        )
        self.assertIn("A", index)

    def test_oligomer_pruning_and_pairs(self) -> None:
        """Prune unsupported dimers and enumerate integer level ratios."""
        updates = IOGroupPruner._prune_oligomer_pair(
            "A",
            "C",
            2,
            self.working,
            self.counts,
            self.keys,
            self.index,
            ["H", "O"],
        )
        self.assertEqual(updates, {})
        self.assertEqual(
            IOGroupPruner._prune_oligomer_pair(
                "A",
                "C",
                1,
                self.working,
                self.counts,
                self.keys,
                self.index,
                ["H", "O"],
            ),
            {},
        )
        pairs = IOGroupPruner._integer_oligomer_pairs(
            {0: ("Z",), 1: ("A", "B"), 2: ("C",), 3: ("D",)}
        )
        self.assertIn(("A", "C", 2), pairs)
        self.assertNotIn(("C", "D", 1), pairs)

    def test_full_group_pruning(self) -> None:
        """Apply isomer pruning before dimer pruning in one group."""
        group = IOGroup(
            ray=(Fraction(1),),
            levels=((1, ("A", "B")), (2, ("C",))),
        )
        updates = IOGroupPruner().prune(
            group,
            self.working,
            self.counts,
            self.keys,
            self.index,
            ["H", "O"],
        )
        self.assertEqual(updates["A"], ["h2", "__UNKNOWN__"])
        self.assertEqual(updates["C"], ["h4", "__UNKNOWN__"])
        empty = dict(self.working, A=[])
        self.assertEqual(
            IOGroupPruner().prune(
                group,
                empty,
                self.counts,
                self.keys,
                self.index,
                ["H", "O"],
            )["A"],
            [],
        )


if __name__ == "__main__":
    unittest.main()
