"""Tests for :mod:`syndoku.symmetry.symmetry_breaking`."""

import unittest
from unittest.mock import Mock

from syndoku.symmetry.symmetry_breaking import SymmetryBreaking


class TestSymmetryBreaking(unittest.TestCase):
    """Exercise lex-leader, SBDS, and SBDD lifecycle behavior."""

    def test_orbit_selection_and_helpers(self) -> None:
        """Select safe orbits and expose deterministic trace helper values."""
        symmetry = SymmetryBreaking.from_orbits(
            [("A", "B")],
            domains_at_init={
                "A": ["x", "y"],
                "B": ["x", "y"],
            },
        )
        self.assertTrue(symmetry.affects("A"))
        self.assertTrue(symmetry.affects(None))
        self.assertFalse(symmetry.affects("Z"))
        self.assertEqual(symmetry._snapshot({"A": ["x"]}, ["A"]), {"A": ["x"]})
        self.assertEqual(symmetry._assignment_to_str_dict({"A": 1}), {"A": "1"})
        self.assertEqual(
            symmetry._orbit_to_tuple(symmetry._active_orbits[0]), ("A", "B")
        )
        self.assertIsInstance(symmetry._safe_bucket_key({"A": "x"}), list)
        self.assertEqual(symmetry._safe_canonical_key({"A": "x"}), [["A", "x"]])

        disabled = SymmetryBreaking.from_orbits(
            [("A", "B")],
            enforce_orbit_order=False,
        )
        self.assertEqual(disabled._active_orbits, ())
        unequal = SymmetryBreaking.from_orbits(
            [("A", "B")],
            domains_at_init={"A": ["x"], "B": ["y"]},
        )
        self.assertEqual(unequal._active_orbits, ())
        unrestricted = SymmetryBreaking.from_orbits(
            [("A", "B")],
            domains_at_init={"A": ["x"], "B": ["y"]},
            require_equal_init_domains=False,
        )
        self.assertEqual(len(unrestricted._active_orbits), 1)

    def test_order_reject_and_forward_prune(self) -> None:
        """Reject reversed assignments and prune values outside orbit bounds."""
        symmetry = SymmetryBreaking.from_orbits(
            [("A", "B", "C")],
            domains_at_init={
                "A": ["1", "2", "3"],
                "B": ["1", "2", "3"],
                "C": ["1", "2", "3"],
            },
        )
        self.assertFalse(
            symmetry.pre_branch(
                {"A": ["1"], "B": ["2"], "C": ["3"]},
                {"A": "3", "B": "2"},
                traces=True,
                focus_entity_label="A",
            )
        )
        self.assertEqual(symmetry.last_traces[0].event, "orbit_order_reject")

        domains = {
            "A": ["1", "2", "3"],
            "B": ["1", "2", "3"],
            "C": ["1", "2", "3"],
        }
        self.assertTrue(
            symmetry.pre_branch(
                domains,
                {"A": "1", "C": "3"},
                traces=True,
                depth=2,
                focus_entity_label="B",
            )
        )
        self.assertEqual(domains["B"], ["2"])
        self.assertEqual(symmetry.last_changed_entity_labels, {"B"})
        self.assertEqual(symmetry.last_traces[0].event, "orbit_order_forward_prune")
        self.assertTrue(symmetry._consistent_orbit_order({"A": "1", "B": "2"}))

    def test_dynamic_sbds_and_sbdd(self) -> None:
        """Learn no-goods and mark/prune canonical dynamic symmetry states."""
        symmetry = SymmetryBreaking.from_orbits(
            [("A", "B")],
            domains_at_init={"A": ["x"], "B": ["x", "y"]},
        )
        assignment = {"A": "x", "B": "y"}
        symmetry.post_failure(
            assignment,
            focus_entity_label="A",
            traces=True,
            depth=1,
        )
        self.assertTrue(symmetry.sbds.nogoods)
        self.assertEqual(symmetry.last_traces[-1].event, "sbds_learn")
        self.assertFalse(
            symmetry.pre_branch(
                {"A": ["x"], "B": ["y"]},
                {"A": "y", "B": "x"},
                traces=True,
                focus_entity_label="A",
            )
        )
        self.assertEqual(symmetry.last_traces[0].event, "sbds_prune")

        fresh = SymmetryBreaking.from_orbits(
            [("A", "B")],
            domains_at_init={"A": ["x"], "B": ["x", "y"]},
            sbds_enabled=False,
        )
        fresh.mark_done(
            assignment,
            traces=True,
            focus_entity_label="A",
        )
        self.assertEqual(fresh.last_traces[-1].event, "sbdd_mark_done")
        self.assertFalse(
            fresh.pre_branch(
                {"A": ["x"], "B": ["y"]},
                assignment,
                traces=True,
            )
        )
        self.assertEqual(fresh.last_traces[0].event, "sbdd_prune")

    def test_unaffected_and_disabled_lifecycle(self) -> None:
        """Skip work for unrelated entity labels and disabled dynamic mechanisms."""
        symmetry = SymmetryBreaking.from_orbits(
            [("A", "B")],
            domains_at_init={"A": ["x"], "B": ["y"]},
            sbds_enabled=False,
            sbdd_enabled=False,
        )
        self.assertTrue(symmetry.pre_branch({}, {}, focus_entity_label="Z"))
        symmetry.post_failure({}, traces=True)
        symmetry.mark_done({}, traces=True)
        self.assertEqual(symmetry.last_traces, [])

        symmetry.bucket.bucket_key = Mock(side_effect=ValueError)
        symmetry.sbdd.canonical_key = Mock(side_effect=ValueError)
        self.assertIsNone(symmetry._safe_bucket_key({}))
        self.assertIsNone(symmetry._safe_canonical_key({}))


if __name__ == "__main__":
    unittest.main()
