"""Tests for :mod:`syndoku.utils.trace`."""

import unittest

from syndoku.chem.reaction import Reaction
from syndoku.utils.trace import PruningTrace, summarize_traces


class TestPruningTrace(unittest.TestCase):
    """Test trace factories, serialization, and aggregation."""

    def test_domain_factory_and_serialization(self) -> None:
        """Capture changed domains and truncated removed previews."""
        trace = PruningTrace.domain(
            event="prune",
            before={"A": ["x", "y", "z"], "B": ["q"]},
            after={"A": ["z"], "B": ["q"]},
            reaction=Reaction.parse("A>>B"),
            iteration=2,
            depth=1,
            assignment={"A": 1},
            result=False,
            reason="test",
            meta={"set": {"b", "a"}},
            preview_limit=1,
        )
        payload = trace.to_dict()
        self.assertEqual(payload["entity_labels"], ["A"])
        self.assertEqual(payload["letters"], payload["entity_labels"])
        self.assertEqual(trace.letters, trace.entity_labels)
        self.assertEqual(payload["removed"], {"A": ["x"]})
        self.assertEqual(payload["before_sizes"], {"A": 3})
        self.assertEqual(payload["assignment"], {"A": "1"})
        self.assertEqual(payload["meta"], {"set": ["a", "b"]})

    def test_symmetry_and_exact_factories(self) -> None:
        """Build symmetry traces with and without domain snapshots."""
        simple = PruningTrace.symmetry(
            event="skip",
            rule="SBDS",
            assignment={"A": "x"},
            orbit=["A", "B"],
            focus_entity_label="A",
            result=True,
        )
        self.assertEqual(simple.kind, "symmetry")
        self.assertEqual(simple.focus_letter, simple.focus_entity_label)
        payload = simple.to_dict()
        self.assertEqual(payload["focus_letter"], payload["focus_entity_label"])
        legacy = PruningTrace.symmetry(
            event="skip", rule="SBDS", focus_letter="A"
        )
        self.assertEqual(legacy.focus_entity_label, simple.focus_entity_label)
        with_domains = PruningTrace.symmetry(
            event="lex",
            rule="LEX",
            before={"A": ["x", "y"]},
            after={"A": ["x"]},
        )
        self.assertEqual(with_domains.removed, {"A": ["y"]})
        exact = PruningTrace.exact(
            event="check",
            reaction="A>>B",
            constraint="AtomBalance",
            assignment=None,
            result=False,
            reason="unbalanced",
        )
        self.assertEqual(exact.to_dict()["constraint"], "AtomBalance")
        summary = summarize_traces([simple, with_domains, exact])
        self.assertEqual(summary["removed_total"], 1)
        self.assertEqual(summary["trace_exact_fail_by_constraint"], {"AtomBalance": 1})
        self.assertEqual(summary["trace_symmetry_by_rule"], {"SBDS": 1, "LEX": 1})

    def test_conversion_helpers(self) -> None:
        """Convert uncommon metadata and reaction-like values safely."""
        self.assertIsNone(PruningTrace._reaction_to_str(None))
        self.assertEqual(PruningTrace._assignment_to_str_dict(None), {})
        self.assertEqual(PruningTrace._serializable((1, frozenset({"x"}))), [1, ["x"]])
        marker = object()
        self.assertEqual(PruningTrace._serializable(marker), str(marker))


if __name__ == "__main__":
    unittest.main()
