"""Tests for :mod:`syndoku.chem.template`."""

import unittest
from unittest.mock import patch

import networkx as nx

from syndoku.chem.template import (
    Template,
    _template_from_tpool_item,
    records_to_tpool,
)


class TestTemplate(unittest.TestCase):
    """Test template construction, normalization, and arity handling."""

    def test_rule_constructors_and_properties(self) -> None:
        """Parse two rule syntaxes and expose execution and arity properties."""
        template = Template.from_rule("t1", " C.O>>CO ")
        self.assertEqual(template.smirks, "C.O>>CO")
        self.assertEqual(template.template, "C.O>>CO")
        self.assertEqual(template.get_rule(), "C.O>>CO")
        self.assertEqual(template.arity, (2, 1))
        agent = Template.from_smirks("t2", "C>O>N")
        self.assertEqual((agent.lhs, agent.rhs), ("C", "N"))
        self.assertEqual(Template._count_side(" C..O "), 2)
        with self.assertRaises(ValueError):
            Template.from_rule("bad", "C-N")

    def test_graph_and_record_construction(self) -> None:
        """Prefer a graph for execution while retaining a generated rule."""
        graph = nx.Graph()
        with patch(
            "syndoku.chem.template.its_to_rsmi",
            return_value="C>>N",
        ):
            template = Template.from_record({"id": "graph", "rc": graph})
            self.assertIs(template.template, graph)
            self.assertEqual(template.get_rule(), "C>>N")
            graph_only = Template(tid="only", rc=graph)
            self.assertEqual(graph_only.get_rule(), "C>>N")
            normalized = _template_from_tpool_item("key", graph)
            self.assertIs(normalized.rc, graph)
        with self.assertRaises(ValueError):
            Template.from_record({})
        empty = Template(tid="empty")
        self.assertIsNone(empty.get_rule())

    def test_pool_item_types_and_records(self) -> None:
        """Normalize supported pool values and reject malformed records."""
        template = Template.from_rule("t", "C>>N")
        self.assertIs(_template_from_tpool_item("ignored", template), template)
        self.assertEqual(_template_from_tpool_item("s", "C>>N").tid, "s")
        self.assertEqual(
            _template_from_tpool_item("r", {"smirks": "C>>N"}).rule,
            "C>>N",
        )
        with self.assertRaises(TypeError):
            _template_from_tpool_item("bad", 1)
        records = [{"id": "a", "rule": "C>>N"}]
        self.assertEqual(records_to_tpool(records), {"a": records[0]})
        with self.assertRaises(ValueError):
            records_to_tpool([{"rule": "C>>N"}])


if __name__ == "__main__":
    unittest.main()
