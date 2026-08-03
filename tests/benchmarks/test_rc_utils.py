"""Tests for :mod:`syndoku.benchmarks.rc_utils`."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx

from syndoku.benchmarks.rc_utils import (
    decode_tpool_from_json,
    load_abstract_network,
    problem_from_abstract_file,
    rc_from_json,
    rc_to_json,
    records_to_tpool,
    save_abstract_network,
)


class TestReactionCenterJSON(unittest.TestCase):
    """Test graph encoding, template conversion, and benchmark I/O."""

    def setUp(self) -> None:
        """Create a small attributed reaction-center graph."""
        self.graph = nx.Graph()
        self.graph.add_node(1, element="C", pair=("C", "C"))
        self.graph.add_node(2, element="O")
        self.graph.add_edge(1, 2, order=(1.0, 0.0))

    def test_graph_round_trip_and_errors(self) -> None:
        """Encode wrapped and raw node-link representations."""
        encoded = rc_to_json(self.graph)
        decoded = rc_from_json(encoded)
        self.assertTrue(nx.is_isomorphic(self.graph, decoded))
        self.assertIsNone(rc_to_json(None))
        self.assertIsNone(rc_from_json(None))
        self.assertIs(rc_from_json(self.graph), self.graph)
        self.assertIsInstance(rc_from_json(encoded["data"]), nx.Graph)
        raw_edges = dict(encoded["data"])
        raw_edges["edges"] = raw_edges.pop("links")
        self.assertIsInstance(rc_from_json(raw_edges), nx.Graph)
        with self.assertRaises(TypeError):
            rc_to_json("bad")
        with self.assertRaises(TypeError):
            rc_from_json("bad")
        with self.assertRaises(ValueError):
            rc_from_json({})

    def test_records_and_decoding(self) -> None:
        """Keep the first class representative and support legacy pools."""
        with patch(
            "syndoku.benchmarks.rc_utils.its_to_rsmi",
            return_value="[C:1]>>[C:1]",
        ):
            pool = records_to_tpool(
                [
                    {"class": 0, "rc": self.graph},
                    {"class": 0, "rule": "ignored", "rc": self.graph},
                    {"class": 1, "rule": "rule", "rc": None},
                ],
                encode_rc=True,
            )
        self.assertEqual(set(pool), {"class:0", "class:1"})
        self.assertEqual(pool["class:0"]["rule"], "[C:1]>>[C:1]")
        decoded = decode_tpool_from_json(pool)
        self.assertIsInstance(decoded["class:0"]["rc"], nx.Graph)
        self.assertEqual(decode_tpool_from_json({"old": "rule"}), {"old": "rule"})
        marker = object()
        self.assertIs(decode_tpool_from_json({"x": marker})["x"], marker)
        self.assertEqual(decode_tpool_from_json(None), {})
        with self.assertRaises(ValueError):
            records_to_tpool([{}])

    def test_file_round_trip_and_problem(self) -> None:
        """Save/load benchmark JSON and construct a Problem."""
        data = {
            "meta": {"name": "test"},
            "examples": [
                {
                    "network": {"reactions": ["A>>A"]},
                    "molecules": [{"id": "H2", "formula": "H2"}],
                    "rules": [],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "network.json"
            save_abstract_network(data, path)
            loaded = load_abstract_network(path)
            self.assertEqual(loaded["meta"]["name"], "test")
            problem = problem_from_abstract_file(path, detect_symmetry=False)
            self.assertEqual(problem.entities, ("A",))


if __name__ == "__main__":
    unittest.main()
