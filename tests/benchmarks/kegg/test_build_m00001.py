"""Tests for :mod:`syndoku.benchmarks.kegg.build_m00001`."""

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

import networkx as nx

from syndoku.benchmarks.kegg import build_m00001 as subject


class TestBuildM00001(unittest.TestCase):
    """Exercise M00001 input, mapping, clustering, and command-line helpers."""

    def test_module_input_variants(self) -> None:
        """Extract a module and reject absent or mismatched module identifiers."""
        direct = {"module_id": "M00001", "reactions": []}
        self.assertEqual(subject._module_from_input(direct), direct)
        nested = {"by_module": {"M00001": direct}}
        self.assertEqual(subject._module_from_input(nested), direct)
        with self.assertRaises(KeyError):
            subject._module_from_input({"by_module": {}})
        with self.assertRaises(ValueError):
            subject._module_from_input({"module_id": "M99999"})

    def test_map_reactions(self) -> None:
        """Store mapped rules, skip unusable records, and install the Fe rule."""
        module = {
            "reactions": [
                {"id": "R00001", "smiles": "C>>C"},
                {"id": "R07159", "smiles": "N>>N"},
                {"id": "empty"},
            ]
        }
        extractor = Mock()
        extractor.atom_map_reactions.return_value = {
            "R00001": "mapped-one",
            "R07159": "mapped-fe",
        }
        subject._map_all_reactions(module, extractor)
        self.assertEqual(module["reactions"][0]["rule"], "mapped-one")
        self.assertEqual(
            module["reactions"][1]["rule"],
            subject.R07159_MANUAL_RULE,
        )
        extractor.atom_map_reactions.return_value = {"R07159": "mapped-fe"}
        with self.assertRaisesRegex(RuntimeError, "R00001"):
            subject._map_all_reactions(module, extractor)
        with self.assertRaises(KeyError):
            subject._map_all_reactions(
                {"reactions": [{"id": "R00001", "smiles": "C>>C"}]},
                Mock(atom_map_reactions=Mock(return_value={"R00001": "mapped"})),
            )

    def test_build_abs_from_file_and_fetch(self) -> None:
        """Build abstract data from both an input file and a fetched module."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.json"
            output_path = root / "out" / "abs.json"
            input_path.write_text(
                json.dumps(
                    {
                        "by_module": {
                            "M00001": {
                                "module_id": "M00001",
                                "reactions": [],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            def save_result(*, save_as: str, **_kwargs: object) -> None:
                Path(save_as).write_text(
                    json.dumps({"meta": {}, "examples": []}),
                    encoding="utf-8",
                )

            extractor = Mock()
            extractor.build_module_json.return_value = {
                "module_id": "M00001",
                "reactions": [],
            }
            imputer = Mock()
            imputer.impute_module.side_effect = lambda data, fixes: data
            with (
                patch.object(subject, "KEGGExtractor", return_value=extractor),
                patch.object(subject, "KEGGImputer", return_value=imputer),
                patch.object(subject, "_map_all_reactions") as mapper,
                patch.object(
                    subject,
                    "abstract_reactions",
                    side_effect=save_result,
                ) as abstract,
            ):
                result = subject.build_abs(
                    output_path,
                    input_path=input_path,
                )
                self.assertEqual(result["examples"], [])
                mapper.assert_called_once()
                abstract.assert_called_once()
                subject.build_abs(output_path)
                extractor.build_module_json.assert_called_once()

    def test_build_rc_and_validation(self) -> None:
        """Cluster reaction centers and validate malformed abstract inputs."""
        graph = nx.Graph()
        graph.add_node(1, element="C", charge=0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_path = root / "abs.json"
            output_path = root / "rc.json"
            source = {
                "meta": {"name": "old"},
                "examples": [
                    {
                        "rules": [
                            {"id": "r1", "rule": "C>>C"},
                            {"id": "r2", "rule": "N>>N"},
                        ]
                    }
                ],
            }
            source_path.write_text(json.dumps(source), encoding="utf-8")
            clusterer = Mock()
            clusterer.fit_graphs.return_value = [0, 0]
            tpool = {
                "class:0": {
                    "rc": {},
                }
            }
            with (
                patch.object(
                    subject,
                    "_reaction_center_with_charge_changes",
                    return_value=graph,
                ),
                patch.object(subject, "its_to_rsmi", return_value="rule"),
                patch.object(subject, "RCCluster", return_value=clusterer),
                patch.object(
                    subject,
                    "records_to_tpool",
                    return_value=tpool,
                ),
                patch.object(subject, "version", return_value="1.0"),
                patch.object(subject, "save_abstract_network") as save,
            ):
                result = subject.build_rc(source_path, output_path)
            self.assertEqual(result["meta"]["clustering"]["class_count"], 1)
            self.assertEqual(
                result["examples"][0]["rules"][0]["format"],
                "typesGH",
            )
            save.assert_called_once()

            source_path.write_text(
                json.dumps({"meta": {}, "examples": []}),
                encoding="utf-8",
            )
            with (
                patch.object(subject, "RCCluster", Mock()),
                self.assertRaises(ValueError),
            ):
                subject.build_rc(source_path, output_path)
            source_path.write_text(
                json.dumps(
                    {
                        "meta": {},
                        "examples": [{"rules": [{"id": "r1", "rule": None}]}],
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch.object(subject, "RCCluster", Mock()),
                self.assertRaisesRegex(ValueError, "r1"),
            ):
                subject.build_rc(source_path, output_path)

    def test_build_rc_requires_syntemp(self) -> None:
        """Explain the optional dependency when RC clustering is requested."""
        with (
            patch.object(subject, "RCCluster", None),
            self.assertRaisesRegex(RuntimeError, "SynTemp"),
        ):
            subject.build_rc()

    def test_charge_changes_and_cli(self) -> None:
        """Include charge-only atoms and dispatch both CLI execution modes."""
        full = nx.Graph()
        full.add_node(
            1,
            element="Fe",
            charge=1,
            typesGH=(("*", "*", "*", 1), ("*", "*", "*", 0)),
            atom_map=1,
        )
        full.add_node(
            2,
            element="S",
            charge=0,
            typesGH=(("*", "*", "*", 0), ("*", "*", "*", 0)),
            atom_map=2,
        )
        full.add_edge(1, 2, order=1)
        core = nx.Graph()
        core.add_node(2)
        with patch.object(subject, "rsmi_to_its", side_effect=[full, core]):
            result = subject._reaction_center_with_charge_changes("rule")
        self.assertIn(1, result)
        self.assertTrue(result.has_edge(1, 2))

        args = Namespace(
            rc_only=False,
            abs_output=Path("abs.json"),
            rc_output=Path("rc.json"),
            input=None,
        )
        rc_data = {"meta": {"clustering": {"class_count": 3}}}
        with (
            patch.object(subject, "_parse_args", return_value=args),
            patch.object(subject, "build_abs") as build_abs,
            patch.object(subject, "build_rc", return_value=rc_data),
            patch("builtins.print") as printer,
        ):
            subject.main()
        build_abs.assert_called_once()
        self.assertEqual(printer.call_count, 2)
        args.rc_only = True
        with (
            patch.object(subject, "_parse_args", return_value=args),
            patch.object(subject, "build_abs") as build_abs,
            patch.object(subject, "build_rc", return_value=rc_data),
            patch("builtins.print"),
        ):
            subject.main()
        build_abs.assert_not_called()


if __name__ == "__main__":
    unittest.main()
