"""Tests for :mod:`syndoku.benchmarks.make_abs`."""

import json
import tempfile
import unittest
from pathlib import Path

from syndoku.benchmarks.make_abs import (
    _excel_entity_labels,
    _extract_rxn_and_temp,
    _split_rsmi,
    abstract_reactions,
    get_molecule_set,
    process_reactions,
    sort_reactions_by_pattern,
)


class TestMakeAbstract(unittest.TestCase):
    """Test reaction parsing, cleaning, entity label assignment, and output."""

    def test_small_helpers_and_errors(self) -> None:
        """Exercise canonical splitting, entity label numbering, and cleaning."""
        reactants, products = _split_rsmi("CC.O>>CCO")
        self.assertEqual(len(reactants), 2)
        self.assertEqual(len(products), 1)
        with self.assertRaises(ValueError):
            _split_rsmi("CC")
        self.assertEqual(_excel_entity_labels(0), "A")
        self.assertEqual(_excel_entity_labels(26), "AA")
        with self.assertRaises(ValueError):
            _excel_entity_labels(-1)
        self.assertEqual(get_molecule_set("B+A"), ["A", "B"])
        self.assertEqual(process_reactions(["A>>A", "A+B>>C", "B+A>>C"]), ["A+B>>C"])
        self.assertEqual(sort_reactions_by_pattern(["A+B>>C", "A>>B"])[0], "A>>B")

    def test_extract_module_and_pathway_templates(self) -> None:
        """Read mapped rules from module-like and pathway-like records."""
        module = {
            "reactions": [
                {"id": "R1", "smiles": "C>>N", "rule": "rule"},
                {"id": "R2", "smiles": None, "rule": "ignored"},
            ]
        }
        reactions, pool = _extract_rxn_and_temp(data=module)
        self.assertEqual(reactions, ["C>>N"])
        self.assertEqual(pool, {"R1": "rule"})
        reactions, pool = _extract_rxn_and_temp(
            data={"by_module": {"M1": module}},
            tpool={"external": "x"},
        )
        self.assertEqual(pool, {"M1:R1": "rule", "external": "x"})
        self.assertEqual(
            _extract_rxn_and_temp(["C>>N"], tpool={"x": "y"}), (["C>>N"], {"x": "y"})
        )
        self.assertEqual(_extract_rxn_and_temp(data={}), ([], {}))

    def test_abstract_reactions_and_json(self) -> None:
        """Create appearance- and sorted-order abstractions."""
        data = {
            "by_module": {
                "M1": {
                    "reactions": [
                        {"id": "R1", "smiles": "C.N>>CN", "rule": "C.N>>CN"},
                        {"id": "R2", "smiles": "CN>>C.N", "rule": "CN>>C.N"},
                    ]
                }
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "abstract.json"
            network = abstract_reactions(
                data=data,
                clean_and_dedup=True,
                reaction_pattern_order="ascending",
                save_as=str(output),
            )
            saved = json.loads(output.read_text())
            self.assertEqual(len(network.spool), 3)
            rules = {
                record["id"]: record["rule"] for record in saved["examples"][0]["rules"]
            }
            self.assertEqual(rules["M1:R1"], "C.N>>CN")
            self.assertEqual(network.ground_truth["A"], network.spool[0])

        sorted_network = abstract_reactions(
            ["N>>C"],
            order="sorted",
            canonicalize=False,
            save_as=None,
        )
        self.assertEqual(sorted_network.spool, ["C", "N"])
        with self.assertRaises(ValueError):
            abstract_reactions(["C>>N"], order="bad", save_as=None)


if __name__ == "__main__":
    unittest.main()
