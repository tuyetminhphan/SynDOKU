"""Tests for :mod:`syndoku.benchmarks.kegg.query.kegg_extract`."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rdkit import Chem

from syndoku.benchmarks.kegg.query.kegg_extract import (
    GraphormerMapper,
    KEGGExtractor,
)


class _Client:
    """Serve deterministic KEGG flat-file responses."""

    responses = {
        "get/path": "MODULE     hsa_M00001 first\nMODULE     M00002 second",
        "get/M00001": "REACTION   R00001 R00002\n            R00001",
        "get/M00002": "REACTION   R00002",
        "get/rn:R00001": "EQUATION   C00001 => C00002",
        "get/rn:R00002": "NAME       no equation",
        "get/cpd:C00001": "NAME       Water;",
        "get/cpd:C00002": "NAME       Methanol;",
    }

    def get_text(self, path: str) -> str:
        """Return one mandatory response."""
        return self.responses[path]

    def get_optional_text(self, path: str) -> str | None:
        """Return a MOL block for water and no block otherwise."""
        if path == "get/cpd:C00001/mol":
            return Chem.MolToMolBlock(Chem.MolFromSmiles("O"))
        return None


class _Mapper:
    """Return a visibly mapped placeholder reaction."""

    def map_reaction(self, reaction_smiles: str) -> str:
        """Prefix mapped reactions."""
        return f"mapped:{reaction_smiles}"


class TestGraphormerMapper(unittest.TestCase):
    """Exercise the Graphormer adapter independently of the model."""

    def test_mapping_and_error_policy(self) -> None:
        """Format mapped reactions and optionally suppress mapper errors."""
        reaction = Mock()
        reaction.__format__ = Mock(return_value="mapped")
        with patch(
            "syndoku.benchmarks.kegg.query.kegg_extract._chython_smiles",
            return_value=reaction,
        ):
            mapper = GraphormerMapper()
            self.assertEqual(mapper.map_reaction("C>>C"), "mapped")
            reaction.attention_mapping.assert_called_once_with()
            with patch.object(mapper, "map_reaction", side_effect=ValueError):
                self.assertEqual(mapper.map_reactions(["bad"]), [None])
                mapper.ignore_errors = False
                with self.assertRaises(ValueError):
                    mapper.map_reactions(["bad"])
        with patch(
            "syndoku.benchmarks.kegg.query.kegg_extract._chython_smiles",
            None,
        ):
            with self.assertRaises(ImportError):
                GraphormerMapper()


class TestKEGGExtractor(unittest.TestCase):
    """Exercise extraction, mapping adapters, reports, and JSON builders."""

    def setUp(self) -> None:
        """Create an extractor backed by deterministic records."""
        self.extractor = KEGGExtractor(
            client=_Client(),
            mapper_cls=_Mapper,
            make_hydrogens_explicit=False,
        )

    def test_flat_file_accessors(self) -> None:
        """Read pathway modules, reactions, equations, names, and MOL blocks."""
        self.assertEqual(
            self.extractor.get_modules_from_pathway("path"),
            ["M00001", "M00002"],
        )
        self.assertEqual(
            self.extractor.get_reaction_ids_from_module("M00001"),
            ["R00001", "R00002"],
        )
        self.assertEqual(
            self.extractor.get_equation_for_reaction("R00001"),
            "C00001 => C00002",
        )
        self.assertIsNone(self.extractor.get_equation_for_reaction("R00002"))
        self.assertEqual(
            self.extractor.get_module_equations("M00001"),
            {
                "R00001": "C00001 => C00002",
                "R00002": None,
            },
        )
        self.assertEqual(
            self.extractor.get_pathway_equations("path"),
            {
                "M00001": {
                    "R00001": "C00001 => C00002",
                    "R00002": None,
                },
                "M00002": {"R00002": None},
            },
        )
        self.assertEqual(self.extractor.get_compound_name("C00001"), "Water")
        self.assertEqual(self.extractor.get_compound_molblock("C00001")[:3], "\n  ")
        self.assertIsNone(self.extractor.get_compound_molblock("C00002"))

    def test_compounds_reactions_mapping_and_reports(self) -> None:
        """Build compound and reaction tables and map complete reactions."""
        compounds = self.extractor.build_compound_table(["C00001", "C00002"])
        self.assertEqual(compounds["C00001"]["smiles"], "O")
        self.assertIsNone(compounds["C00002"]["smiles"])
        parsed = {
            "R00001": __import__(
                "syndoku.benchmarks.kegg.query.kegg_parse",
                fromlist=["parse_equation"],
            ).parse_equation("C00001 => C00002")
        }
        smiles, missing = self.extractor.build_reaction_smiles_dict(
            parsed,
            compounds,
        )
        self.assertEqual(smiles, {"R00001": "O>>"})
        self.assertEqual(missing["R00001"]["products"], ["C00002"])

        mapped = self.extractor.atom_map_reactions(
            {
                "good": "O>>O",
                "empty": "",
                "left": ">>O",
            }
        )
        self.assertEqual(mapped["good"], "mapped:O>>O")
        self.assertIsNone(mapped["empty"])
        self.assertIsNone(mapped["left"])

        report = self.extractor.build_missing_compound_report(
            {"R": "C00001 => C00002"},
            compounds,
        )
        self.assertEqual(report["missing_compound_ids"], ["C00002"])
        self.assertEqual(report["reactions_involving_missing"], ["R"])

    def test_mapping_protocols_and_failure(self) -> None:
        """Support all documented mapper protocols."""

        class One:
            def map_reaction(self, value: str) -> str:
                return "a"

        class Many:
            def map_reactions(self, values: list[str]) -> list[str]:
                return ["b"]

        class Legacy:
            def get_attention_guided_atom_maps(self, values: list[str]) -> list[dict]:
                return [{"mapped_rxn": "c"}]

        self.assertEqual(self.extractor._map_one_reaction(One(), "x"), "a")
        self.assertEqual(self.extractor._map_one_reaction(Many(), "x"), "b")
        legacy = Legacy()
        self.assertEqual(self.extractor._map_one_reaction(legacy, "x"), "c")
        self.assertEqual(
            self.extractor._map_one_reaction(
                lambda value: {"mapped_reaction": value}, "d"
            ),
            "d",
        )
        with self.assertRaises(TypeError):
            self.extractor._map_one_reaction(object(), "x")

        class BrokenMapper:
            """Fail during mapper initialization."""

            def __init__(self) -> None:
                raise RuntimeError

        self.extractor.mapper_cls = BrokenMapper
        self.assertEqual(self.extractor.atom_map_reactions({"R": "O>>O"}), {"R": None})

    def test_json_builders_and_save(self) -> None:
        """Build module/pathway documents and save JSON when requested."""
        data = self.extractor.build_kegg_json(
            {"R00001": "C00001 => C00002", "Rnone": None},
            smiles_by_rid={"R00001": "O>>CO"},
            rules_by_rid={"R00001": "mapped"},
            molecules_by_cid={"C00001": {"name": "Water", "smiles": "O"}},
        )
        self.assertEqual(len(data["reactions"]), 1)
        self.assertEqual(data["molecules"][1]["id"], "C00002")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "module.json"
            with patch.object(
                KEGGExtractor,
                "build_compound_table",
                return_value={
                    "C00001": {"name": "Water", "smiles": "O"},
                    "C00002": {"name": "Methanol", "smiles": "CO"},
                },
            ):
                module = self.extractor.build_module_json("M00001", save_as=str(path))
                self.assertTrue(path.is_file())
                self.assertEqual(json.loads(path.read_text())["module_id"], "M00001")
                self.assertEqual(module["missing"]["missing_compound_ids"], [])

                pathway = self.extractor.build_pathway_json(
                    "path",
                    with_atom_maps=False,
                )
                self.assertEqual(pathway["modules"], ["M00001", "M00002"])
                self.assertIn("M00001", pathway["by_module"])

        self.extractor.save_json({"ignored": True}, None)


if __name__ == "__main__":
    unittest.main()
