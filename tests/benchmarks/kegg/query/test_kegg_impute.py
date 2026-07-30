"""Tests for :mod:`syndoku.benchmarks.kegg.query.kegg_impute`."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from syndoku.benchmarks.kegg.query.kegg_impute import KEGGImputer


class TestKEGGImputer(unittest.TestCase):
    """Exercise molecule/reaction repairs at module and pathway level."""

    def setUp(self) -> None:
        """Create a lightweight extractor substitute."""
        self.extractor = Mock()
        self.extractor.make_hydrogens_explicit = False
        self.extractor.atom_map_reactions.side_effect = lambda values, **kwargs: {
            key: f"mapped:{value}" for key, value in values.items()
        }
        self.extractor.build_missing_compound_report.side_effect = (
            lambda equations, compounds: {
                "missing_compounds": [],
                "missing_compound_ids": sorted(
                    key for key, value in compounds.items() if not value.get("smiles")
                ),
                "reactions_involving_missing": [],
            }
        )
        self.extractor.save_json.side_effect = lambda data, path: (
            Path(path).write_text("saved") if path else None
        )
        self.imputer = KEGGImputer(extractor=self.extractor)
        self.module = {
            "module_id": "M1",
            "molecules": [
                {"id": "C00001", "name": "one", "smiles": "O"},
                {"id": "C00002", "name": "two", "smiles": None},
            ],
            "reactions": [
                {
                    "id": "R1",
                    "reaction": "C00001 => C00002",
                    "smiles": None,
                    "rule": None,
                }
            ],
            "missing": {},
        }

    def test_static_fix_helpers(self) -> None:
        """Split, apply, order, and infer repair records."""
        reaction_fixes, molecule_fixes = self.imputer._split_fixes(
            [
                {"id": "R1", "reaction": "C00002 => C00001"},
                {"id": "C00002", "smiles": "CO"},
            ],
            reaction_id_key="id",
            equation_key="reaction",
        )
        self.assertEqual(len(reaction_fixes), 1)
        self.assertEqual(len(molecule_fixes), 1)

        reactions = [dict(self.module["reactions"][0])]
        edited = self.imputer._apply_reaction_fixes(
            reactions,
            reaction_fixes + [{"id": "missing", "reaction": "x"}],
            reaction_id_key="id",
            equation_key="reaction",
        )
        self.assertEqual(edited, {"R1"})
        self.assertIsNone(reactions[0]["smiles"])

        molecules = {"C00001": {"id": "C00001", "smiles": "O"}}
        changed = self.imputer._apply_molecule_fixes(
            molecules,
            molecule_fixes + [{"name": "ignored"}],
        )
        self.assertEqual(changed, {"C00002"})
        restored = self.imputer._restore_molecule_list(
            [{"id": "C00001"}],
            molecules,
        )
        self.assertEqual([item["id"] for item in restored], ["C00001", "C00002"])
        self.assertEqual(
            self.imputer._infer_impacted_reaction_ids(
                self.module["reactions"],
                {"C00002"},
                reaction_id_key="id",
                equation_key="reaction",
            ),
            {"R1"},
        )

    def test_impute_module_rebuilds_impacted_reactions(self) -> None:
        """Rebuild RSMI, rules, missing summaries, and optional output."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "module.json"
            updated = self.imputer.impute_module(
                self.module,
                [
                    {"id": "R1", "reaction": "C00002 => C00001"},
                    {"id": "C00002", "name": "two", "smiles": "CO"},
                ],
                save_as=str(output),
            )
            self.assertEqual(updated["reactions"][0]["smiles"], "CO>>O")
            self.assertEqual(updated["reactions"][0]["rule"], "mapped:CO>>O")
            self.assertEqual(updated["missing"]["missing_compound_ids"], [])
            self.assertEqual(self.module["molecules"][1]["smiles"], None)
            self.assertEqual(output.read_text(), "saved")

    def test_impute_pathway_and_empty_rebuild(self) -> None:
        """Apply fixes independently to every pathway module."""
        pathway = {
            "pathway_id": "p",
            "by_module": {
                "M1": self.module,
                "M2": {**self.module, "module_id": "M2"},
            },
        }
        updated = self.imputer.impute_pathway(
            pathway,
            [{"id": "C00002", "smiles": "CO"}],
        )
        self.assertEqual(set(updated["by_module"]), {"M1", "M2"})
        self.assertEqual(updated["missing"]["missing_compound_ids"], [])
        self.imputer._rebuild_reaction_fields(
            self.module["reactions"],
            self.module["molecules"],
            set(),
        )
        self.extractor.atom_map_reactions.reset_mock()
        self.imputer._rebuild_reaction_fields(
            [{"id": "R", "reaction": None}],
            self.module["molecules"],
            {"R", "missing"},
        )
        self.extractor.atom_map_reactions.assert_not_called()


if __name__ == "__main__":
    unittest.main()
