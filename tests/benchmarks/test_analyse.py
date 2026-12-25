import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from syndoku.benchmarks.analyse import (
    OUTPUT_COLUMNS,
    _parse_abstract_side,
    analyze_io_groups,
    analyze_networks_to_csv,
    analyze_symmetry_relations,
    choose2,
    clean_abstract_reactions,
    infer_network_name,
    load_example,
    normalize_abstract_reaction,
    normalize_io_group_levels,
    normalize_networks,
    relation_density_percent,
    to_json_text,
)


class TestRelationDensity(unittest.TestCase):
    def test_relation_density_uses_all_unordered_entity_pairs(self):
        self.assertAlmostEqual(
            relation_density_percent(46, 42),
            100.0 * 46 / 861,
        )

    def test_relation_density_is_zero_without_possible_pairs(self):
        self.assertEqual(relation_density_percent(0, 0), 0.0)
        self.assertEqual(relation_density_percent(0, 1), 0.0)

    def test_analyze_networks_to_csv_writes_rounded_densities(self):
        row = {column: "" for column in OUTPUT_COLUMNS}
        row.update(
            {
                "Network": "network_42_seed1",
                "Data path": str(Path(__file__)),
                "|X|": 42,
                "|R|": 42,
                "dR": 3.0,
                "dRmax": 12,
                "N_1-1": 14,
                "P_1-1 (%)": 100.0 / 3.0,
                "N_1-m": 14,
                "P_1-m (%)": 100.0 / 3.0,
                "N_m-m": 14,
                "P_m-m (%)": 100.0 / 3.0,
                "Sym.": 2,
                "Iso.": 46,
                "Olig.": 247,
                "Iso. density (%)": relation_density_percent(46, 42),
                "Olig. density (%)": relation_density_percent(247, 42),
            }
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_csv = Path(temporary_directory) / "network_information.csv"

            with patch(
                "syndoku.benchmarks.analyse.analyze_network_file",
                return_value=row,
            ):
                result = analyze_networks_to_csv(
                    data_paths={
                        "network_42_seed1": Path(__file__),
                    },
                    output_csv=output_csv,
                    decimal_places=3,
                )

            saved = pd.read_csv(output_csv)

        self.assertEqual(list(result.columns), OUTPUT_COLUMNS)
        self.assertEqual(saved.loc[0, "Iso."], 46)
        self.assertEqual(saved.loc[0, "Olig."], 247)
        self.assertAlmostEqual(saved.loc[0, "Iso. density (%)"], 5.343)
        self.assertAlmostEqual(saved.loc[0, "Olig. density (%)"], 28.688)

    def test_reaction_normalization_and_cleaning(self):
        """Normalize coefficients and remove identities and duplicates."""
        self.assertEqual(_parse_abstract_side("A+A+2B"), {"A": 2, "B": 2})
        with self.assertRaises(ValueError):
            _parse_abstract_side("0A")
        with self.assertRaises(ValueError):
            normalize_abstract_reaction("A-B")
        first = normalize_abstract_reaction("B+A>>2C")
        second = normalize_abstract_reaction("A+B>>C+C")
        self.assertEqual(first, second)
        retained, total, identities, duplicates = clean_abstract_reactions(
            ["A+B>>C", "B+A>>C", "A+B>>B+A"]
        )
        self.assertEqual((len(retained), total, identities, duplicates), (1, 3, 1, 1))

    def test_general_path_and_json_helpers(self):
        """Normalize file inputs, derive names, and serialize special values."""
        self.assertEqual(choose2(4), 6)
        self.assertEqual(choose2(1), 0)
        self.assertEqual(infer_network_name("network_21.json"), "NOG-21")
        self.assertEqual(infer_network_name("plain.json"), "plain")
        self.assertEqual(to_json_text({"value": {1, 2}}), '{"value": "{1, 2}"}')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "network_1.json"
            second = root / "network_2.json"
            payload = {"examples": [{"network": ["A>>B"]}]}
            for path in (first, second):
                path.write_text(__import__("json").dumps(payload), encoding="utf-8")
            self.assertEqual(load_example(first), payload["examples"][0])
            self.assertEqual(len(normalize_networks(first)), 1)
            self.assertEqual(len(normalize_networks([first, second])), 2)
            self.assertEqual(len(normalize_networks({"custom": first})), 1)
            with self.assertRaises(FileNotFoundError):
                normalize_networks(root / "missing.json")
            with self.assertRaises(ValueError):
                normalize_networks([])
            with self.assertRaises(IndexError):
                load_example(first, 2)
            empty = root / "empty.json"
            empty.write_text('{"examples": []}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_example(empty)

    def test_symmetry_and_io_analysis(self):
        """Count pairwise orbit, isomer, and oligomer relations."""
        orbit = SimpleNamespace(entity_labels=("B", "A", "A"))
        symmetry = analyze_symmetry_relations([orbit, ("C",), ("D", "E", "F")])
        self.assertEqual(symmetry["n_orbits"], 2)
        self.assertEqual(symmetry["pairwise_relations"], 4)
        group = SimpleNamespace(
            ray=(1, 2),
            levels=[
                (2, ("C",)),
                (1, ("B", "A", "A")),
                ("invalid",),
                (3, ()),
            ],
        )
        self.assertEqual(
            normalize_io_group_levels(group),
            [(1, ("A", "B")), (2, ("C",))],
        )
        analysis = analyze_io_groups([group])
        self.assertEqual(analysis["isomer_relations"], 1)
        self.assertEqual(analysis["oligomer_relations"], 2)


if __name__ == "__main__":
    unittest.main()
