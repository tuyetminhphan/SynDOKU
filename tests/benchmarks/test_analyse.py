import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from syndoku.benchmarks.analyse import (
    OUTPUT_COLUMNS,
    analyze_networks_to_csv,
    relation_density_percent,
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


if __name__ == "__main__":
    unittest.main()
