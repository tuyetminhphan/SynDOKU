"""Tests for :mod:`syndoku.benchmarks.milp.compare_results`."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from syndoku.benchmarks.milp.compare_results import compare_results, main


class TestCompareResults(unittest.TestCase):
    """Test paired result construction and its command-line wrapper."""

    def test_compare_and_main(self) -> None:
        """Pair successful rows and calculate comparable MILP statistics."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            backtrack_path = root / "backtrack.csv"
            milp_path = root / "milp.csv"
            output_path = root / "paired.csv"
            pd.DataFrame(
                [
                    {
                        "Network": "N",
                        "Network size": 2,
                        "Config.": "B1",
                        "Run": 1,
                        "Row type": "run",
                        "Status": "ok",
                        "Time (s)": 4,
                        "Sol.": 2,
                        "Correct sol.": 1,
                    },
                    {
                        "Network": "ignored",
                        "Row type": "mean",
                        "Status": "ok",
                    },
                ]
            ).to_csv(backtrack_path, index=False)
            pd.DataFrame(
                [
                    {
                        "Network": "N",
                        "Network size": 2,
                        "Reference config": "B1",
                        "Run": 1,
                        "Row type": "run",
                        "Status": "ok",
                        "Solve mode": "enumerate",
                        "MILP status": "optimal",
                        "Time (s)": 2,
                        "Sol.": 2,
                        "Correct sol.": 1,
                        "Solve rounds": 1,
                        "Invalid MILP candidates": 0,
                        "Binary variables": 4,
                        "Error": "",
                    }
                ]
            ).to_csv(milp_path, index=False)
            with patch("builtins.print") as printer:
                paired = compare_results(
                    backtrack_csv=backtrack_path,
                    milp_csv=milp_path,
                    output_csv=output_path,
                )
            self.assertTrue(output_path.is_file())
            self.assertEqual(paired.iloc[0]["Backtrack/MILP speedup"], 2)
            self.assertTrue(paired.iloc[0]["Same solution count"])
            self.assertGreaterEqual(printer.call_count, 2)
            with patch(
                "syndoku.benchmarks.milp.compare_results.compare_results"
            ) as compare:
                self.assertEqual(
                    main(
                        [
                            "--backtrack-csv",
                            str(backtrack_path),
                            "--milp-csv",
                            str(milp_path),
                            "--output",
                            str(output_path),
                        ]
                    ),
                    0,
                )
            compare.assert_called_once()


if __name__ == "__main__":
    unittest.main()
