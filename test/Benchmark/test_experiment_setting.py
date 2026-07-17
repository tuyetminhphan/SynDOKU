import unittest

import pandas as pd

from syndoku.Benchmark.experiment_setting import (
    RESULT_COLUMNS,
    ensure_result_columns,
    make_summary_rows,
    matching_existing_runs,
    normalize_benchmark_mode,
)


class TestBenchmarkModes(unittest.TestCase):
    def _run_row(self, mode: str, elapsed: float) -> dict:
        row = {column: 0 for column in RESULT_COLUMNS}
        row.update(
            {
                "Network": "NOG-test",
                "Data path": "/tmp/nog-test.json",
                "Config.": "B1",
                "Benchmark mode": mode,
                "Row type": "run",
                "Run": 1,
                "Time (s)": elapsed,
                "Status": "ok",
                "Error": "",
            }
        )
        return row

    def test_mode_validation(self):
        self.assertEqual(normalize_benchmark_mode(" Performance "), "performance")
        self.assertEqual(normalize_benchmark_mode("DIAGNOSTIC"), "diagnostic")
        with self.assertRaises(ValueError):
            normalize_benchmark_mode("mixed")

    def test_legacy_rows_are_diagnostic(self):
        legacy = self._run_row("diagnostic", 2.0)
        legacy.pop("Benchmark mode")
        normalized = ensure_result_columns(pd.DataFrame([legacy]))
        self.assertEqual(normalized.iloc[0]["Benchmark mode"], "diagnostic")

    def test_modes_have_independent_matching_and_summaries(self):
        rows = pd.DataFrame(
            [
                self._run_row("performance", 1.0),
                self._run_row("diagnostic", 2.0),
            ]
        )
        rows = ensure_result_columns(rows)

        performance_rows = matching_existing_runs(
            rows,
            network_name="NOG-test",
            network_path="/tmp/nog-test.json",
            config_name="B1",
            benchmark_mode="performance",
        )
        self.assertEqual(len(performance_rows), 1)

        summaries = make_summary_rows(rows)
        self.assertEqual(len(summaries), 2)
        self.assertEqual(set(summaries["Benchmark mode"]), {"performance"})

        diagnostic_only = rows.loc[rows["Benchmark mode"] == "diagnostic"].copy()
        self.assertTrue(make_summary_rows(diagnostic_only).empty)


if __name__ == "__main__":
    unittest.main()
