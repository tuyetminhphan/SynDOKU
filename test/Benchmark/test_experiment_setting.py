import unittest

import pandas as pd

from syndoku.Benchmark.experiment_setting import (
    DEFAULT_CONFIGURATIONS,
    RESULT_COLUMNS,
    ensure_result_columns,
    infer_network_size,
    make_summary_rows,
    matching_existing_runs,
    normalize_benchmark_mode,
    normalize_cache_policy,
    order_benchmark_jobs,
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

        self.assertEqual(normalize_cache_policy("clear"), "cold")
        self.assertEqual(normalize_cache_policy("warm"), "shared")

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

    def test_summary_can_group_independent_networks_by_size(self):
        rows = []
        for seed, elapsed in zip(range(41, 47), range(1, 7)):
            row = self._run_row("performance", float(elapsed))
            row.update(
                {
                    "Network": f"network_42_seed{seed}",
                    "Network size": 42,
                    "Data path": f"/tmp/network_42_seed{seed}.json",
                }
            )
            rows.append(row)

        summaries = make_summary_rows(
            ensure_result_columns(pd.DataFrame(rows)),
            summary_grouping="network_size",
        )

        self.assertEqual(list(summaries["Row type"]), ["mean", "std"])
        self.assertEqual(set(summaries["Network"]), {"NOG-42"})
        self.assertEqual(set(summaries["Network size"]), {42})
        self.assertAlmostEqual(summaries.iloc[0]["Time (s)"], 3.5)
        self.assertAlmostEqual(summaries.iloc[1]["Time (s)"], 1.870828693)

    def test_network_size_is_inferred_from_seeded_filename(self):
        self.assertEqual(
            infer_network_size(
                "network_126_seed46",
                "/tmp/network_126_seed46.json",
            ),
            126,
        )

    def test_interleaved_order_is_seeded_and_repeat_blocked(self):
        jobs = [
            {
                "network_name": "NOG-test",
                "config_name": config,
                "repetition": repetition,
            }
            for config in ("B0", "B1", "B2")
            for repetition in (1, 2)
        ]
        first = order_benchmark_jobs(jobs, job_order="interleaved", random_seed=7)
        second = order_benchmark_jobs(jobs, job_order="interleaved", random_seed=7)
        self.assertEqual(first, second)
        self.assertEqual([job["repetition"] for job in first], [1, 1, 1, 2, 2, 2])
        self.assertEqual(
            {job["config_name"] for job in first[:3]},
            {"B0", "B1", "B2"},
        )

    def test_b12_uses_lex_order_only(self):
        config = DEFAULT_CONFIGURATIONS["B12"]
        solver_kwargs = config["solver_kwargs"]

        self.assertTrue(config["S"])
        self.assertTrue(config["A"])
        self.assertTrue(config["T"])
        self.assertTrue(config["M"])
        self.assertTrue(config["F"])
        self.assertFalse(config["I/O"])
        self.assertFalse(config["C"])
        self.assertTrue(solver_kwargs["use_symmetry_lex_leader"])
        self.assertFalse(solver_kwargs["use_symmetry_no_good"])
        self.assertFalse(solver_kwargs["use_symmetry_dominance"])

    def test_csv_schema_omits_verbose_provenance(self):
        excluded = {
            "Study ID",
            "Code fingerprint",
            "Config fingerprint",
            "Data SHA256",
            "SynKit version",
            "Cache policy",
            "Job order",
        }
        self.assertTrue(excluded.isdisjoint(RESULT_COLUMNS))
        self.assertIn("Random seed", RESULT_COLUMNS)

        legacy = self._run_row("performance", 1.0)
        legacy.update({column: "legacy" for column in excluded})
        normalized = ensure_result_columns(pd.DataFrame([legacy]))
        self.assertTrue(excluded.isdisjoint(normalized.columns))


if __name__ == "__main__":
    unittest.main()
