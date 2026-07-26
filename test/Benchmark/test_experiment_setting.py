import time
import unittest

import pandas as pd

from syndoku.Benchmark.experiment_setting import (
    BenchmarkTimeoutError,
    DEFAULT_BASE_SOLVER_KWARGS,
    DEFAULT_CONFIGURATIONS,
    DEFAULT_RUN_TIMEOUT_SEC,
    NUMERIC_COLUMNS,
    RESULT_COLUMNS,
    call_with_timeout,
    ensure_result_columns,
    infer_network_size,
    make_solver,
    make_summary_rows,
    matching_existing_runs,
    normalize_benchmark_mode,
    normalize_cache_policy,
    order_benchmark_jobs,
)


class TestBenchmarkModes(unittest.TestCase):
    def test_default_run_timeout_is_thirty_minutes(self):
        self.assertEqual(DEFAULT_RUN_TIMEOUT_SEC, 30 * 60)

    def test_call_with_timeout_interrupts_slow_work(self):
        with self.assertRaises(BenchmarkTimeoutError):
            call_with_timeout(
                lambda: time.sleep(0.05),
                timeout_sec=0.01,
            )

    def test_call_with_timeout_can_be_disabled(self):
        self.assertEqual(call_with_timeout(lambda: "ok", None), "ok")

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
        self.assertEqual(len(summaries), 4)
        self.assertEqual(
            list(summaries["Row type"]),
            ["mean", "std", "median", "iqr"],
        )
        self.assertEqual(set(summaries["Benchmark mode"]), {"performance"})

        diagnostic_only = rows.loc[rows["Benchmark mode"] == "diagnostic"].copy()
        self.assertTrue(make_summary_rows(diagnostic_only).empty)

    def test_resume_rejects_rows_from_an_old_config_definition(self):
        old_b3 = self._run_row("performance", 1.0)
        old_b3.update(
            {
                "Config.": "B3",
                "A": True,
                "T": True,
                "M": False,
                "I/O": False,
                "C": False,
                "F": False,
                "S": False,
            }
        )
        rows = ensure_result_columns(pd.DataFrame([old_b3]))

        matched = matching_existing_runs(
            rows,
            network_name="NOG-test",
            network_path="/tmp/nog-test.json",
            config_name="B3",
            config=DEFAULT_CONFIGURATIONS["B3"],
            benchmark_mode="performance",
        )

        self.assertTrue(matched.empty)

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

        self.assertEqual(
            list(summaries["Row type"]),
            ["mean", "std", "median", "iqr"],
        )
        self.assertEqual(set(summaries["Network"]), {"NOG-42"})
        self.assertEqual(set(summaries["Network size"]), {42})
        self.assertAlmostEqual(summaries.iloc[0]["Time (s)"], 3.5)
        self.assertAlmostEqual(summaries.iloc[1]["Time (s)"], 1.870828693)
        self.assertAlmostEqual(summaries.iloc[2]["Time (s)"], 3.5)
        self.assertAlmostEqual(summaries.iloc[3]["Time (s)"], 2.5)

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

    def test_default_ablation_configurations(self):
        self.assertEqual(
            tuple(DEFAULT_CONFIGURATIONS),
            tuple(f"B{i}" for i in range(17)),
        )

        expected = {
            "B0": (False, False, False, False, False),
            "B1": (True, False, False, False, False),
            "B2": (False, True, False, False, False),
            "B3": (False, False, True, False, False),
            "B4": (True, True, False, False, False),
            "B5": (True, False, True, False, False),
            "B6": (False, True, True, False, False),
            "B7": (True, True, True, False, False),
            "B8": (True, False, False, True, False),
            "B9": (False, False, True, True, False),
            "B10": (True, True, False, True, False),
            "B11": (False, True, True, True, False),
            "B12": (True, True, True, True, False),
            "B13": (False, False, True, True, True),
            "B14": (True, True, False, True, True),
            "B15": (False, True, True, True, True),
            "B16": (True, True, True, True, True),
        }
        for name, (mass, io, composition, frontier, symmetry) in expected.items():
            config = DEFAULT_CONFIGURATIONS[name]
            self.assertEqual(config["M"], mass)
            self.assertEqual(config["I/O"], io)
            self.assertEqual(config["C"], composition)
            self.assertEqual(config["F"], frontier)
            self.assertEqual(config["S"], symmetry)
            self.assertEqual(
                config["solver_kwargs"]["composition_poset_pruning"],
                composition,
            )
            self.assertNotIn(
                "exhaustive_formula_pruning",
                config["solver_kwargs"],
            )

    def test_default_base_solver_kwargs_are_shared_by_all_configs(self):
        base_keys = set(DEFAULT_BASE_SOLVER_KWARGS)
        for config in DEFAULT_CONFIGURATIONS.values():
            self.assertTrue(config["A"])
            self.assertTrue(config["T"])
            self.assertTrue(base_keys.isdisjoint(config["solver_kwargs"]))

    def test_letter_selector_settings_are_fixed_across_configs(self):
        selector_settings = {
            make_solver(config).use_io_selector_bonus
            for config in DEFAULT_CONFIGURATIONS.values()
        }
        self.assertEqual(selector_settings, {True})

    def test_config_cannot_override_shared_letter_selector(self):
        config = dict(DEFAULT_CONFIGURATIONS["B0"])
        config["solver_kwargs"] = {
            **config["solver_kwargs"],
            "use_io_selector_bonus": False,
        }

        solver = make_solver(
            config,
            base_solver_kwargs={
                **DEFAULT_BASE_SOLVER_KWARGS,
                "use_io_selector_bonus": True,
            },
        )

        self.assertTrue(solver.use_io_selector_bonus)

    def test_exhaustive_formula_pruning_is_always_disabled(self):
        config = dict(DEFAULT_CONFIGURATIONS["B3"])
        config["solver_kwargs"] = {
            **config["solver_kwargs"],
            "exhaustive_formula_pruning": True,
        }

        solver = make_solver(config)

        self.assertTrue(solver.composition_poset_pruning)
        self.assertFalse(solver.exhaustive_formula_pruning)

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

    def test_numeric_schema_contains_only_requested_metrics(self):
        self.assertEqual(
            NUMERIC_COLUMNS,
            [
                "Time (s)",
                "Sol.",
                "Correct sol.",
                "Nodes",
                "Bal.",
                "Mech.",
                "Dom. red.",
            ],
        )

        legacy = self._run_row("performance", 1.0)
        legacy["Branches"] = 99
        normalized = ensure_result_columns(pd.DataFrame([legacy]))
        self.assertNotIn("Branches", normalized.columns)


if __name__ == "__main__":
    unittest.main()
