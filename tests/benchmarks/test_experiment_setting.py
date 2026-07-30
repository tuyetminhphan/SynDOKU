import time
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from syndoku.benchmarks.experiment_setting import (
    BenchmarkTimeoutError,
    DEFAULT_BASE_SOLVER_KWARGS,
    DEFAULT_CONFIGURATIONS,
    DEFAULT_RUN_TIMEOUT_SEC,
    NUMERIC_COLUMNS,
    RESULT_COLUMNS,
    call_with_timeout,
    aggregate_traces,
    build_combined_results,
    canonicalize_ground_truth,
    completed_run_numbers,
    ensure_result_columns,
    get_existing_run_rows,
    get_mapping_value,
    infer_network_size,
    load_configurations_from_json,
    load_existing_results,
    make_failed_row,
    make_summary_rows,
    matching_existing_runs,
    next_run_number,
    normalize_benchmark_mode,
    normalize_cache_policy,
    normalize_configurations,
    normalize_job_order,
    normalize_networks,
    order_benchmark_jobs,
    run_once,
    safe_float,
    safe_int,
    select_configurations,
    sort_combined_results,
    trace_domain_reduction,
    trace_is_prune,
    validate_configuration,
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
                config["solver_kwargs"]["composition"],
                composition,
            )

    def test_default_base_solver_kwargs_are_shared_by_all_configs(self):
        base_keys = set(DEFAULT_BASE_SOLVER_KWARGS)
        for config in DEFAULT_CONFIGURATIONS.values():
            self.assertTrue(base_keys.isdisjoint(config["solver_kwargs"]))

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

    def test_scalar_configuration_and_trace_helpers(self):
        """Exercise tolerant conversions, validation, and trace aggregation."""
        self.assertEqual(safe_int("3"), 3)
        self.assertEqual(safe_int("bad", 4), 4)
        self.assertEqual(safe_float("2.5"), 2.5)
        self.assertEqual(safe_float(None, 7.0), 7.0)
        self.assertEqual(get_mapping_value({"x": "5"}, "x"), 5)
        self.assertEqual(get_mapping_value(None, "x", 9), 9)
        self.assertEqual(normalize_job_order("blocked"), "config_major")
        self.assertEqual(normalize_job_order("shuffle"), "random")
        with self.assertRaises(ValueError):
            normalize_job_order("bad")
        config = {flag: False for flag in ("M", "I/O", "C", "F", "S")}
        self.assertEqual(validate_configuration("B", config)["solver_kwargs"], {})
        with self.assertRaises(ValueError):
            validate_configuration("B", {})
        with self.assertRaises(TypeError):
            validate_configuration("B", {**config, "solver_kwargs": []})
        self.assertEqual(list(normalize_configurations({"B": config})), ["B"])
        self.assertEqual(list(select_configurations({"B": config}, ["B"])), ["B"])
        with self.assertRaises(KeyError):
            select_configurations({"B": config}, ["missing"])

        trace = SimpleNamespace(
            kind="domain",
            event="wipeout",
            result=False,
            before_sizes={"A": 3},
            after_sizes={"A": 1},
        )
        self.assertEqual(trace_domain_reduction(trace), 2)
        self.assertTrue(trace_is_prune(trace))
        exact = SimpleNamespace(
            kind="exact",
            event="failure",
            result=False,
            before_sizes={},
            after_sizes={},
        )
        self.assertFalse(trace_is_prune(exact))
        aggregate = aggregate_traces([trace, exact])
        self.assertEqual(aggregate["domain_reductions"], 2)
        self.assertEqual(aggregate["pruning_count"], 1)

    def test_file_configuration_and_network_helpers(self):
        """Load configurations, ground truth, networks, and inferred sizes."""
        config = {flag: False for flag in ("M", "I/O", "C", "F", "S")}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "configs.json"
            config_path.write_text(json.dumps({"B": config}), encoding="utf-8")
            self.assertEqual(list(load_configurations_from_json(config_path)), ["B"])
            config_path.write_text("[]", encoding="utf-8")
            with self.assertRaises(TypeError):
                load_configurations_from_json(config_path)

            network = root / "custom.json"
            network.write_text(
                json.dumps(
                    {
                        "meta": {"n_molecules": 7},
                        "examples": [
                            {
                                "network": {"reactions": ["A>>A"]},
                                "molecules": [
                                    {"id": "C", "formula": "CH4", "smiles": "C"}
                                ],
                                "rules": [],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(infer_network_size("custom", network), 7)
            self.assertEqual(infer_network_size("custom", root / "missing"), "")
            self.assertEqual(len(normalize_networks(network)), 1)
            self.assertEqual(len(normalize_networks({"N": network})), 1)
            with self.assertRaises(ValueError):
                normalize_networks([])
            with self.assertRaises(FileNotFoundError):
                normalize_networks(root / "missing")
        self.assertEqual(canonicalize_ground_truth({"A": "OC"}), {"A": "CO"})

    def test_existing_rows_failed_rows_and_run_numbers(self):
        """Handle missing CSVs, summary rows, failures, and malformed run IDs."""
        self.assertTrue(load_existing_results(None).empty)
        config = {flag: False for flag in ("M", "I/O", "C", "F", "S")}
        failed = make_failed_row(
            network_name="network_2",
            network_path="/tmp/missing.json",
            config_name="B",
            config=config,
            repetition=1,
            exception=RuntimeError("boom"),
        )
        self.assertEqual(failed["Status"], "failed")
        run = self._run_row("performance", 1.0)
        run["Run"] = "2"
        summary = dict(run)
        summary["Row type"] = "mean"
        malformed = dict(run)
        malformed["Run"] = "bad"
        rows = ensure_result_columns(pd.DataFrame([run, summary, malformed]))
        runs = get_existing_run_rows(rows)
        self.assertEqual(len(runs), 2)
        self.assertEqual(
            completed_run_numbers(
                runs,
                network_name="NOG-test",
                network_path="/tmp/nog-test.json",
                config_name="B1",
            ),
            {2},
        )
        self.assertEqual(
            next_run_number(
                runs,
                network_name="NOG-test",
                network_path="/tmp/nog-test.json",
                config_name="B1",
            ),
            3,
        )

    def test_run_once_with_mocked_solver(self):
        """Assemble one diagnostic benchmark row from solver statistics."""
        config = {
            **{flag: True for flag in ("M", "I/O", "C", "F", "S")},
            "solver_kwargs": {},
        }
        problem = SimpleNamespace(
            symmetry_orbits=(("A", "B"),),
        )
        result = SimpleNamespace(
            info={
                "solution_count": 1,
                "stats": {
                    "nodes": 3,
                    "constraint_checks": {
                        "AtomBalance": 4,
                        "TemplateValidation": 5,
                    },
                },
            },
            elapsed_sec=0.25,
            solutions=[{"A": "C", "B": "O"}],
        )
        solver = SimpleNamespace(
            last_traces=[
                SimpleNamespace(
                    kind="domain",
                    event="prune",
                    result=False,
                    before_sizes={"A": 2},
                    after_sizes={"A": 1},
                )
            ],
            solve=lambda **_kwargs: result,
        )
        with (
            patch(
                "syndoku.benchmarks.experiment_setting.load_problem_and_ground_truth",
                return_value=(problem, {"A": "C", "B": "O"}),
            ),
            patch(
                "syndoku.benchmarks.experiment_setting.make_solver",
                return_value=solver,
            ),
            patch(
                "syndoku.benchmarks.experiment_setting.assess_solve_result",
                return_value={"correct_solution_indices": [0]},
            ),
            patch(
                "syndoku.benchmarks.experiment_setting.clear_benchmark_caches"
            ) as clear,
        ):
            row = run_once(
                network_name="network_2",
                network_path="/tmp/network_2.json",
                config_name="B",
                config=config,
                repetition=1,
                benchmark_mode="diagnostic",
            )
        self.assertEqual(row["Correct sol."], 1)
        self.assertEqual(row["Dom. red."], 1)
        self.assertEqual(row["Nodes"], 3)
        clear.assert_called_once()

    def test_combined_result_ordering(self):
        """Sort run and summary rows by requested network/configuration order."""
        first = self._run_row("performance", 1.0)
        first.update({"Network": "B", "Config.": "B2", "Run": "bad"})
        second = self._run_row("performance", 2.0)
        second.update({"Network": "A", "Config.": "B1", "Run": 1})
        rows = ensure_result_columns(pd.DataFrame([first, second]))
        sorted_rows = sort_combined_results(
            rows,
            network_order=["A", "B"],
            config_order=["B1", "B2"],
        )
        self.assertEqual(sorted_rows.iloc[0]["Network"], "A")
        combined = build_combined_results(
            rows,
            network_order=["A", "B"],
            config_order=["B1", "B2"],
            summary_grouping="network_size",
        )
        self.assertGreater(len(combined), len(rows))


if __name__ == "__main__":
    unittest.main()
