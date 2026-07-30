"""Tests for :mod:`syndoku.benchmarks.milp.run_nog`."""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from syndoku.benchmarks.milp import run_nog as subject


class TestRunNoGoodMILP(unittest.TestCase):
    """Test MILP benchmark row management and orchestration."""

    def _options(self, output: Path) -> Namespace:
        """Return a minimal benchmark options namespace."""
        return Namespace(
            output=output,
            resume=False,
            summary_grouping="network",
            first_solution=False,
            max_solutions=None,
            reference_configs=["B15"],
            repeats=1,
            random_seed=1,
            benchmark_mode="performance",
            cache_policy="shared",
            timeout=1,
            decimals=12,
            objective="zero",
            mip_msg=False,
        )

    def test_paths_modes_and_flags(self) -> None:
        """Build stable paths and derive solve modes and reference flags."""
        paths = subject.network_paths("/tmp/data", sizes=[2], seeds=[3, 4])
        self.assertEqual(
            [path.name for path in paths],
            ["network_2_seed3.json", "network_2_seed4.json"],
        )
        options = self._options(Path("out.csv"))
        self.assertEqual(subject._solve_mode(options), "enumerate")
        options.first_solution = True
        self.assertEqual(subject._solve_mode(options), "first")
        options.first_solution = False
        options.max_solutions = 4
        self.assertEqual(subject._solve_mode(options), "enumerate-4")
        self.assertIn("mass", subject._reference_flags("B15"))
        with self.assertRaises(ValueError):
            subject._reference_flags("missing")
        self.assertEqual(set(subject._empty_row()), set(subject.RESULT_COLUMNS))

    def test_default_dataset_matches_seeded_ablation(self) -> None:
        """Cover every configured size and seed in stable order."""
        paths = subject.network_paths()
        self.assertEqual(
            len(paths),
            len(subject.DEFAULT_SIZES) * len(subject.DEFAULT_SEEDS),
        )
        self.assertEqual(
            paths[0].name,
            f"network_{subject.DEFAULT_SIZES[0]}_seed{subject.DEFAULT_SEEDS[0]}.json",
        )
        self.assertEqual(
            paths[-1].name,
            f"network_{subject.DEFAULT_SIZES[-1]}_seed{subject.DEFAULT_SEEDS[-1]}.json",
        )

    def test_solver_uses_shared_reference_settings(self) -> None:
        """Construct MILP with the pruning flags of the selected reference."""
        options = Namespace(decimals=12, objective="zero", mip_msg=False)
        solver = subject._make_solver(options, config_name="B16")
        self.assertTrue(solver.mass)
        self.assertTrue(solver.io)
        self.assertTrue(solver.composition)
        self.assertTrue(solver.lex_leader)
        self.assertEqual(solver.decimals, 12)
        self.assertFalse(solver.temp.explicit_h)
        self.assertFalse(solver.temp.implicit_temp)

    def test_cli_defaults_to_full_enumeration(self) -> None:
        """Enumerate all MILP solutions unless explicitly limited."""
        options = subject.build_parser().parse_args([])
        self.assertFalse(options.first_solution)
        self.assertIsNone(options.max_solutions)
        self.assertEqual(
            tuple(options.reference_configs),
            subject.DEFAULT_REFERENCE_CONFIGS,
        )

    def test_row_loading_replacement_and_summary(self) -> None:
        """Load old rows, replace matching runs, and summarize metrics."""
        row = subject._empty_row()
        row.update(
            {
                "Network": "network_2_seed1",
                "Network size": 2,
                "Config.": "MILP-B15",
                "Benchmark mode": "performance",
                "Row type": "run",
                "Run": 1,
                "Status": "ok",
                "Solve mode": "enumerate",
                "Time (s)": 2.0,
                "Sol.": 1,
            }
        )
        rows = subject._replace_run(pd.DataFrame(columns=subject.RESULT_COLUMNS), row)
        self.assertTrue(
            subject._completed(
                rows,
                network="network_2_seed1",
                config="MILP-B15",
                run=1,
                solve_mode="enumerate",
            )
        )
        replacement = dict(row, **{"Time (s)": 3.0})
        rows = subject._replace_run(rows, replacement)
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(subject._summary_rows(rows, grouping="network")), 4)
        self.assertEqual(len(subject._summary_rows(rows, grouping="network_size")), 4)
        with self.assertRaises(ValueError):
            subject._summary_rows(rows, grouping="bad")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.csv"
            pd.concat([rows, subject._summary_rows(rows, grouping="network")]).to_csv(
                path, index=False
            )
            loaded = subject._load_run_rows(path)
            self.assertEqual(len(loaded), 1)
            checkpoint = Path(directory) / "checkpoint.csv"
            subject._checkpoint(rows, checkpoint, summary_grouping="network")
            self.assertTrue(checkpoint.is_file())

    def test_paths_benchmark_success_and_failure(self) -> None:
        """Checkpoint both successful and failed benchmark jobs."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "network_2_seed1.json"
            input_path.write_text("{}", encoding="utf-8")
            output = root / "results.csv"
            options = self._options(output)
            row = subject._empty_row()
            row.update(
                {
                    "Network": input_path.stem,
                    "Network size": 2,
                    "Config.": "MILP-B15",
                    "Benchmark mode": "performance",
                    "Row type": "run",
                    "Run": 1,
                    "Status": "ok",
                    "Solve mode": "enumerate",
                    "Time (s)": 1.0,
                    "Sol.": 1,
                    "Correct sol.": 1,
                    "Solve rounds": 1,
                }
            )
            with (
                patch.object(subject, "_run_once", return_value=row),
                patch("builtins.print"),
            ):
                result = subject.run_paths_benchmark(options, [input_path])
            self.assertFalse(result.empty)

            options.output = root / "failed.csv"
            with (
                patch.object(
                    subject,
                    "_run_once",
                    side_effect=RuntimeError("boom"),
                ),
                patch("builtins.print"),
            ):
                failed = subject.run_paths_benchmark(options, [input_path])
            self.assertEqual(failed.iloc[0]["Status"], "failed")
            with self.assertRaises(FileNotFoundError):
                subject.run_paths_benchmark(options, [root / "missing.json"])


if __name__ == "__main__":
    unittest.main()
