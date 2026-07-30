"""Tests for :mod:`syndoku.benchmarks.nog.run_ablation`."""

import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from syndoku.benchmarks.nog import run_ablation as subject


class TestModuleImport(unittest.TestCase):
    """Verify that the module imports through its public package path."""

    def test_import(self) -> None:
        """Import the module without side effects."""
        self.assertIsNotNone(import_module("syndoku.benchmarks.nog.run_ablation"))


class TestNoGoodAblationRunner(unittest.TestCase):
    """Test defaults and delegation of the NOG ablation runner."""

    def test_defaults_cover_all_networks_and_configs(self) -> None:
        """Generate every configured size/seed pair and B configuration."""
        paths = subject.network_paths()
        self.assertEqual(subject.DEFAULT_SIZES, (42, 63, 84, 105))
        self.assertEqual(subject.DEFAULT_SEEDS, tuple(range(10)))
        self.assertEqual(subject.DEFAULT_CONFIGS, tuple(f"B{i}" for i in range(17)))
        self.assertEqual(len(paths), 40)
        self.assertEqual(paths[0].name, "network_42_seed0.json")
        self.assertEqual(paths[-1].name, "network_105_seed9.json")

    def test_cli_defaults_to_all_configurations(self) -> None:
        """Parse the complete ablation matrix by default."""
        options = subject.build_parser().parse_args([])
        self.assertEqual(tuple(options.configs), subject.DEFAULT_CONFIGS)
        self.assertEqual(options.repeats, 1)
        self.assertTrue(options.resume)
        self.assertEqual(options.summary_grouping, "network_size")

    def test_runner_delegates_to_shared_engine(self) -> None:
        """Resolve input/output paths before invoking the benchmark engine."""
        with TemporaryDirectory() as directory:
            data_dir = Path(directory)
            input_path = data_dir / "network_42_seed0.json"
            input_path.write_text("{}", encoding="utf-8")
            output_path = data_dir / "ablation.csv"
            with patch.object(
                subject,
                "run_ablation_benchmark",
                return_value="results",
            ) as benchmark:
                result = subject.run_nog_ablation(
                    data_dir=data_dir,
                    output_csv=output_path,
                    sizes=(42,),
                    seeds=(0,),
                    config_names=("B0", "B16"),
                )
        self.assertEqual(result, "results")
        kwargs = benchmark.call_args.kwargs
        self.assertEqual(kwargs["data_paths"], [input_path.resolve()])
        self.assertEqual(kwargs["config_names"], ("B0", "B16"))
        self.assertEqual(kwargs["output_csv"], output_path.resolve())
        self.assertEqual(kwargs["summary_grouping"], "network_size")

    def test_runner_rejects_missing_inputs(self) -> None:
        """Report absent input networks before starting an experiment."""
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "network_42_seed0.json"):
                subject.run_nog_ablation(
                    data_dir=directory,
                    sizes=(42,),
                    seeds=(0,),
                    config_names=("B0",),
                )


if __name__ == "__main__":
    unittest.main()
