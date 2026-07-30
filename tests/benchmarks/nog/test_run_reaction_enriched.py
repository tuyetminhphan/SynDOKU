"""Tests for :mod:`syndoku.benchmarks.nog.run_reaction_enriched`."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from syndoku.benchmarks.nog import run_reaction_enriched as subject


class TestReactionEnrichedRunner(unittest.TestCase):
    """Test enriched input discovery and benchmark delegation."""

    def test_defaults_resolve_checked_in_inputs(self) -> None:
        paths = subject.network_paths()
        self.assertEqual(len(paths), 40)
        self.assertEqual(paths[0].name, "network_42_seed0_r66.json")
        self.assertEqual(paths[-1].name, "network_105_seed9_r165.json")
        self.assertEqual(subject.DEFAULT_CONFIGS, ("B13", "B15", "B16"))

    def test_runner_delegates_explicit_enriched_paths(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "network_42_seed0_r66.json"
            input_path.write_text("{}", encoding="utf-8")
            output_path = root / "results.csv"
            with patch.object(
                subject,
                "run_ablation_benchmark",
                return_value="results",
            ) as benchmark:
                result = subject.run_reaction_enriched_benchmark(
                    data_dir=root,
                    output_csv=output_path,
                    sizes=(42,),
                    seeds=(0,),
                    config_names=("B15",),
                )

        self.assertEqual(result, "results")
        kwargs = benchmark.call_args.kwargs
        self.assertEqual(kwargs["data_paths"], [input_path.resolve()])
        self.assertEqual(kwargs["config_names"], ("B15",))
        self.assertEqual(kwargs["output_csv"], output_path.resolve())

    def test_discovery_rejects_missing_or_ambiguous_inputs(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(FileNotFoundError, "missing"):
                subject.network_paths(root, sizes=(42,), seeds=(0,))

            (root / "network_42_seed0_r66.json").write_text("{}", encoding="utf-8")
            (root / "network_42_seed0_r67.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "ambiguous"):
                subject.network_paths(root, sizes=(42,), seeds=(0,))


if __name__ == "__main__":
    unittest.main()
