"""Tests for :mod:`syndoku.benchmarks.kegg.run_m00001`."""

import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from syndoku.benchmarks.kegg import run_m00001 as subject
from syndoku.benchmarks.kegg.analyze_m00001 import DEFAULT_INPUT as ANALYSIS_INPUT
from syndoku.benchmarks.milp.run_nog import DEFAULT_REFERENCE_CONFIGS


class TestModuleImport(unittest.TestCase):
    """Verify that the module imports through its public package path."""

    def test_import(self) -> None:
        """Import the module without side effects."""
        self.assertIsNotNone(import_module("syndoku.benchmarks.kegg.run_m00001"))

    def test_runner_disables_logging(self) -> None:
        """Disable all logging while preserving benchmark execution."""
        with TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            source.write_text("{}", encoding="utf-8")
            with (
                patch.object(subject.logging, "disable") as disable,
                patch.object(subject.warnings, "filterwarnings") as filterwarnings,
                patch.object(
                    subject,
                    "run_ablation_benchmark",
                    return_value="results",
                ),
            ):
                result = subject.run_m00001_backtrack(
                    input_json=source,
                    output_csv=Path(directory) / "output.csv",
                    config_names=("B15",),
                )
        self.assertEqual(result, "results")
        disable.assert_called_once_with(subject.logging.CRITICAL)
        filterwarnings.assert_called_once_with(
            "ignore",
            category=subject.RawITSApplicationSerializationWarning,
        )


class TestKEGGM00001Defaults(unittest.TestCase):
    """Test the scientific defaults used for the M00001 benchmark."""

    def test_runners_target_requested_dataset(self) -> None:
        """Use the reaction-corrected M00001 input for both entry points."""
        self.assertEqual(subject.DEFAULT_INPUT, ANALYSIS_INPUT)
        self.assertEqual(subject.DEFAULT_INPUT.name, "M00001_abs_rc.json")
        self.assertTrue(subject.DEFAULT_INPUT.is_file())

    def test_runner_defaults_match_reference_benchmark(self) -> None:
        """Expose the shared reference configurations and run policy."""
        options = subject.build_parser().parse_args([])
        self.assertEqual(options.configs, DEFAULT_REFERENCE_CONFIGS)
        self.assertEqual(options.benchmark_mode, "performance")
        self.assertEqual(options.cache_policy, "cold")
        self.assertEqual(options.job_order, "interleaved")
        self.assertTrue(options.resume)

    def test_templates_use_implicit_substrate_hydrogens(self) -> None:
        """Keep explicit hydrogen and implicit-template handling disabled."""
        self.assertFalse(subject.M00001_BASE_SOLVER_KWARGS["explicit_h"])
        self.assertFalse(subject.M00001_BASE_SOLVER_KWARGS["implicit_temp"])


if __name__ == "__main__":
    unittest.main()
