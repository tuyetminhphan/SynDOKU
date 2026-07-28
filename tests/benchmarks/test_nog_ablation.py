import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from syndoku.benchmarks.nog.run_ablation import (
    DEFAULT_CONFIGS,
    DEFAULT_SEEDS,
    DEFAULT_SIZES,
    build_parser,
    network_paths,
    run_nog_ablation,
)


class TestNOGAblationRunner(unittest.TestCase):
    def test_defaults_cover_every_seeded_network_and_configuration(self):
        paths = network_paths()

        self.assertEqual(DEFAULT_SIZES, (42, 63, 84, 105))
        self.assertEqual(DEFAULT_SEEDS, tuple(range(10)))
        self.assertEqual(DEFAULT_CONFIGS, tuple(f"B{i}" for i in range(17)))
        self.assertEqual(len(paths), 40)
        self.assertEqual(paths[0].name, "network_42_seed0.json")
        self.assertEqual(paths[-1].name, "network_105_seed9.json")

    def test_cli_defaults_to_all_ablation_configurations(self):
        options = build_parser().parse_args([])

        self.assertEqual(tuple(options.configs), DEFAULT_CONFIGS)
        self.assertEqual(options.repeats, 1)
        self.assertTrue(options.resume)
        self.assertEqual(options.summary_grouping, "network_size")

    def test_runner_delegates_to_shared_engine(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            input_path = data_dir / "network_42_seed0.json"
            input_path.write_text("{}", encoding="utf-8")
            output_path = data_dir / "ablation.csv"

            with patch(
                "syndoku.benchmarks.nog.run_ablation.run_ablation_benchmark",
                return_value="results",
            ) as benchmark:
                result = run_nog_ablation(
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

    def test_runner_reports_missing_inputs_before_starting(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(
                FileNotFoundError,
                "network_42_seed0.json",
            ):
                run_nog_ablation(
                    data_dir=directory,
                    sizes=(42,),
                    seeds=(0,),
                    config_names=("B0",),
                )


if __name__ == "__main__":
    unittest.main()
