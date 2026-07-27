import unittest

from syndoku.Benchmark.KEGG.analyze_m00001 import (
    DEFAULT_INPUT as ANALYSIS_INPUT,
    build_parser as build_analysis_parser,
)
from syndoku.Benchmark.KEGG.run_m00001 import (
    DEFAULT_INPUT as BENCHMARK_INPUT,
    M00001_BASE_SOLVER_KWARGS,
    build_parser as build_benchmark_parser,
)
from syndoku.Benchmark.MILP.run_nog import DEFAULT_REFERENCE_CONFIGS


class TestKEGGM00001Benchmark(unittest.TestCase):
    def test_runners_target_exact_requested_dataset(self):
        self.assertEqual(BENCHMARK_INPUT, ANALYSIS_INPUT)
        self.assertEqual(
            BENCHMARK_INPUT.name,
            "M00001_graphormer_abs_rc.json",
        )
        self.assertTrue(BENCHMARK_INPUT.is_file())

    def test_solver_runner_defaults_to_matched_backtracking_configs(self):
        options = build_benchmark_parser().parse_args([])

        self.assertEqual(options.configs, DEFAULT_REFERENCE_CONFIGS)
        self.assertEqual(options.benchmark_mode, "performance")
        self.assertEqual(options.cache_policy, "cold")
        self.assertEqual(options.job_order, "interleaved")
        self.assertTrue(options.resume)

    def test_typesgh_templates_use_implicit_substrate_hydrogens(self):
        self.assertFalse(
            M00001_BASE_SOLVER_KWARGS["template_explicit_h"]
        )
        self.assertFalse(
            M00001_BASE_SOLVER_KWARGS["template_implicit_temp"]
        )

    def test_analysis_runner_defaults(self):
        options = build_analysis_parser().parse_args([])

        self.assertEqual(options.input, ANALYSIS_INPUT)
        self.assertEqual(options.max_io_level, 12)
        self.assertEqual(options.decimal_places, 3)


if __name__ == "__main__":
    unittest.main()
