import unittest
from argparse import Namespace

from syndoku.Benchmark.MILP.run_nog import (
    DEFAULT_REFERENCE_CONFIGS,
    DEFAULT_SEEDS,
    DEFAULT_SIZES,
    _make_solver,
    _reference_flags,
    build_parser,
    network_paths,
)


class TestMILPNOGBenchmark(unittest.TestCase):
    def test_default_dataset_matches_seeded_nog_ablation(self):
        paths = network_paths()

        self.assertEqual(len(paths), len(DEFAULT_SIZES) * len(DEFAULT_SEEDS))
        self.assertEqual(
            paths[0].name,
            f"network_{DEFAULT_SIZES[0]}_seed{DEFAULT_SEEDS[0]}.json",
        )
        self.assertEqual(
            paths[-1].name,
            f"network_{DEFAULT_SIZES[-1]}_seed{DEFAULT_SEEDS[-1]}.json",
        )

    def test_default_reference_configs_are_valid(self):
        self.assertTrue(DEFAULT_REFERENCE_CONFIGS)
        self.assertEqual(
            _reference_flags("B13"),
            {
                "mass": False,
                "io": False,
                "composition": True,
                "frontier": True,
                "symmetry": True,
            },
        )

    def test_milp_uses_only_shared_reference_pruning_settings(self):
        options = Namespace(
            mass_decimals=12,
            objective="zero",
            mip_msg=False,
        )
        solver = _make_solver(options, config_name="B16")

        self.assertTrue(solver.use_mass_pruning)
        self.assertTrue(solver.isomer_pruning)
        self.assertTrue(solver.oligomer_pruning)
        self.assertTrue(solver.composition_poset_pruning)
        self.assertTrue(solver.use_symmetry_lex_leader)
        self.assertFalse(solver.split_merge_pruning)
        self.assertFalse(solver.use_poset_pruning)
        self.assertFalse(solver.encode_mass_poset)
        self.assertEqual(solver.mass_decimals, 12)
        template = next(
            constraint
            for constraint in solver.constraints
            if constraint.name == "TemplateValidation"
        )
        self.assertFalse(template.explicit_h)
        self.assertFalse(template.implicit_temp)

    def test_cli_defaults_to_full_enumeration(self):
        options = build_parser().parse_args([])

        self.assertFalse(options.first_solution)
        self.assertIsNone(options.max_solutions)
        self.assertEqual(tuple(options.reference_configs), DEFAULT_REFERENCE_CONFIGS)


if __name__ == "__main__":
    unittest.main()
