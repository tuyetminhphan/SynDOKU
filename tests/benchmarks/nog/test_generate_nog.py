"""Tests for :mod:`syndoku.benchmarks.nog.generate_nog`."""

import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

from syndoku.benchmarks.nog import generate_nog as subject


class TestGenerateNoGood(unittest.TestCase):
    """Exercise network export and nested experiment orchestration."""

    def test_comments_and_missing_rules(self) -> None:
        """Strip GML comments and report absent rule files together."""
        self.assertEqual(
            subject._strip_gml_comments("a # comment\n# hidden\n b"),
            "a \n b",
        )
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                subject._load_rules_and_templates(Path(directory))

    def test_rule_loading_and_argument_parser(self) -> None:
        """Convert a complete rule directory and parse explicit CLI values."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for _name, filename, _invert in subject.RULE_SPECS:
                (root / filename).write_text("rule [ # comment\n]", encoding="utf-8")
            with (
                patch.object(subject, "_safe_rule_from_gml", return_value="rule"),
                patch(
                    "synkit.IO.chem_converter.gml_to_smart",
                    return_value="C>>N",
                ),
            ):
                rules, templates = subject._load_rules_and_templates(root)
            self.assertEqual(len(rules), len(subject.RULE_SPECS))
            self.assertEqual(len(templates), len(subject.RULE_SPECS))
        with patch.object(
            sys,
            "argv",
            [
                "generate_nog",
                "--sizes",
                "42",
                "--seeds",
                "2",
                "--attempts",
                "3",
                "--overwrite",
            ],
        ):
            args = subject._parse_args()
        self.assertEqual(args.sizes, [42])
        self.assertEqual(args.seeds, [2])
        self.assertTrue(args.overwrite)

    def test_save_network(self) -> None:
        """Validate symmetry metadata and write a benchmark JSON file."""
        network = Mock()
        network.n_molecules = 42
        network.n_reactions = 42
        network.metadata = {}
        network.to_syndoku_example.return_value = {
            "meta": {},
            "examples": [],
        }
        symmetry = {
            "has_coupled_symmetry": False,
            "orbit_sizes": [2, 2],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "network.json"
            with (
                patch.object(
                    subject,
                    "analyse_reaction_patterns",
                    return_value={"counts": {}},
                ),
                patch.object(
                    subject,
                    "analyse_symmetry_orbits",
                    return_value=symmetry,
                ),
            ):
                subject._save_network(
                    network,
                    output_path=path,
                    template_pool={},
                    size=42,
                    seed=1,
                    parent_size=None,
                    strict_pattern_counts=False,
                )
            self.assertEqual(json.loads(path.read_text())["meta"]["random_seed"], 1)
            network.n_molecules = 41
            with self.assertRaises(RuntimeError):
                subject._save_network(
                    network,
                    output_path=path,
                    template_pool={},
                    size=42,
                    seed=1,
                    parent_size=None,
                    strict_pattern_counts=False,
                )

    def test_generate_nested_experiment(self) -> None:
        """Generate a base and extension while keeping all work in a temp dir."""
        network = Mock(n_molecules=42, n_reactions=42)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with (
                patch.object(
                    subject,
                    "_load_rules_and_templates",
                    return_value=(["rule"], {}),
                ),
                patch.object(
                    subject,
                    "generate_mod_network",
                    return_value=network,
                ) as generate,
                patch.object(
                    subject,
                    "extend_mod_network",
                    return_value=network,
                ) as extend,
                patch.object(subject, "_save_network") as save,
                patch("builtins.print"),
            ):
                paths = subject.generate_experiment(
                    sizes=[42, 63],
                    seeds=[3],
                    output_dir=output,
                    attempts=1,
                )
            self.assertEqual(len(paths), 2)
            generate.assert_called_once()
            extend.assert_called_once()
            self.assertEqual(save.call_count, 2)
            paths[0].write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                subject.generate_experiment(
                    sizes=[42],
                    seeds=[3],
                    output_dir=output,
                )
        with self.assertRaises(ValueError):
            subject.generate_experiment(sizes=[63], seeds=[])

    def test_main_dispatch(self) -> None:
        """Forward parsed CLI values to the experiment function."""
        args = Namespace(
            sizes=[42],
            seeds=[1],
            output_dir=Path("out"),
            attempts=2,
            strict_pattern_counts=True,
            isomer_density_range=None,
            oligomer_density_range=None,
            overwrite=True,
        )
        with (
            patch.object(subject, "_parse_args", return_value=args),
            patch.object(subject, "generate_experiment") as generate,
        ):
            subject.main()
        generate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
