"""Additional tests for :mod:`syndoku.benchmarks.nog.extend_nog`."""

import argparse
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from syndoku.benchmarks.mod_network_control import (
    ConcreteReaction,
    SelectedNetwork,
)
from syndoku.benchmarks.nog import extend_nog as subject


class TestExtendNoGoodHelpers(unittest.TestCase):
    """Cover input discovery, nesting, and multiplier edge cases."""

    def test_multiplier_errors_and_empty_bundle_choices(self) -> None:
        """Reject invalid multipliers and impossible subset sizes."""
        for value in ("1", "0", "broken", "1/0"):
            with self.assertRaises(argparse.ArgumentTypeError):
                subject._parse_multiplier(value)
        self.assertIsNone(
            subject._choose_bundles_with_exact_size([], -1, subject.random.Random())
        )
        self.assertEqual(
            subject._choose_bundles_with_exact_size([], 0, subject.random.Random()),
            (),
        )
        self.assertIsNone(
            subject._choose_bundles_with_exact_size([], 1, subject.random.Random())
        )
        with self.assertRaises(ValueError):
            subject._candidate_multipliers_in_range(
                (),
                lower=Fraction(2),
                upper=Fraction(3),
            )
        with self.assertRaises(ValueError):
            subject._candidate_multipliers_in_range(
                (2,),
                lower=Fraction(1),
                upper=Fraction(3),
            )

    def test_example_and_output_helpers(self) -> None:
        """Select examples and construct target-specific output names."""
        example = {"network": ["A>>B"]}
        self.assertIs(subject._get_example({"examples": [example]}, 0), example)
        with self.assertRaises(ValueError):
            subject._get_example({}, 0)
        with self.assertRaises(IndexError):
            subject._get_example({"examples": [example]}, 1)
        with self.assertRaises(TypeError):
            subject._get_example({"examples": [1]}, 0)
        self.assertEqual(
            subject._output_path(Path("source.json"), Path("out"), 12),
            Path("out/source_r12.json"),
        )

    def test_path_resolution_and_seed_discovery(self) -> None:
        """Expand files, directories, and globs while deduplicating results."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "a.json"
            second = root / "b.json"
            ignored = root / "notes.txt"
            for path in (first, second, ignored):
                path.write_text("{}", encoding="utf-8")
            resolved = subject._resolve_input_paths(
                [str(first), str(root), str(root / "*.json")]
            )
            self.assertEqual(set(resolved), {first.resolve(), second.resolve()})
            with self.assertRaises(FileNotFoundError):
                subject._resolve_input_paths([str(root / "missing")])
            self.assertEqual(
                subject._source_seed({"meta": {"random_seed": 8}}, first), 8
            )
            self.assertEqual(
                subject._source_seed({}, root / "network_seed42.json"),
                42,
            )
            with self.assertRaises(ValueError):
                subject._source_seed({}, first)

    def test_load_source_validation(self) -> None:
        """Reject non-object source JSON before network conversion."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps([]), encoding="utf-8")
            with self.assertRaises(TypeError):
                subject._load_source_network(path, 0)

    def test_nested_merge(self) -> None:
        """Merge reactions into a strictly larger nested source network."""
        r1 = ConcreteReaction(("A",), ("B",))
        r2 = ConcreteReaction(("B",), ("C",))
        source = SelectedNetwork((r1, r2), ("A",), {"name": "source"})
        previous = SelectedNetwork((r1,), ("A",), {})
        merged = subject._merge_nested_base(source, previous)
        self.assertEqual(merged.reactions, (r1, r2))
        with self.assertRaises(ValueError):
            subject._merge_nested_base(previous, source)

    def test_rule_loading_validation(self) -> None:
        """Report every absent required NOG rule before parsing."""
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                subject._load_rules(Path(directory))

    def test_symmetry_swap_validation(self) -> None:
        """Reject mismatched, coupled, and unsupported orbit profiles."""
        base = SelectedNetwork((ConcreteReaction(("A",), ("B",)),))
        abstracted = unittest.mock.Mock(ground_truth={"X": "A", "Y": "B"})
        with (
            patch.object(subject, "abstract_reactions", return_value=abstracted),
            patch.object(
                subject,
                "analyse_symmetry_orbits",
                return_value={
                    "orbit_sizes": [3],
                    "has_coupled_symmetry": False,
                    "coupled_orbits": [],
                    "orbits": [],
                },
            ),
        ):
            with self.assertRaisesRegex(ValueError, "expected"):
                subject._symmetry_swaps_from_base(base, [2])

    def test_export_network(self) -> None:
        """Export a fixed-molecule extension with optional analysis metadata."""
        reaction = ConcreteReaction(("A",), ("B",))
        network = SelectedNetwork(
            (reaction,),
            metadata={"source_example_index": 2},
        )
        exported = {
            "meta": {},
            "examples": [
                {
                    "ground_truth": {"A": "A", "B": "B"},
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.json"
            with (
                patch.object(
                    SelectedNetwork,
                    "to_syndoku_example",
                    return_value=exported,
                ),
                patch.object(
                    subject,
                    "analyse_reaction_patterns",
                    return_value={"counts": {}},
                ),
            ):
                subject._export_network(
                    network,
                    source_data={"meta": {"name": "source"}},
                    source_example={"rules": []},
                    source_path=Path("source.json"),
                    output_path=output,
                    target_reactions=1,
                    original_molecules=frozenset(("A", "B")),
                    original_reactions=1,
                    random_seed=3,
                    parent_reactions=1,
                    reaction_pattern_ratios=(1, 1, 1),
                )
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(saved["meta"]["target_reactions"], 1)
            self.assertTrue(saved["meta"]["strict_pattern_counts"])
            with self.assertRaises(RuntimeError):
                subject._export_network(
                    network,
                    source_data={},
                    source_example={},
                    source_path=Path("source.json"),
                    output_path=output,
                    target_reactions=1,
                    original_molecules=frozenset(("A", "Z")),
                    original_reactions=1,
                    random_seed=3,
                    parent_reactions=1,
                )

    def test_extend_single_network(self) -> None:
        """Run the extension loop through mocked candidate generation."""
        base = SelectedNetwork((ConcreteReaction(("A",), ("B",)),))
        extended = SelectedNetwork(
            (
                ConcreteReaction(("A",), ("B",)),
                ConcreteReaction(("B",), ("A",)),
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "source.json"
            input_path.write_text("{}", encoding="utf-8")
            with (
                patch.object(
                    subject,
                    "_load_source_network",
                    return_value=({}, {}, base),
                ),
                patch.object(subject, "_load_rules", return_value=["rule"]),
                patch.object(
                    subject,
                    "extend_mod_network",
                    return_value=extended,
                ) as extend,
                patch.object(subject, "_export_network") as export,
                patch("builtins.print"),
            ):
                written = subject.extend_nog(
                    input_path,
                    target_reactions=[2],
                    output_dir=root / "out",
                    attempts=1,
                )
            self.assertEqual(len(written), 1)
            extend.assert_called_once()
            export.assert_called_once()
            with self.assertRaises(ValueError):
                subject.extend_nog(
                    input_path,
                    target_reactions=[2],
                    add_reactions=[1],
                )
            with self.assertRaises(ValueError):
                with patch.object(
                    subject,
                    "_load_source_network",
                    return_value=({}, {}, base),
                ):
                    subject.extend_nog(
                        input_path,
                        target_reactions=[1],
                    )

    def test_extend_nested_chain(self) -> None:
        """Extend a one-file nested chain and validate chain arguments."""
        base = SelectedNetwork((ConcreteReaction(("A",), ("B",)),))
        extended = SelectedNetwork(
            (
                ConcreteReaction(("A",), ("B",)),
                ConcreteReaction(("B",), ("A",)),
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "network_2_seed4.json"
            path.write_text("{}", encoding="utf-8")
            with (
                patch.object(
                    subject,
                    "_load_source_network",
                    return_value=({"meta": {"random_seed": 4}}, {}, base),
                ),
                patch.object(subject, "_load_rules", return_value=["rule"]),
                patch.object(
                    subject,
                    "extend_mod_network",
                    return_value=extended,
                ) as extend,
                patch.object(subject, "_export_network") as export,
                patch("builtins.print"),
            ):
                written = subject.extend_nog_chains(
                    [path],
                    reaction_multiplier=2,
                    output_dir=root / "out",
                    attempts=1,
                )
            self.assertEqual(len(written), 1)
            extend.assert_called_once()
            export.assert_called_once()
        with self.assertRaises(ValueError):
            subject.extend_nog_chains([], reaction_multiplier=2)
        with self.assertRaises(ValueError):
            subject.extend_nog_chains([Path("x")], reaction_multiplier=1)

    def test_multiplier_search(self) -> None:
        """Stage and atomically publish the largest feasible multiplier."""
        base = SelectedNetwork((ConcreteReaction(("A",), ("B",)),))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "network_2_seed1.json"
            input_path.write_text("{}", encoding="utf-8")
            output = root / "winning"

            def stage(
                _paths: object,
                *,
                output_dir: Path,
                **_kwargs: object,
            ) -> list[Path]:
                generated = output_dir / "network_2_seed1_r3.json"
                generated.write_text("{}", encoding="utf-8")
                return [generated]

            with (
                patch.object(
                    subject,
                    "_load_source_network",
                    return_value=({}, {}, base),
                ),
                patch.object(
                    subject,
                    "_candidate_multipliers_in_range",
                    return_value=(Fraction(3, 2),),
                ),
                patch.object(
                    subject,
                    "extend_nog_chains",
                    side_effect=stage,
                ),
                patch("builtins.print"),
            ):
                multiplier, paths = subject.find_largest_feasible_reaction_multiplier(
                    [input_path],
                    multiplier_range=(Fraction(6, 5), Fraction(2)),
                    output_dir=output,
                )
            self.assertEqual(multiplier, Fraction(3, 2))
            self.assertTrue(paths[0].is_file())
            self.assertTrue((paths[0].parent / "multiplier_search.json").is_file())
            with self.assertRaises(ValueError):
                subject.find_largest_feasible_reaction_multiplier(
                    [],
                    multiplier_range=(Fraction(2),),
                )


class TestExtensionConstraints(unittest.TestCase):
    """Test normalization and exact symmetry-bundle selection."""

    def test_symmetry_orbit_normalization(self) -> None:
        """Normalize valid profiles and reject empty or trivial orbits."""
        self.assertIsNone(subject._normalize_symmetry_orbit_sizes(None))
        self.assertEqual(
            subject._normalize_symmetry_orbit_sizes((3, 2, 2)),
            (2, 2, 3),
        )
        with self.assertRaisesRegex(ValueError, "at least one size"):
            subject._normalize_symmetry_orbit_sizes(())
        with self.assertRaisesRegex(ValueError, "at least 2"):
            subject._normalize_symmetry_orbit_sizes((1, 2))

    def test_pattern_ratio_normalization(self) -> None:
        """Normalize a three-part ratio and reject malformed values."""
        self.assertIsNone(subject._normalize_reaction_pattern_ratio_values(None))
        self.assertEqual(
            subject._normalize_reaction_pattern_ratio_values((1, 1, 1)),
            (1.0, 1.0, 1.0),
        )
        with self.assertRaisesRegex(ValueError, "three values"):
            subject._normalize_reaction_pattern_ratio_values((1, 1))
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            subject._normalize_reaction_pattern_ratio_values((1, -1, 1))

    def test_reaction_key_swaps_both_sides(self) -> None:
        """Apply a species swap consistently to both reaction sides."""
        key = (("A", "C"), ("B",))
        self.assertEqual(
            subject._reaction_key_under_swap(key, {"A": "B", "B": "A"}),
            (("B", "C"), ("A",)),
        )

    def test_only_complete_symmetry_bundles_are_retained(self) -> None:
        """Discard candidates whose symmetry partners are unavailable."""
        candidates = (
            ConcreteReaction(("A",), ("C",)),
            ConcreteReaction(("B",), ("C",)),
            ConcreteReaction(("A", "B"), ("C",)),
            ConcreteReaction(("A",), ("D",)),
        )
        bundles = subject._build_symmetry_closed_bundles(
            candidates,
            base_keys=frozenset(),
            swaps=({"A": "B", "B": "A"},),
        )
        self.assertEqual(sorted(len(bundle) for bundle in bundles), [1, 2])
        retained = {
            reaction.key for bundle in bundles for reaction in bundle
        }
        self.assertNotIn((("A",), ("D",)), retained)

    def test_exact_bundle_size_selection(self) -> None:
        """Select bundles with the requested combined size."""
        bundles = (
            (ConcreteReaction(("A",), ("B",)),),
            (
                ConcreteReaction(("C",), ("D",)),
                ConcreteReaction(("E",), ("F",)),
            ),
        )
        selected = subject._choose_bundles_with_exact_size(
            bundles,
            3,
            subject.random.Random(7),
        )
        self.assertIsNotNone(selected)
        self.assertEqual(sum(len(bundle) for bundle in selected or ()), 3)

    def test_exact_multiplier_candidates_descend(self) -> None:
        """Return feasible equal-ratio multipliers in descending order."""
        candidates = subject._candidate_multipliers_in_range(
            (42, 63, 84, 105),
            lower=Fraction("1.1"),
            upper=Fraction("1.65"),
            reaction_pattern_ratios=(1, 1, 1),
        )
        self.assertEqual(
            candidates,
            (
                Fraction(11, 7),
                Fraction(10, 7),
                Fraction(9, 7),
                Fraction(8, 7),
            ),
        )

    def test_reversed_multiplier_range_is_rejected(self) -> None:
        """Require the lower multiplier not to exceed the upper bound."""
        with self.assertRaisesRegex(ValueError, "LOWER <= UPPER"):
            subject._candidate_multipliers_in_range(
                (42, 63),
                lower=Fraction(2),
                upper=Fraction(3, 2),
            )


if __name__ == "__main__":
    unittest.main()
