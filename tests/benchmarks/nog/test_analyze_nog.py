"""Tests for :mod:`syndoku.benchmarks.nog.analyze_nog`."""

import argparse
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from syndoku.benchmarks.nog import analyze_nog as subject


class TestAnalyzeNoGood(unittest.TestCase):
    """Test exact multipliers, manifest discovery, and analysis dispatch."""

    def test_multiplier_helpers(self) -> None:
        """Parse valid multipliers and reject invalid or inexact targets."""
        self.assertEqual(subject._parse_multiplier("3/2"), Fraction(3, 2))
        self.assertEqual(subject._normalize_multiplier(2.5), Fraction(5, 2))
        self.assertEqual(subject._target_reactions(42, Fraction(3, 2)), 63)
        for value in ("1", "bad"):
            with self.assertRaises(argparse.ArgumentTypeError):
                subject._parse_multiplier(value)
        with self.assertRaises(ValueError):
            subject._normalize_multiplier(1)
        with self.assertRaises(ValueError):
            subject._target_reactions(3, Fraction(3, 2))

    def test_manifest_discovery(self) -> None:
        """Load a selected multiplier from a direct manifest or directory."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "multiplier_search.json"
            manifest.write_text(
                json.dumps({"selected_multiplier": "3/2"}),
                encoding="utf-8",
            )
            parent, multiplier, data = subject.load_multiplier_search_result(root)
            self.assertEqual(parent, root)
            self.assertEqual(multiplier, Fraction(3, 2))
            self.assertIn("selected_multiplier", data)
            manifest.write_text("[]", encoding="utf-8")
            with self.assertRaises(TypeError):
                subject.load_multiplier_search_result(manifest)
            manifest.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                subject.load_multiplier_search_result(manifest)
            with self.assertRaises(FileNotFoundError):
                subject.load_multiplier_search_result(root / "missing")

    def test_path_building_and_validation(self) -> None:
        """Build paired file names and validate sizes, seeds, and multipliers."""
        paths = subject.build_reaction_count_network_paths(
            data_dir=Path("data"),
            sizes=[42],
            seeds=[1],
            reaction_multipliers=[2, 2],
        )
        self.assertEqual(len(paths), 2)
        self.assertIn("network_42_seed1_r84", paths)
        for kwargs in (
            {"sizes": [], "seeds": [1]},
            {"sizes": [1], "seeds": []},
            {"sizes": [-1], "seeds": [1]},
            {"sizes": [1], "seeds": [-1]},
        ):
            with self.assertRaises(ValueError):
                subject.build_reaction_count_network_paths(
                    data_dir=Path("data"),
                    **kwargs,
                )

    def test_analysis_dispatch(self) -> None:
        """Verify all expected files before forwarding to the CSV analyzer."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            extended = root / "extended"
            extended.mkdir()
            original = root / "network_2_seed0.json"
            derived = extended / "network_2_seed0_r4.json"
            original.write_text("{}", encoding="utf-8")
            derived.write_text("{}", encoding="utf-8")
            with patch.object(
                subject,
                "analyze_networks_to_csv",
                return_value="table",
            ) as analyze:
                result = subject.analyze_reaction_count_nog(
                    data_dir=root,
                    extended_data_dir=extended,
                    sizes=[2],
                    seeds=[0],
                    reaction_multipliers=[2],
                )
            self.assertEqual(result, "table")
            analyze.assert_called_once()
            derived.unlink()
            with self.assertRaises(FileNotFoundError):
                subject.analyze_reaction_count_nog(
                    data_dir=root,
                    extended_data_dir=extended,
                    sizes=[2],
                    seeds=[0],
                    reaction_multipliers=[2],
                )
            with self.assertRaises(ValueError):
                subject.analyze_reaction_count_nog(
                    data_dir=root,
                    extended_data_dir=extended,
                    multiplier_search_result=root,
                )


class TestReactionCountPathSelection(unittest.TestCase):
    """Test reaction-count paths and multiplier-result disambiguation."""

    def test_fractional_multiplier_builds_exact_targets(self) -> None:
        """Build base and extended paths for every requested size."""
        paths = subject.build_reaction_count_network_paths(
            data_dir=Path("/data"),
            extended_data_dir=Path("/extended"),
            sizes=(42, 63, 84, 105),
            seeds=(3,),
            reaction_multipliers=(Fraction(11, 7),),
        )
        self.assertEqual(
            tuple(paths),
            (
                "network_42_seed3_r42",
                "network_42_seed3_r66",
                "network_63_seed3_r63",
                "network_63_seed3_r99",
                "network_84_seed3_r84",
                "network_84_seed3_r132",
                "network_105_seed3_r105",
                "network_105_seed3_r165",
            ),
        )

    def test_non_integer_target_is_rejected(self) -> None:
        """Reject multipliers producing a fractional reaction count."""
        with self.assertRaisesRegex(ValueError, "non-integer"):
            subject.build_reaction_count_network_paths(
                data_dir=Path("/data"),
                sizes=(63,),
                seeds=(0,),
                reaction_multipliers=(Fraction(3, 2),),
            )

    def test_parent_directory_resolves_single_winner(self) -> None:
        """Discover the only multiplier-search result beneath a parent."""
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            winner = parent / "multiplier_11_7"
            winner.mkdir()
            manifest = {"selected_multiplier": "11/7", "network_files": []}
            (winner / "multiplier_search.json").write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )
            result_dir, multiplier, loaded = subject.load_multiplier_search_result(
                parent
            )
        self.assertEqual(result_dir, winner.resolve())
        self.assertEqual(multiplier, Fraction(11, 7))
        self.assertEqual(loaded, manifest)

    def test_multiple_winners_require_selection(self) -> None:
        """Reject an ambiguous parent containing several result manifests."""
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            for name, multiplier in (
                ("multiplier_10_7", "10/7"),
                ("multiplier_11_7", "11/7"),
            ):
                result = parent / name
                result.mkdir()
                (result / "multiplier_search.json").write_text(
                    json.dumps({"selected_multiplier": multiplier}),
                    encoding="utf-8",
                )
            with self.assertRaisesRegex(ValueError, "Multiple"):
                subject.load_multiplier_search_result(parent)


if __name__ == "__main__":
    unittest.main()
