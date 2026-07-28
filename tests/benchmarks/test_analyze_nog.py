from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest

from syndoku.benchmarks.nog.analyze_nog import (
    build_reaction_count_network_paths,
    load_multiplier_search_result,
)


class BuildReactionCountNetworkPathsTests(unittest.TestCase):
    def test_fractional_multiplier_builds_exact_targets(self) -> None:
        paths = build_reaction_count_network_paths(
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
        with self.assertRaisesRegex(ValueError, "non-integer"):
            build_reaction_count_network_paths(
                data_dir=Path("/data"),
                sizes=(63,),
                seeds=(0,),
                reaction_multipliers=(Fraction(3, 2),),
            )


class LoadMultiplierSearchResultTests(unittest.TestCase):
    def test_parent_directory_resolves_single_winner(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            winner = parent / "multiplier_11_7"
            winner.mkdir()
            manifest = {
                "selected_multiplier": "11/7",
                "network_files": [],
            }
            (winner / "multiplier_search.json").write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )

            result_dir, multiplier, loaded = load_multiplier_search_result(
                parent
            )

        self.assertEqual(result_dir, winner.resolve())
        self.assertEqual(multiplier, Fraction(11, 7))
        self.assertEqual(loaded, manifest)

    def test_multiple_winners_require_explicit_selection(self) -> None:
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
                load_multiplier_search_result(parent)


if __name__ == "__main__":
    unittest.main()
