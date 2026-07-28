from fractions import Fraction
import random
import unittest

from syndoku.benchmarks.nog.extend_nog import (
    _build_symmetry_closed_bundles,
    _candidate_multipliers_in_range,
    _choose_bundles_with_exact_size,
    _normalize_reaction_pattern_ratio_values,
    _normalize_symmetry_orbit_sizes,
    _parse_multiplier,
    _reaction_key_under_swap,
    _target_reactions_for_multiplier,
)
from syndoku.benchmarks.mod_network_control import ConcreteReaction


class NormalizeSymmetryOrbitSizesTests(unittest.TestCase):
    def test_none_disables_symmetry_constraint(self) -> None:
        self.assertIsNone(_normalize_symmetry_orbit_sizes(None))

    def test_sizes_are_normalized(self) -> None:
        self.assertEqual(
            _normalize_symmetry_orbit_sizes((3, 2, 2)),
            (2, 2, 3),
        )

    def test_empty_profile_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one size"):
            _normalize_symmetry_orbit_sizes(())

    def test_trivial_orbit_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 2"):
            _normalize_symmetry_orbit_sizes((1, 2))


class NormalizeReactionPatternRatioValuesTests(unittest.TestCase):
    def test_none_disables_pattern_constraint(self) -> None:
        self.assertIsNone(_normalize_reaction_pattern_ratio_values(None))

    def test_equal_pattern_ratio_is_normalized(self) -> None:
        self.assertEqual(
            _normalize_reaction_pattern_ratio_values((1, 1, 1)),
            (1.0, 1.0, 1.0),
        )

    def test_ratio_requires_three_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "three values"):
            _normalize_reaction_pattern_ratio_values((1, 1))

    def test_negative_ratio_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            _normalize_reaction_pattern_ratio_values((1, -1, 1))


class SymmetryBundleTests(unittest.TestCase):
    def test_reaction_key_is_swapped_on_both_sides(self) -> None:
        key = (("A", "C"), ("B",))
        self.assertEqual(
            _reaction_key_under_swap(key, {"A": "B", "B": "A"}),
            (("B", "C"), ("A",)),
        )

    def test_only_complete_symmetry_bundles_are_retained(self) -> None:
        candidates = (
            ConcreteReaction(("A",), ("C",)),
            ConcreteReaction(("B",), ("C",)),
            ConcreteReaction(("A", "B"), ("C",)),
            ConcreteReaction(("A",), ("D",)),
        )
        bundles = _build_symmetry_closed_bundles(
            candidates,
            base_keys=frozenset(),
            swaps=({"A": "B", "B": "A"},),
        )
        self.assertEqual(sorted(len(bundle) for bundle in bundles), [1, 2])
        retained = {
            reaction.key
            for bundle in bundles
            for reaction in bundle
        }
        self.assertNotIn((("A",), ("D",)), retained)

    def test_exact_bundle_size_selection(self) -> None:
        bundles = (
            (ConcreteReaction(("A",), ("B",)),),
            (
                ConcreteReaction(("C",), ("D",)),
                ConcreteReaction(("E",), ("F",)),
            ),
        )
        selected = _choose_bundles_with_exact_size(
            bundles,
            3,
            random.Random(7),
        )
        self.assertIsNotNone(selected)
        self.assertEqual(sum(len(bundle) for bundle in selected or ()), 3)


class ReactionMultiplierRangeTests(unittest.TestCase):
    def test_decimal_multiplier_is_parsed_exactly(self) -> None:
        self.assertEqual(_parse_multiplier("1.5"), Fraction(3, 2))
        self.assertEqual(_parse_multiplier("11/7"), Fraction(11, 7))

    def test_non_integer_target_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-integer"):
            _target_reactions_for_multiplier(63, Fraction(3, 2))

    def test_equal_ratio_candidates_are_exact_and_descending(self) -> None:
        candidates = _candidate_multipliers_in_range(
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

    def test_reversed_range_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "LOWER <= UPPER"):
            _candidate_multipliers_in_range(
                (42, 63),
                lower=Fraction(2),
                upper=Fraction(3, 2),
            )


if __name__ == "__main__":
    unittest.main()
