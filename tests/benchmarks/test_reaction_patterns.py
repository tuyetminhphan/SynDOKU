"""Tests for :mod:`syndoku.benchmarks.reaction_patterns`."""

import unittest

from syndoku.benchmarks.reaction_patterns import (
    ReactionPatternController,
    analyse_reaction_patterns,
    classify_reaction_pattern,
    normalize_pattern_ratios,
    pattern_target_counts,
    reaction_pattern_rank,
    sort_reactions_by_pattern,
)
from syndoku.chem.reaction import Reaction, ReactionNetwork


class TestReactionPatterns(unittest.TestCase):
    """Test classification, normalization, analysis, and quota control."""

    def test_classification_sorting_and_validation(self) -> None:
        """Classify strings and objects and reject mixed inputs."""
        self.assertEqual(classify_reaction_pattern("A>>B"), "one_to_one")
        reaction = Reaction.parse("A>>B+C")
        self.assertEqual(classify_reaction_pattern(reaction), "one_to_many")
        self.assertLess(reaction_pattern_rank("A>>B"), reaction_pattern_rank(reaction))
        values = ("A+B>>C+D", "A>>B+C", "A>>B")
        self.assertEqual(sort_reactions_by_pattern(values)[0], "A>>B")
        objects = tuple(Reaction.parse(value) for value in values)
        self.assertIsInstance(sort_reactions_by_pattern(objects)[0], Reaction)
        self.assertEqual(sort_reactions_by_pattern([]), ())
        with self.assertRaises(TypeError):
            sort_reactions_by_pattern(["A>>B", reaction])

    def test_ratio_targets_and_errors(self) -> None:
        """Allocate integer quotas by largest remainder."""
        self.assertEqual(
            normalize_pattern_ratios((1, 2, 1)),
            {"one_to_one": 1.0, "one_to_many": 2.0, "many_to_many": 1.0},
        )
        self.assertEqual(sum(pattern_target_counts(7, (1, 1, 1)).values()), 7)
        self.assertEqual(
            pattern_target_counts(0, {"one_to_one": 1}),
            {
                "one_to_one": 0,
                "one_to_many": 0,
                "many_to_many": 0,
            },
        )
        for ratios in ((1, 2), (-1, 1, 1), (0, 0, 0)):
            with self.assertRaises(ValueError):
                normalize_pattern_ratios(ratios)
        with self.assertRaises(ValueError):
            pattern_target_counts(-1, (1, 1, 1))

    def test_input_normalization_and_analysis(self) -> None:
        """Analyze lists, networks, examples, and reaction-like objects."""
        reactions = ["A>>B", "A>>B+C", "A+B>>C+D"]
        analysis = analyse_reaction_patterns(reactions)
        self.assertEqual(analysis.n_reactions, 3)
        self.assertEqual(set(analysis.counts.values()), {1})
        self.assertEqual(analysis.to_dict()["normalized_ratio"]["one_to_one"], 1)
        benchmark = {
            "examples": [
                {"network": {"reactions": reactions[:1]}},
                {"network": {"reactions": reactions[1:]}},
            ]
        }
        self.assertEqual(analyse_reaction_patterns(benchmark).n_reactions, 3)
        self.assertEqual(
            analyse_reaction_patterns(benchmark, example_index=1).n_reactions,
            2,
        )
        self.assertEqual(
            analyse_reaction_patterns(ReactionNetwork.from_str(reactions)).n_reactions,
            3,
        )
        with self.assertRaises(IndexError):
            analyse_reaction_patterns(benchmark, example_index=3)
        with self.assertRaises(ValueError):
            analyse_reaction_patterns({})
        with self.assertRaises(TypeError):
            analyse_reaction_patterns("A>>B")
        with self.assertRaises(TypeError):
            analyse_reaction_patterns([object()])

    def test_controller(self) -> None:
        """Track deficits, acceptance, scores, and completion."""
        controller = ReactionPatternController.create(3, (1, 1, 1), ["A>>B"])
        self.assertEqual(controller.remaining("one_to_one"), 0)
        self.assertFalse(controller.can_accept("A>>B"))
        self.assertTrue(controller.can_accept("A>>B", strict=False))
        self.assertGreater(controller.score("A>>B+C"), 0)
        controller.add("A>>B+C")
        controller.add("A+B>>C+D")
        self.assertTrue(controller.complete())
        self.assertTrue(
            all(item["remaining"] == 0 for item in controller.summary().values())
        )
        self.assertEqual(controller.score("A>>B"), 0)


if __name__ == "__main__":
    unittest.main()
