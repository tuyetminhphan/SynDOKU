import unittest

from syndoku.chem.conservation_law import ConservationLawFinder
from syndoku.chem.reaction import ReactionNetwork


class TestConservationLawFinder(unittest.TestCase):
    def test_strictly_positive_conservation_law(self) -> None:
        """Check that both entry points require positive mass for every entity."""
        cases = (
            (("A>>B+C", "C>>A"), False),
            (("A >> B + C", "A >> C"), False),
            (("A >> A + B + C",), False),
            (("A + B >> C + D",), True),
            (("A+C+D>>2B",), True),
            (("2A >> B", "3A >> C"), True),
            ((">> A",), False),
            ((">>2B+2D", "A+2D>>3C"), False),
            (("A >> A",), True),
            ((), True),
        )
        for reactions, expected in cases:
            with self.subTest(reactions=reactions):
                network = ReactionNetwork.from_str(reactions)
                self.assertIs(
                    ConservationLawFinder.has_positive_law(network),
                    expected,
                )
                self.assertIs(network.is_conservative(), expected)

    @staticmethod
    def _group_signature(law):
        return tuple(sorted(tuple(group.levels) for group in law.io_groups))

    def test_io_groups_are_invariant_to_entity_order(self):
        reactions = ReactionNetwork.from_str(
            (
                "E>>A+F",
                "B>>D",
                "B+C>>E",
                "B+C>>D+F",
                "F>>C",
                "D+F>>C+A",
            )
        )

        alphabetical = ConservationLawFinder.find(
            reactions,
            entities=("A", "B", "C", "D", "E", "F"),
            max_level=12,
        )
        reversed_order = ConservationLawFinder.find(
            reactions,
            entities=("F", "E", "D", "C", "B", "A"),
            max_level=12,
        )

        expected = (
            ((1, ("A", "B", "D")),),
            ((1, ("C", "F")),),
        )
        self.assertEqual(self._group_signature(alphabetical), expected)
        self.assertEqual(
            self._group_signature(alphabetical),
            self._group_signature(reversed_order),
        )

    def test_levels_are_reduced_before_max_level_filtering(self):
        reactions = ReactionNetwork.from_str(("A>>B", "2A>>C"))

        law = ConservationLawFinder.find(
            reactions,
            entities=("C", "B", "A"),
            max_level=2,
        )

        self.assertEqual(
            self._group_signature(law),
            (((1, ("A", "B")), (2, ("C",))),),
        )


if __name__ == "__main__":
    unittest.main()
