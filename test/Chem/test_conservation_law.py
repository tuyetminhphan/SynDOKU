import unittest

from syndoku.Chem.conservation_law import ConservationLawFinder
from syndoku.Chem.reaction import ReactionNetwork


class TestConservationLawFinder(unittest.TestCase):
    @staticmethod
    def _group_signature(law):
        return tuple(sorted(tuple(group.levels) for group in law.io_groups))

    def test_io_groups_are_invariant_to_species_order(self):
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
            species=("A", "B", "C", "D", "E", "F"),
            max_level=12,
        )
        reversed_order = ConservationLawFinder.find(
            reactions,
            species=("F", "E", "D", "C", "B", "A"),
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
            species=("C", "B", "A"),
            max_level=2,
        )

        self.assertEqual(
            self._group_signature(law),
            (((1, ("A", "B")), (2, ("C",))),),
        )


if __name__ == "__main__":
    unittest.main()
