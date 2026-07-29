"""Tests for :mod:`syndoku.models.problem`."""

import unittest
from unittest.mock import patch

from syndoku.chem.reaction import Reaction
from syndoku.models.problem import Problem


class TestProblem(unittest.TestCase):
    """Test problem construction, symmetry helpers, and domain access."""

    def test_parse_and_domains(self) -> None:
        """Build formula and structure problems and expose their domains."""
        problem = Problem.parse(
            reactions=["2A>>B"],
            fpool=["H2", "H4"],
            detect_symmetry=False,
            build_conservation_law=False,
        )
        self.assertEqual(problem.letters, ("A", "B"))
        self.assertEqual(set(problem.domain()), {"A", "B"})
        custom = problem.domain_from_mapping({"A": ["H2"], "B": ["H4"]})
        self.assertEqual(custom["A"], ("H2",))
        self.assertEqual(problem.letter_frequencies(), {"A": 2, "B": 1})
        self.assertEqual(problem.letter_frequencies(False), {"A": 1, "B": 1})

        structure = Problem.parse(
            reactions=["A>>B"],
            spool=["C", "O"],
            detect_symmetry=False,
            build_conservation_law=False,
        )
        self.assertEqual(len(structure.spool), 2)

    def test_parse_validation(self) -> None:
        """Reject empty, duplicate, missing, and unreferenced letter sets."""
        kwargs = {
            "fpool": ["H2"],
            "detect_symmetry": False,
            "build_conservation_law": False,
        }
        with self.assertRaises(ValueError):
            Problem.parse(reactions=[], **kwargs)
        with self.assertRaises(ValueError):
            Problem.parse(reactions=["A>>B"], letters=["A", "A"], **kwargs)
        with self.assertRaises(ValueError):
            Problem.parse(reactions=["A>>B"], letters=["A"], **kwargs)
        with self.assertRaises(ValueError):
            Problem.parse(reactions=["A>>B"], letters=["Z"], **kwargs)

    def test_symmetry_signatures_and_blocks(self) -> None:
        """Recognize independent swaps and filter trivial group orbits."""
        reactions = ("A>>C", "B>>C")
        blocks = Problem._independent_symmetry_blocks(
            reactions,
            (("A", "B"), ("C",)),
        )
        self.assertEqual(blocks, (frozenset({"A", "B"}),))
        signature = Problem._reaction_multiset_signature(
            tuple(Reaction.parse(reaction) for reaction in reactions)
        )
        swapped = Problem._reaction_multiset_signature(
            tuple(Reaction.parse(reaction) for reaction in reactions),
            swap=("A", "B"),
        )
        self.assertEqual(signature, swapped)
        with patch.object(
            Problem,
            "_detect_symmetry_orbits",
            return_value=(frozenset({"A", "B"}),),
        ):
            self.assertEqual(
                Problem._detect_pure_swap_orbits(reactions, letters=("A", "B", "C")),
                (frozenset({"A", "B"}),),
            )


if __name__ == "__main__":
    unittest.main()
