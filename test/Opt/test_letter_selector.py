import unittest

from syndoku.Domain.domain import Domain
from syndoku.Opt.letter_selector import LetterSelector
from syndoku.Opt.problem import Problem


class TestLetterSelector(unittest.TestCase):
    def setUp(self):
        self.problem = Problem.parse(
            reactions=["Z+A>>B", "Z+C>>D"],
            spool=["C", "CC", "CCC", "CCCC", "CCCCC"],
            detect_symmetry=False,
            build_mass_poset=False,
        )
        self.domain = Domain(
            {
                letter: ("C", "CC", "CCC")
                for letter in self.problem.letters
            }
        )
        self.selector = LetterSelector(
            self.problem,
            self.domain,
            use_io_bonus=False,
        )

    def test_alphabetical_order_breaks_equal_completion_scores(self):
        self.assertEqual(
            self.selector.next_letter(set(self.problem.letters)),
            "B",
        )

    def test_completion_gain_breaks_mrv_tie(self):
        self.assertEqual(
            self.selector.next_letter({"A", "B", "Z"}),
            "Z",
        )

    def test_mrv_precedes_completion_gain(self):
        domain = Domain(
            {
                letter: (("C",) if letter == "A" else ("C", "CC"))
                for letter in self.problem.letters
            }
        )
        selector = LetterSelector(
            self.problem,
            domain,
            use_io_bonus=False,
        )

        self.assertEqual(
            selector.next_letter(set(self.problem.letters)),
            "A",
        )


if __name__ == "__main__":
    unittest.main()
