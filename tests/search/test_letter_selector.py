import unittest

from syndoku.models.domain import Domain
from syndoku.search.letter_selector import LetterSelector
from syndoku.models.problem import Problem


class TestLetterSelector(unittest.TestCase):
    def setUp(self):
        self.problem = Problem.parse(
            reactions=["Z+A>>B", "Z+C>>D"],
            spool=["C", "CC", "CCC", "CCCC", "CCCCC"],
            detect_symmetry=False,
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

    def test_empty_unassigned_set_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty unassigned"):
            self.selector.next_letter(set())

    def test_debug_log_uses_the_exact_selection_key_fields(self):
        with self.assertLogs(
            "syndoku.search.letter_selector",
            level="DEBUG",
        ) as captured:
            selected = self.selector.next_letter({"A", "B", "Z"})

        output = "\n".join(captured.output)
        expected_key = (
            "_SelectionKey(domain_size=3, neg_completion_gain=-3, "
            "neg_io_bonus=0, letter='Z')"
        )

        self.assertEqual(selected, "Z")
        self.assertIn(f"key={expected_key}", output)
        self.assertIn(f"chosen=Z chosen_key={expected_key}", output)
        self.assertNotIn(" completion_gain=3", output)
        self.assertNotIn(" io_bonus=0", output)


if __name__ == "__main__":
    unittest.main()
