import unittest
from dataclasses import FrozenInstanceError
from typing import List
from syndoku.Chem.reaction import Reaction, ReactionTerm, _parse_side


class TestReactionParsing(unittest.TestCase):
    def test_simple_reaction_parses_correctly(self):
        r = Reaction.parse("2A>>B")
        self.assertIsInstance(r, Reaction)
        self.assertEqual(r.lhs, (ReactionTerm(2, "A"),))
        self.assertEqual(r.rhs, (ReactionTerm(1, "B"),))

    def test_whitespace_and_lowercase_are_handled_and_uppercased(self):
        r = Reaction.parse(" h + 3c  >>  g ")
        # lhs should preserve order H then 3C, rhs a single G
        self.assertEqual(r.lhs, (ReactionTerm(1, "H"), ReactionTerm(3, "C")))
        self.assertEqual(r.rhs, (ReactionTerm(1, "G"),))

    def test_multi_digit_coefficients_and_multiple_terms(self):
        r = Reaction.parse("12C+4A>>2D+E")
        self.assertEqual(r.lhs, (ReactionTerm(12, "C"), ReactionTerm(4, "A")))
        self.assertEqual(r.rhs, (ReactionTerm(2, "D"), ReactionTerm(1, "E")))

    def test_empty_sides_allowed(self):
        # lhs empty
        r1 = Reaction.parse(">>B")
        self.assertEqual(r1.lhs, ())
        self.assertEqual(r1.rhs, (ReactionTerm(1, "B"),))

        # rhs empty
        r2 = Reaction.parse("A>>")
        self.assertEqual(r2.lhs, (ReactionTerm(1, "A"),))
        self.assertEqual(r2.rhs, ())

        # both empty
        r3 = Reaction.parse(">>")
        self.assertEqual(r3.lhs, ())
        self.assertEqual(r3.rhs, ())

    def test_terms_order_preserved(self):
        r = Reaction.parse("A+2B+3C>>D+E")
        self.assertEqual(
            r.lhs, (ReactionTerm(1, "A"), ReactionTerm(2, "B"), ReactionTerm(3, "C"))
        )
        self.assertEqual(r.rhs, (ReactionTerm(1, "D"), ReactionTerm(1, "E")))

    def test_reactionterm_is_frozen(self):
        rt = ReactionTerm(1, "A")
        # frozen dataclass should raise when trying to set attributes
        with self.assertRaises(FrozenInstanceError):
            rt.coeff = 5
        with self.assertRaises(FrozenInstanceError):
            rt.letter = "B"

    def test_lhs_rhs_are_tuples_immutable(self):
        r = Reaction.parse("A>>B")
        self.assertIsInstance(r.lhs, tuple)
        self.assertIsInstance(r.rhs, tuple)
        with self.assertRaises(AttributeError):
            r.lhs.append(ReactionTerm(1, "C"))  # tuples don't have append

    def test_reactionterm_equality(self):
        a = ReactionTerm(1, "A")
        b = ReactionTerm(1, "A")
        c = ReactionTerm(2, "A")
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


class TestParseSideAndErrors(unittest.TestCase):
    def test_missing_double_arrow_raises_valueerror(self):
        with self.assertRaisesRegex(ValueError, r"Bad reaction:"):
            Reaction.parse("A>B")  # missing '>>'

        with self.assertRaisesRegex(ValueError, r"Bad reaction:"):
            Reaction.parse("no arrows at all")

    def test_missing_letter_after_coeff_raises(self):
        # chunk that is only digits is invalid: "Missing letter in term '2'"
        with self.assertRaisesRegex(ValueError, r"Missing letter in term '2'"):
            Reaction.parse("2>>A")

        with self.assertRaisesRegex(ValueError, r"Missing letter in term '123'"):
            # lhs only digits
            Reaction.parse("123>>B")

    def test_invalid_letter_length_raises(self):
        # multiple letters should trigger the single-letter check
        with self.assertRaisesRegex(
            ValueError, r"Expected single uppercase letter, got 'AB'"
        ):
            Reaction.parse("2AB>>C")

        with self.assertRaisesRegex(
            ValueError, r"Expected single uppercase letter, got 'AB'"
        ):
            # on rhs
            Reaction.parse("A>>2AB")

    def test_non_alpha_letter_raises(self):
        with self.assertRaisesRegex(
            ValueError, r"Expected single uppercase letter, got '\$'"
        ):
            Reaction.parse("2$>>A")

    def test__parse_side_empty_and_generator_behavior(self):
        # empty side returns empty list
        self.assertEqual(list(_parse_side("")), [])

        # non-empty returns an iterable of ReactionTerm
        terms = list(_parse_side("A+3b+12C"))
        self.assertEqual(
            terms, [ReactionTerm(1, "A"), ReactionTerm(3, "B"), ReactionTerm(12, "C")]
        )


if __name__ == "__main__":
    unittest.main()
