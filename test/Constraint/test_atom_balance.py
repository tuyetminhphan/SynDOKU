import unittest
from syndoku.Constraint.atom_balance import AtomBalance, _sum_side
from syndoku.Chem.formula import parse_hill, HillFormula
from syndoku.Chem.reaction import Reaction, ReactionTerm


class TestAtomBalance(unittest.TestCase):
    def test_balanced_water_reaction_parse_and_mapping(self):
        rxn = Reaction.parse("2A+B >> 2C")
        assignment = {
            "A": parse_hill("H2"),
            "B": parse_hill("O2"),
            "C": parse_hill("H2O"),
        }
        ab = AtomBalance()
        self.assertTrue(ab.check(rxn, assignment))

    def test_unbalanced_simple_hydrogen(self):
        rxn = Reaction.parse("A >> B")
        assignment = {
            "A": parse_hill("H2"),
            "B": parse_hill("H"),
        }
        ab = AtomBalance()
        self.assertFalse(ab.check(rxn, assignment))

    def test_element_only_on_one_side_unbalanced(self):
        rxn = Reaction.parse("A >> B")
        assignment = {
            "A": parse_hill("H2"),
            "B": parse_hill("O2"),
        }
        ab = AtomBalance()
        self.assertFalse(ab.check(rxn, assignment))

    def test_sum_side_aggregation_across_multiple_terms(self):

        rxn = Reaction.parse("X+2Y >> Z")
        assignment = {
            "X": parse_hill("C2H2"),
            "Y": parse_hill("H2"),
            "Z": parse_hill("C2H6"),
        }
        ab = AtomBalance()
        self.assertTrue(ab.check(rxn, assignment))

    def test_missing_assignment_key_raises_keyerror(self):
        """
        If the reaction refers to a letter not provided in assignment, a KeyError is expected.
        """
        rxn = Reaction.parse("Z >> B")
        assignment = {
            "B": parse_hill("C")
            # "Z" intentionally missing
        }
        ab = AtomBalance()
        with self.assertRaises(KeyError):
            ab.check(rxn, assignment)


if __name__ == "__main__":
    unittest.main()
