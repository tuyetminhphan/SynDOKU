import unittest
from syndoku.Constraint.dbe_identity import DBEIdentity
from syndoku.Chem.reaction import Reaction, ReactionTerm
from syndoku.Chem.formula import parse_hill, dbe


class TestDBEIdentity(unittest.TestCase):
    def test_true(self):
        rxn = Reaction.parse("X+2Y >> Z")

        assignment = {
            "X": parse_hill("C2H2"),
            "Y": parse_hill("H2"),
            "Z": parse_hill("C2H6"),
        }
        dbe = DBEIdentity()
        self.assertTrue(dbe.check(rxn, assignment))

    def test_false(self):
        rxn = rxn = Reaction.parse("2X+Y >> Z")

        assignment = {
            "X": parse_hill("C2H2"),
            "Y": parse_hill("H2"),
            "Z": parse_hill("C2H6"),
        }
        dbe = DBEIdentity()
        self.assertFalse(dbe.check(rxn, assignment))


if __name__ == "__main__":
    unittest.main()
