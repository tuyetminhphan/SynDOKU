import unittest
from syndoku.Constraint.required_class import RequiredClass
from syndoku.Chem.formula import parse_hill
from syndoku.Chem.reaction import Reaction


class TestRequiredClass(unittest.TestCase):
    def test_single_letter_requirement_pass(self):
        # Reaction A >> B, require A to have C==2
        rxn = Reaction.parse("3A>>B")
        req = RequiredClass({"A": lambda f: f.count("C") == 2})
        assignment = {
            "A": parse_hill("C2H2"),
            "B": parse_hill("C2H6"),
        }
        self.assertTrue(req.check(rxn, assignment))

    def test_single_letter_requirement_fail(self):
        rxn = Reaction.parse("3A>>B")
        req = RequiredClass({"A": lambda f: f.count("C") == 3})
        assignment = {
            "A": parse_hill("C2H2"),
            "B": parse_hill("C6H6"),
        }
        self.assertFalse(req.check(rxn, assignment))

    def test_letter_not_in_reaction_is_ignored(self):
        # requirement for Z should be ignored for reaction A>>B
        rxn = Reaction.parse("A>>B")
        # predicate for Z would fail if applied, but it's not in rxn
        req = RequiredClass({"Z": lambda f: f.count("C") == 3})
        assignment = {
            "A": parse_hill("C2H2"),
            "B": parse_hill("C6H6"),
        }
        # since Z not in reaction, nothing to check -> should pass
        self.assertTrue(req.check(rxn, assignment))

    def test_multiple_requirements_all_must_pass(self):
        rxn = Reaction.parse("B+C>>D")
        req = RequiredClass(
            {
                "B": lambda f: f.count("C") == 4,
                "C": lambda f: f.count("H") == 2,
            }
        )
        assignment = {
            "B": parse_hill("C4H4"),
            "C": parse_hill("H2"),
            "D": parse_hill("C4H6"),
        }
        self.assertTrue(req.check(rxn, assignment))

    def test_multiple_requirements_one_fails(self):
        rxn = Reaction.parse("B+C>>D")
        req = RequiredClass(
            {
                "B": lambda f: f.count("C") == 4,
                "C": lambda f: f.count("H") == 4,  # wrong predicate for C
            }
        )
        assignment = {
            "B": parse_hill("C4H4"),
            "C": parse_hill("H2"),  # H==2 -> should fail the C predicate
            "D": parse_hill("C4H6"),
        }
        self.assertFalse(req.check(rxn, assignment))

    def test_missing_assignment_key_raises(self):
        rxn = Reaction.parse("A>>B")
        req = RequiredClass({"A": lambda f: True})
        # assignment missing "A" should raise KeyError when check attempts assignment["A"]
        assignment = {"B": parse_hill("C2H6")}
        with self.assertRaises(KeyError):
            req.check(rxn, assignment)


if __name__ == "__main__":
    unittest.main()
