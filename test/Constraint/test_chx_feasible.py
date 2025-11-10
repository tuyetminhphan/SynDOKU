import unittest
from syndoku.Chem.formula import parse_hill
from syndoku.Chem.reaction import Reaction
from syndoku.Constraint.chx_feasible import CHxFeasible


class TestCHxFeasibleWithRealTypes(unittest.TestCase):

    def test_non_ch_skipped(self):
        # Formula contains O -> not a pure C/H species -> check should be True (skipped)
        hf = parse_hill("CH2O")  # formaldehyde
        self.assertTrue(CHxFeasible._ok_formula(hf))

    def test_c_zero_skipped(self):
        # No carbon (H2) -> not applicable -> True
        hf = parse_hill("H2O")
        self.assertTrue(CHxFeasible._ok_formula(hf))

    def test_valid_methane(self):
        # CH4 should be feasible
        hf = parse_hill("CH4")
        self.assertTrue(CHxFeasible._ok_formula(hf))

    def test_valid_ethane(self):
        # C2H6 -> 2 * CH3 should be feasible
        hf = parse_hill("C2H6")
        self.assertTrue(CHxFeasible._ok_formula(hf))

    def test_invalid_parity_rejected(self):
        # Neutral C1 H3 has wrong parity (H - charge odd) -> False
        hf = parse_hill("CH3")
        self.assertFalse(CHxFeasible._ok_formula(hf))

    def test_neutral_saturation_violation_rejected(self):
        # C2H7 for neutral species exceeds 2*C + 2 -> impossible
        hf = parse_hill("C2H7")
        self.assertFalse(CHxFeasible._ok_formula(hf))

    def test_charged_species_parity_and_decomposition(self):
        # Charged species: C=1,H=3,charge=1 -> (3-1)=2 even -> should be accepted
        hf = parse_hill("CH3+")
        self.assertTrue(CHxFeasible._ok_formula(hf))

    def test_check_all_species_valid(self):
        # Assignment contains both species; A valid hydrocarbon, B contains O (non-applicable).
        rxn = Reaction.parse("A >> B")
        assignment = {
            "A": parse_hill("C2H6"),
            "B": parse_hill("CH4O"),
        }
        self.assertTrue(CHxFeasible().check(rxn, assignment))


if __name__ == "__main__":
    unittest.main()
