# chem_assign/Constraint/chx_feasible.py
from __future__ import annotations
from typing import Mapping
from .base import Constraint
from ..Chem.reaction import Reaction
from ..Chem.formula import HillFormula


class CHxFeasible(Constraint):
    """
    Fragment-style feasibility for **pure C/H species** only.

    Rationale
    ---------
    Any hydrocarbon (C/H only) can be decomposed into integer counts of
    - CH3 (x3)
    - CH2 (x2)
    - CH  (x1)
    - C   (x0)

    These satisfy:
        x3 + x2 + x1 + x0 = C
        3*x3 + 2*x2 + 1*x1 + 0*x0 = H

    This is a **necessary** (not sufficient) valence-compatibility check: if no
    nonnegative integer solution exists, the formula is chemically impossible
    as a connected hydrocarbon skeleton with saturating hydrogen counts.

    Implementation detail
    ---------------------
    - If a formula contains elements **other than** C & H (e.g., O, N, halogens),
      the CHx feasibility test is skipped for that species (returns True).
    - If a formula has C == 0 (e.g., H2, O2, etc.), it is treated as "not a hydrocarbon"
      so the CHx check is skipped (returns True).  This avoids rejecting valid reagents
      such as molecular hydrogen (H2).
    - For C >= 1 and composition only C/H the small integer search enumerates
      x3 in [0..C] and x2 in feasible range; small C (<=6 in your pool) is trivial.

    :param name: human readable constraint name (class attribute).
    :type name: str
    """

    name = "CHxFeasible"

    @staticmethod
    def _ok_formula(formula: HillFormula) -> bool:
        """
        Check CHx feasibility for a single HillFormula.

        :param formula: HillFormula to check.
        :type formula: HillFormula
        :return: True if formula is CHx-feasible or not applicable (non-C/H or C==0).
        :rtype: bool
        """
        # If the formula contains elements beyond C/H, skip this check (not applicable)
        els = set(formula.elements)
        if not els.issubset({"C", "H"}):
            return True

        C = int(formula.elements.get("C", 0))
        H = int(formula.elements.get("H", 0))

        # Non-carbon species (e.g. H2) are not subject to CHx decomposition — accept them.
        if C == 0:
            return True

        # Now search integers x3,x2,x1,x0 >= 0:
        # x3 + x2 + x1 + x0 = C
        # 3*x3 + 2*x2 + 1*x1 + 0*x0 = H
        # Loop x3 in [0..C], x2 in feasible range — small search for small C.
        for x3 in range(0, min(C, H // 3 if H >= 0 else 0) + 1):
            H_after_3 = H - 3 * x3
            C_after_3 = C - x3
            if H_after_3 < 0 or C_after_3 < 0:
                continue
            max_x2 = min(C_after_3, H_after_3 // 2 if H_after_3 >= 0 else -1)
            for x2 in range(0, max(0, max_x2) + 1):
                x1 = H_after_3 - 2 * x2
                x0 = C_after_3 - x2 - x1
                if x1 < 0 or x0 < 0:
                    continue
                # Found nonnegative integer solution
                return True
        # No integer decomposition found => fail
        return False

    def check(self, reaction: Reaction, assignment: Mapping[str, HillFormula]) -> bool:
        """
        Apply the CHx feasibility check to every species present in the reaction.

        :param reaction: Reaction object to validate.
        :type reaction: Reaction
        :param assignment: Mapping from letter (e.g. 'A') to HillFormula.
        :type assignment: Mapping[str, HillFormula]
        :return: True if all species in the reaction pass CHx feasibility or it is not applicable.
        :rtype: bool
        """
        letters = {t.letter for t in reaction.lhs} | {t.letter for t in reaction.rhs}
        for L in letters:
            if not self._ok_formula(assignment[L]):
                return False
        return True
