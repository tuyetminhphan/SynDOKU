from __future__ import annotations
from typing import Mapping
from .base import Constraint
from ..Chem.reaction import Reaction
from ..Chem.formula import HillFormula, HALOGENS, dbe


class GeneralValenceBounds(Constraint):
    """
    Coarse Hill-wide sanity checks:
      - DBE >= 0
      - Hydrogen upper bound given substituents (alkane-like): H <= 2C + 2 - X + N
        (X = total halogens); oxygen/sulfur etc. do not increase the max H.
      - Non-negativity for all element counts.

    These are necessary but not sufficient bounds; they prune impossible formulas.

    :param enforce_upper_H: Enable the approximate H upper bound check.
    :type enforce_upper_H: bool
    """

    name = "GeneralValenceBounds"

    def __init__(self, enforce_upper_H: bool = True) -> None:
        self.enforce_upper_H = enforce_upper_H

    def _ok_formula(self, formula: HillFormula) -> bool:
        if any(n < 0 for n in formula.elements.values()):
            return False
        if dbe(formula) < 0:
            return False
        if not self.enforce_upper_H:
            return True
        C = formula.elements.get("C", 0)
        H = formula.elements.get("H", 0)
        N = formula.elements.get("N", 0)
        X = sum(formula.elements.get(x, 0) for x in HALOGENS)
        # crude upper bound (accounts for monovalent halogens reducing H, N adds one)
        return H <= 2 * C + 2 - X + N

    def check(self, reaction: Reaction, assignment: Mapping[str, HillFormula]) -> bool:
        letters = {t.letter for t in reaction.lhs} | {t.letter for t in reaction.rhs}
        return all(self._ok_formula(assignment[L]) for L in letters)
