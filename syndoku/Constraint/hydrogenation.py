from __future__ import annotations
from typing import Mapping
from .base import Constraint
from ..Chem.reaction import Reaction
from ..Chem.formula import HillFormula, dbe


class Hydrogenation(Constraint):
    """
    Enforce explicit hydrogenation steps: if k molecules with exact formula 'H2'
    appear on the LHS, then DBE must drop by exactly k in that reaction.

    :param strict: If True, requires the condition; if False, passes when H2 absent.
    :type strict: bool
    """

    name = "Hydrogenation"

    def __init__(self, strict: bool = True) -> None:
        self.strict = strict

    def check(self, reaction: Reaction, assignment: Mapping[str, HillFormula]) -> bool:
        k = 0
        for t in reaction.lhs:
            f = assignment[t.letter]
            if f.elements.get("H", 0) == 2 and len(f.elements) == 1:
                k += t.coeff
        if k == 0:
            return True  # nothing to enforce
        d_l = sum(t.coeff * dbe(assignment[t.letter]) for t in reaction.lhs)
        d_r = sum(t.coeff * dbe(assignment[t.letter]) for t in reaction.rhs)
        return d_r == d_l - k
