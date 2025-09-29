from __future__ import annotations
from typing import Mapping, Tuple
from .base import Constraint
from ..Chem.reaction import Reaction
from ..Chem.formula import HillFormula


def _sum_side(side, assignment) -> dict[str, int]:
    totals: dict[str, int] = {}
    for t in side:
        f = assignment[t.letter]
        for el, n in f.elements.items():
            totals[el] = totals.get(el, 0) + t.coeff * n
    return totals


class AtomBalance(Constraint):
    """
    Element-wise conservation across each reaction.

    :param name: Name label (default 'AtomBalance').
    :type name: str
    """

    name = "AtomBalance"

    def check(self, reaction: Reaction, assignment: Mapping[str, HillFormula]) -> bool:
        left = _sum_side(reaction.lhs, assignment)
        right = _sum_side(reaction.rhs, assignment)
        # ensure identical keys and counts
        keys = set(left) | set(right)
        return all(left.get(k, 0) == right.get(k, 0) for k in keys)
