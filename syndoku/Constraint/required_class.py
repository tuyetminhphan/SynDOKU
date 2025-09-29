from __future__ import annotations
from typing import Callable, Dict, Mapping
from .base import Constraint
from ..Chem.reaction import Reaction
from ..Chem.formula import HillFormula


class RequiredClass(Constraint):
    """
    Letter-level motif/class priors.
    Provide a dict: letter -> predicate(HillFormula)->bool

    :param requirements: Mapping of species letter to predicate on formulas.
    :type requirements: Dict[str, Callable[[HillFormula], bool]]
    """

    name = "RequiredClass"

    def __init__(self, requirements: Dict[str, Callable[[HillFormula], bool]]) -> None:
        self.reqs = dict(requirements)

    def check(self, reaction: Reaction, assignment: Mapping[str, HillFormula]) -> bool:
        letters = {t.letter for t in reaction.lhs} | {t.letter for t in reaction.rhs}
        for L in letters & self.reqs.keys():
            if not self.reqs[L](assignment[L]):
                return False
        return True
