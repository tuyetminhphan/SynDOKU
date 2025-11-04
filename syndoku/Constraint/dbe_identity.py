from __future__ import annotations
from typing import Mapping
from .base import Constraint
from ..Chem.reaction import Reaction
from ..Chem.formula import HillFormula, dbe


class DBEIdentity(Constraint):
    """
    DBE identity under molecule merge/split:

      Sum DBE(products) = Sum DBE(reactants) - (R - P)

    where R (resp. P) is the total stoichiometric count of molecules on LHS (resp. RHS).

    Assumes atom balance holds and uses standard organic DBE definition (C/H/N/X).


    **Example**

    .. code-block:: python

        >>> from syndoku.Constraint.dbe_identity import DBEIdentity
        >>> from syndoku.Chem.formula import parse_hill
        >>> rxn = Reaction.parse("X+2Y >> Z)"
        >>> assignment = {
            "X": parse_hill("C2H2"),
            "Y": parse_hill("H2"),
            "Z": parse_hill("C2H6"),
            }
        >>> dbe = DBEIdentity()
        >>> dbe.check(rxn, assignment)
        True

    """

    name = "DBEIdentity"

    def check(self, reaction: Reaction, assignment: Mapping[str, HillFormula]) -> bool:
        d_l = sum(t.coeff * dbe(assignment[t.letter]) for t in reaction.lhs)
        d_r = sum(t.coeff * dbe(assignment[t.letter]) for t in reaction.rhs)
        R = sum(t.coeff for t in reaction.lhs)
        P = sum(t.coeff for t in reaction.rhs)
        return d_r == d_l - (R - P)
