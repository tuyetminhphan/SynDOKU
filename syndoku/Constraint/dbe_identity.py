from __future__ import annotations
from typing import Mapping, Optional, List

from .base import Constraint
from ..Chem.reaction import Reaction
from ..Chem.formula import HillFormula, dbe
from ..Utils.trace import PruningTrace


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
        >>> rxn = Reaction.parse("X+2Y >> Z)")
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

    def __init__(self) -> None:
        self.last_traces: List[PruningTrace] = []

    def check(
        self,
        reaction: Reaction,
        assignment: Mapping[str, HillFormula],
        *,
        traces: bool = False,
        depth: Optional[int] = None,
    ) -> bool:
        if traces:
            self.last_traces = []

        d_l = sum(t.coeff * dbe(assignment[t.letter]) for t in reaction.lhs)
        d_r = sum(t.coeff * dbe(assignment[t.letter]) for t in reaction.rhs)
        R = sum(t.coeff for t in reaction.lhs)
        P = sum(t.coeff for t in reaction.rhs)
        result = d_r == d_l - (R - P)

        if traces:
            expected_rhs_dbe = d_l - (R - P)

            self.last_traces.append(
                PruningTrace.exact(
                    event="dbe_identity_passed" if result else "dbe_identity_failed",
                    reaction=reaction,
                    constraint=self.name,
                    assignment={
                        str(letter): str(formula)
                        for letter, formula in assignment.items()
                    },
                    result=result,
                    depth=depth,
                    reason=None if result else "DBE identity does not hold",
                    meta={
                        "dbe_lhs": d_l,
                        "dbe_rhs": d_r,
                        "n_reactants": R,
                        "n_products": P,
                        "expected_rhs_dbe": expected_rhs_dbe,
                    },
                )
            )

        return result