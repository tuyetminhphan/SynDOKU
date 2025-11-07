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
    - If the formula contains elements other than C and H, the CHx test is
      treated as not-applicable and returns True (we do not reject such
      species here).
    - If C == 0 (e.g. H2), the test is not applicable and returns True.
    - For C >= 1 and pure C/H formulas we:
        1. check parity constraint (H - charge even)
        2. check if the formula is neutral methane (CH4) → True.
        3. apply a conservative saturation upper-bound for neutral species:
           H <= 2*C + 2 (if violated -> reject)
        43. search for integer (x3,x2,x1,x0) solution using an efficient
           per-x3 bound calculation (no nested full search).

    :param name: human readable constraint name (class attribute).
    :type name: str

    **Example**

    .. code-block:: python

        >>> from syndoku.Constraint.chx_feasible import CHxFeasible
        >>> from syndoku.Chem.formula import parse_hill
        >>> from syndoku.Chem.reaction import Reaction
        >>> # Example of both sides having a viable hydrocarbon formula
        >>> rxn = Reaction.parse("3A >> B")
        >>> assignment = {
        ...     "A": parse_hill("C2H2"),   # acetylene (feasible)
        ...     "B": parse_hill("C6H6"),
        ... }
        >>> CHxFeasible().check(rxn, assignment)
        True

        >>> # Example of an infeasible hydrocarbon formula (too many H for given C):
        >>> rxn = Reaction.parse("A >> B")
        >>> assignment = {
        ...     "A": parse_hill("C2H6"),
        ...     "B": parse_hill("C2H8"),   # H=8 exceeds neutral saturation bound 2*C+2 = 6
        ... }
        >>> CHxFeasible().check(rxn, assignment)
        False

        >>> # Not-applicable example: contains element other than C/H (O present) -> treated as True
        >>> rxn = Reaction.parse("X + Y >> Z")
        >>> assignment = {
        ...     "X": parse_hill("CH3CHO"),
        ...     "Y": parse_hill("H2"),
        ...     "Z": parse_hill("C2H5OH"),
        ... }
        >>> CHxFeasible().check(rxn, assignment)
        True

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

        **Example**

        .. code-block:: python

            >>> from syndoku.Constraint.chx_feasible import CHxFeasible
            >>> from syndoku.Chem.formula import parse_hill
            >>> CHxFeasible._ok_formula(parse_hill("CH3"))
            False

            >>> CHxFeasible._ok_formula(parse_hill("CH3+"))
            True

        """
        # If the formula contains elements beyond C/H, skip this check (not applicable)
        els = set(formula.elements)
        if not els.issubset({"C", "H"}):
            return True

        C = int(formula.elements.get("C", 0))
        H = int(formula.elements.get("H", 0))
        q = int(formula.charge or 0)

        # Non-carbon species (e.g. H2) are not subject to CHx decomposition — accept them.
        if C == 0:
            return True

        # Parity rule for hydrocarbons: H ≡ q (mod 2)  (neutral → H even)
        if (H - q) % 2 != 0:
            return False

        # Saturation upper bound for neutral hydrocarbons:
        # H <= 2C + 2. (Unsaturation/rings only reduce H by multiples of 2.)
        if q == 0 and H > 2 * C + 2:
            return False

        # --- Special case: the only all-CH4 structure is methane itself ---
        if q == 0 and C == 1 and H == 4:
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
