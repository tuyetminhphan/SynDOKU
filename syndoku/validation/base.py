"""Implementation helpers for :mod:`syndoku.validation.base`."""

from __future__ import annotations
from typing import Mapping
from ..chem.reaction import Reaction
from ..chem.formula import HillFormula


class Constraint:
    """
    Abstract base for a reaction-level feasibility constraint.

    Implementations must check a single reaction under a given letter->formula assignment.

    :param name: Human-readable constraint name.
    :type name: str
    """

    name: str = "Constraint"

    def check(self, reaction: Reaction, assignment: Mapping[str, HillFormula]) -> bool:
        """
        Validate one reaction under the provided assignment.

        :param reaction: Reaction to validate.
        :type reaction: Reaction
        :param assignment: Mapping from species letter (e.g., 'A') to HillFormula.
        :type assignment: Mapping[str, HillFormula]
        :return: True if the reaction satisfies the constraint.
        :rtype: bool
        """
        raise NotImplementedError
