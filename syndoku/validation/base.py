"""Interfaces shared by assignment validators."""

from __future__ import annotations
from typing import Any

from ..chem.reaction import Reaction


class Constraint:
    """
    Abstract base for a reaction-level feasibility constraint.

    Formula validators receive formulas keyed by entity label. Template
    validators receive structures and the candidate rules for the reaction.
    """

    name: str = "Constraint"

    def check(self, reaction: Reaction, *args: Any, **kwargs: Any) -> bool:
        """
        Validate one reaction under the provided assignment.

        :param reaction: Reaction to validate.
        :param args: Assignment and any positional inputs required by the validator.
        :param kwargs: Validator-specific options.
        :return: True if the reaction satisfies the constraint.

        """
        raise NotImplementedError
