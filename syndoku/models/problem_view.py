"""Minimal interface consumed by solver and analysis components."""

from __future__ import annotations

from typing import Protocol

from ..chem.reaction import ReactionNetwork
from .molecule import MoleculeLibrary
from .rule import RuleLibrary


class ProblemView(Protocol):
    """Read-only problem data required by a solver."""

    network: ReactionNetwork
    molecules: MoleculeLibrary
    rules: RuleLibrary

    @property
    def entities(self) -> tuple[str, ...]:
        """
        Expose the entity labels referenced by the reaction network.

        :return: Ordered abstract entity labels.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import ProblemBuilder
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"], molecular_formulas=["H2", "H4"]
            ... )
            >>> problem.entities
            ('A', 'B')
        """
        ...


__all__ = ["ProblemView"]
