"""Immutable specification of a SynDOKU problem."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

from ..chem.reaction import ReactionNetwork
from .molecule import FormulaInput, MoleculeLibrary
from .rule import RuleLibrary


@dataclass(frozen=True, slots=True)
class Problem:
    """Constrained realizability problem.

    A problem contains an abstract reaction network, candidate molecules, and
    allowed graph-transformation rules. Parsing, derived structural analysis,
    and mutable search state are handled by separate components.

    :param network: Abstract reaction network that the assignment must realize.
    :param molecules: Candidate molecules indexed by candidate ID.
    :param rules: Allowed transformation rules indexed by template ID.
    """

    network: ReactionNetwork
    molecules: MoleculeLibrary
    rules: RuleLibrary

    @property
    def entities(self) -> tuple[str, ...]:
        """
        Abstract entities referenced by the reaction network.

        :return: Ordered abstract entity labels.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models.problem import Problem
            >>> problem = Problem.parse(reactions=["2A>>B"], molecular_formulas=["H2", "H4"])
            >>> problem.entities
            ('A', 'B')
        """
        return self.network.entities

    @classmethod
    def parse(
        cls,
        *,
        reactions: Iterable[str],
        entities: Optional[Iterable[str]] = None,
        molecular_structures: Optional[Iterable[str]] = None,
        molecular_formulas: FormulaInput | None = None,
        rules: Optional[Mapping[str, Any]] = None,
        reaction_pattern_order: str = "ascending",
    ) -> "Problem":
        """Build a problem from textual reactions and molecule candidates.

        :param reactions: Abstract reaction strings such as ``"2A>>B"``.
        :param entities: Expected entity labels. If omitted, infer them from the reactions.
        :param molecular_structures: Candidate SMILES strings.
        :param molecular_formulas: Candidate formulas or a mapping from candidate IDs
            to formulas. Used when no structures are supplied.
        :param rules: Mapping from template IDs to allowed reaction rules.
        :param reaction_pattern_order: Group reactions by pattern in
            ``"ascending"`` or ``"descending"`` order, or use ``"none"`` to keep input order.
        :return: Parsed network and candidate libraries.
        """
        from .problem_builder import ProblemBuilder

        return ProblemBuilder.from_strings(
            reactions=reactions,
            entities=entities,
            molecular_structures=molecular_structures,
            molecular_formulas=molecular_formulas,
            rules=rules,
            reaction_pattern_order=reaction_pattern_order,
        )


__all__ = ["Problem"]
