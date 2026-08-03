"""Immutable specification of a SynDOKU problem."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

from ..chem.reaction import ReactionNetwork
from .molecule import MoleculeLibrary
from .rule import RuleLibrary


@dataclass(frozen=True, slots=True)
class Problem:
    """Constrained realizability problem.

    A problem contains an abstract reaction network, candidate molecules, and
    allowed graph-transformation rules. Parsing, derived structural analysis,
    and mutable search state are handled by separate components.
    """

    network: ReactionNetwork
    molecules: MoleculeLibrary
    rules: RuleLibrary

    @property
    def entities(self) -> tuple[str, ...]:
        """Abstract entities referenced by the reaction network."""
        return self.network.species

    @classmethod
    def parse(
        cls,
        *,
        reactions: Iterable[str],
        entities: Optional[Iterable[str]] = None,
        molecular_structures: Optional[Iterable[str]] = None,
        molecular_formulas: Optional[Iterable[Any] | Mapping[str, Any]] = None,
        rules: Optional[Mapping[str, Any]] = None,
        reaction_pattern_order: str = "ascending",
    ) -> "Problem":
        """Build a problem from textual reactions and molecule candidates."""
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
