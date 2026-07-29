"""Immutable scientific specification of a SynDOKU problem."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

from ..chem.reaction import ReactionNetwork
from .molecule import MoleculeLibrary
from .rule import RuleLibrary


@dataclass(frozen=True, slots=True)
class Problem:
    """Constrained realizability problem.

    A problem contains only scientific input: an abstract reaction network,
    candidate molecules, and allowed graph-transformation rules. Parsing,
    derived structural analysis, and mutable search state are handled by
    separate components.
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
        # Transitional aliases. New code should use the scientific names above.
        abstract_entities: Optional[Iterable[str]] = None,
        letters: Optional[Iterable[str]] = None,
        spool: Optional[Iterable[str]] = None,
        fpool: Optional[Iterable[Any] | Mapping[str, Any]] = None,
        tpool: Optional[Mapping[str, Any]] = None,
        reaction_templates: Optional[Mapping[str, Any]] = None,
        **legacy_analysis_options: Any,
    ) -> "Problem":
        """Transitional constructor; delegates construction to ProblemBuilder."""
        from .problem_builder import ProblemBuilder

        def resolve(
            name: str,
            value: Any,
            aliases: tuple[tuple[str, Any], ...],
        ) -> Any:
            provided = [(name, value)] if value is not None else []
            provided.extend(
                (alias_name, alias_value)
                for alias_name, alias_value in aliases
                if alias_value is not None
            )
            if len(provided) > 1:
                names = ", ".join(f"`{item[0]}`" for item in provided)
                raise ValueError(f"Provide only one of {names}.")
            return provided[0][1] if provided else None

        resolved_entities = resolve(
            "entities",
            entities,
            (
                ("abstract_entities", abstract_entities),
                ("letters", letters),
            ),
        )
        resolved_structures = resolve(
            "molecular_structures",
            molecular_structures,
            (("spool", spool),),
        )
        resolved_formulas = resolve(
            "molecular_formulas",
            molecular_formulas,
            (("fpool", fpool),),
        )
        resolved_rules = resolve(
            "rules",
            rules,
            (
                ("reaction_templates", reaction_templates),
                ("tpool", tpool),
            ),
        )

        # These options formerly triggered mutable derived state during parsing.
        # They are accepted temporarily so old callers can migrate to
        # ProblemAnalyzer without breaking file loading.
        supported_legacy = {
            "detect_symmetry",
            "build_conservation_law",
            "max_level",
            "allow_unknown",
            "unknown_token",
            "infer_missing_species",
        }
        unexpected = set(legacy_analysis_options) - supported_legacy
        if unexpected:
            names = ", ".join(sorted(unexpected))
            raise TypeError(f"Unexpected Problem.parse option(s): {names}")
        if legacy_analysis_options:
            warnings.warn(
                "Problem.parse analysis/search options are deprecated; use "
                "ProblemAnalyzer or solver configuration instead.",
                DeprecationWarning,
                stacklevel=2,
            )

        return ProblemBuilder.from_strings(
            reactions=reactions,
            entities=resolved_entities,
            molecular_structures=resolved_structures,
            molecular_formulas=resolved_formulas,
            rules=resolved_rules,
            reaction_pattern_order=reaction_pattern_order,
        )

    # Read-only aliases keep existing algorithms operational during migration.
    @property
    def letters(self) -> tuple[str, ...]:
        return self.entities

    @property
    def reactions(self) -> ReactionNetwork:
        return self.network

    @property
    def fpool(self):
        return self.molecules.formulas

    @property
    def spool(self):
        return {
            candidate.id: candidate.formula.to_hill()
            for candidate in self.molecules.candidates
            if candidate.smiles is not None
        }

    @property
    def tpool(self):
        return self.rules


__all__ = ["Problem"]
