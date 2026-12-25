"""Construction and validation of :class:`Problem` objects."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Optional

from ..chem.reaction import ReactionNetwork
from .molecule import FormulaInput, MoleculeLibrary
from .problem import Problem
from .rule import RuleLibrary


class ProblemBuilder:
    """Build a problem from textual reactions and molecular candidates."""

    @classmethod
    def from_strings(
        cls,
        *,
        reactions: Iterable[str],
        entities: Optional[Iterable[str]] = None,
        molecular_formulas: FormulaInput | None = None,
        molecular_structures: Optional[Iterable[str]] = None,
        rules: Optional[Mapping[str, Any]] = None,
        reaction_pattern_order: str = "ascending",
    ) -> Problem:
        """
        Build a problem from abstract reactions and candidate data.

        :param reactions: Reactions to process.
        :param entities: Abstract entity labels.
        :param molecular_formulas: Candidate molecular formulas, optionally keyed by
            identifier.
        :param molecular_structures: Candidate structures written as SMILES strings.
        :param rules: Allowed reaction rules or templates.
        :param reaction_pattern_order: Order in which to sort reaction patterns.
        :return: Problem containing the validated network and candidate libraries.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import ProblemBuilder
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"],
            ...     molecular_formulas=["H2", "H4"],
            ... )
            >>> problem.entities
            ('A', 'B')
        """
        reaction_strings = tuple(str(reaction) for reaction in reactions)
        network = ReactionNetwork.from_str(reaction_strings).sorted_by_pattern(
            reaction_pattern_order
        )
        referenced = set(network.entities)

        if not referenced:
            raise ValueError("No abstract entities were referenced by the reactions.")

        if entities is not None:
            provided = tuple(str(entity) for entity in entities)
            if len(set(provided)) != len(provided):
                raise ValueError("`entities` contains duplicate labels.")
            missing = referenced - set(provided)
            if missing:
                raise ValueError(
                    "Reactions reference entities not present in `entities`: "
                    + ", ".join(sorted(missing))
                )
            extra = set(provided) - referenced
            if extra:
                raise ValueError(
                    "`entities` contains labels not referenced by the network: "
                    + ", ".join(sorted(extra))
                )

        if molecular_structures is not None:
            molecules = MoleculeLibrary.from_smiles(
                molecular_structures,
                strict=True,
            )
        elif molecular_formulas is not None:
            molecules = MoleculeLibrary.from_formulas(molecular_formulas)
        else:
            molecules = MoleculeLibrary.empty()

        rule_library = RuleLibrary.from_mapping(rules) if rules else RuleLibrary.empty()

        return Problem(
            network=network,
            molecules=molecules,
            rules=rule_library,
        )


__all__ = ["ProblemBuilder"]
