"""Derived structural analysis for realizability problems."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from types import MappingProxyType
from typing import Mapping, Optional

from ..chem.conservation_law import ConservationLaw, ConservationLawFinder
from ..chem.reaction import ReactionNetwork
from ..symmetry.detection import detect_symmetry_orbits
from .problem_view import ProblemView


@dataclass(frozen=True, slots=True)
class ProblemAnalysis:
    """Derived structural information for a reaction network.

    :param symmetry_orbits: Groups of entities related by network automorphisms.
    :param conservation_law: Computed conservation-law summary, if requested.
    :param stoichiometric_frequency: Sum of absolute net coefficients by entity label.
    :param reaction_incidence_frequency: Number of reactions with a nonzero net
        coefficient for each entity label.
    """

    symmetry_orbits: tuple[frozenset[str], ...] = tuple()
    conservation_law: Optional[ConservationLaw] = None
    stoichiometric_frequency: Mapping[str, int] = field(
        default_factory=lambda: MappingProxyType({})
    )
    reaction_incidence_frequency: Mapping[str, int] = field(
        default_factory=lambda: MappingProxyType({})
    )


class ProblemAnalyzer:
    """Compute symmetry and conservation information without mutating a problem."""

    def analyze(
        self,
        problem: "ProblemView",
        *,
        detect_symmetry: bool = True,
        find_conservation_law: bool = True,
        max_level: int = 50,
    ) -> ProblemAnalysis:
        """
        Calculate the structural properties of a problem.

        :param problem: Reaction network and candidate libraries to use.
        :param detect_symmetry: Whether to compute symmetry information.
        :param find_conservation_law: Whether to compute conservation-law information.
        :param max_level: Largest formula multiplier included in the conservation-law groups.
        :return: Requested symmetry and conservation information and reaction statistics.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import ProblemBuilder
            >>> from syndoku.models.problem_analysis import ProblemAnalyzer
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"], molecular_formulas=["H2", "H4"]
            ... )
            >>> analysis = ProblemAnalyzer().analyze(problem)
            >>> dict(analysis.stoichiometric_frequency)
            {'A': 2, 'B': 1}
        """
        return self._analyze_network(
            problem.network,
            detect_symmetry=detect_symmetry,
            find_conservation_law=find_conservation_law,
            max_level=max_level,
        )

    @staticmethod
    @lru_cache(maxsize=256)
    def _analyze_network(
        network: ReactionNetwork,
        *,
        detect_symmetry: bool,
        find_conservation_law: bool,
        max_level: int,
    ) -> ProblemAnalysis:
        """
        Cache structural analysis by the immutable reaction network and options.

        :param network: Network to analyze.
        :param detect_symmetry: Whether to detect automorphism orbits.
        :param find_conservation_law: Whether to compute the conservation law.
        :param max_level: Largest stoichiometric multiplier for formula groups.
        :return: Structural analysis of the network.

        **Example**

        .. code-block:: pycon

            >>> network = ReactionNetwork.from_str(["2A>>B"])
            >>> analysis = ProblemAnalyzer._analyze_network(
            ...     network, detect_symmetry=False, find_conservation_law=True, max_level=12
            ... )
            >>> analysis.stoichiometric_frequency["A"]
            2
        """
        entities = network.entities
        symmetry_orbits = (
            detect_symmetry_orbits(
                network.text(),
                entities=entities,
                include_rule=False,
                node_attr_keys=("kind",),
                edge_attr_keys=("role", "stoich"),
                integer_ids=False,
                include_stoich=True,
                max_depth=None,
                timeout_sec=None,
            )
            if detect_symmetry
            else tuple()
        )

        conservation_law = (
            ConservationLawFinder.find(
                network,
                entities=entities,
                max_level=max_level,
            )
            if find_conservation_law
            else None
        )

        matrix = network.stoichiometric_matrix(entity_order=entities)
        stoichiometric_frequency = {
            entity: sum(abs(int(value)) for value in matrix[index])
            for index, entity in enumerate(entities)
        }
        reaction_incidence_frequency = {
            entity: sum(1 for value in matrix[index] if int(value) != 0)
            for index, entity in enumerate(entities)
        }

        return ProblemAnalysis(
            symmetry_orbits=symmetry_orbits,
            conservation_law=conservation_law,
            stoichiometric_frequency=MappingProxyType(stoichiometric_frequency),
            reaction_incidence_frequency=MappingProxyType(reaction_incidence_frequency),
        )


__all__ = ["ProblemAnalysis", "ProblemAnalyzer"]
