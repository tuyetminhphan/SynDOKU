"""Derived structural analysis for realizability problems."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping, Optional

from ..chem.conservation_law import ConservationLaw, ConservationLawFinder
from ..symmetry.detection import detect_symmetry_orbits

if TYPE_CHECKING:
    from .problem_view import ProblemView


@dataclass(frozen=True, slots=True)
class ProblemAnalysis:
    """Derived facts that are not part of the scientific problem input."""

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
        return self._analyze_network(
            problem.network,
            detect_symmetry=detect_symmetry,
            find_conservation_law=find_conservation_law,
            max_level=max_level,
        )

    @staticmethod
    @lru_cache(maxsize=256)
    def _analyze_network(
        network,
        *,
        detect_symmetry: bool,
        find_conservation_law: bool,
        max_level: int,
    ) -> ProblemAnalysis:
        entities = network.species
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
                species=entities,
                max_level=max_level,
            )
            if find_conservation_law
            else None
        )

        matrix = network.stoichiometric_matrix(species_order=entities)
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
            reaction_incidence_frequency=MappingProxyType(
                reaction_incidence_frequency
            ),
        )


__all__ = ["ProblemAnalysis", "ProblemAnalyzer"]
