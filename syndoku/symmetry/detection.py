"""Detection of reaction-network automorphism orbits."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Iterable, Optional

import networkx as nx

from ..chem.reaction import Reaction

logger = logging.getLogger(__name__)

ReactionSignature = Counter[
    tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]]
]


def reaction_multiset_signature(
    reactions: Iterable[Reaction],
    *,
    swap: Optional[tuple[str, str]] = None,
) -> ReactionSignature:
    """Return a direction- and stoichiometry-aware network signature."""
    first, second = swap or ("", "")

    def mapped(entity: str) -> str:
        if swap is None:
            return entity
        if entity == first:
            return second
        if entity == second:
            return first
        return entity

    def side_signature(side: Iterable[Any]) -> tuple[tuple[str, int], ...]:
        counts: Counter[str] = Counter()
        for term in side:
            counts[mapped(str(term.letter))] += int(term.coeff)
        return tuple(sorted(counts.items()))

    return Counter(
        (side_signature(reaction.lhs), side_signature(reaction.rhs))
        for reaction in reactions
    )


def independent_symmetry_blocks(
    reaction_strings: Iterable[str],
    group_orbits: Iterable[Iterable[str]],
) -> tuple[frozenset[str], ...]:
    """Return maximal blocks whose pairwise swaps preserve the network."""
    reactions = tuple(Reaction.parse(str(text)) for text in reaction_strings)
    baseline = reaction_multiset_signature(reactions)
    blocks: set[frozenset[str]] = set()

    for raw_orbit in group_orbits:
        members = tuple(sorted(set(str(entity) for entity in raw_orbit)))
        if len(members) < 2:
            continue

        swap_graph = nx.Graph()
        swap_graph.add_nodes_from(members)
        for index, first in enumerate(members):
            for second in members[index + 1 :]:
                if (
                    reaction_multiset_signature(
                        reactions,
                        swap=(first, second),
                    )
                    == baseline
                ):
                    swap_graph.add_edge(first, second)

        for component in nx.connected_components(swap_graph):
            if len(component) >= 2:
                blocks.add(frozenset(component))

    return tuple(
        sorted(
            blocks,
            key=lambda block: (
                tuple(sorted(block))[0],
                len(block),
                tuple(sorted(block)),
            ),
        )
    )


def detect_symmetry_orbits(
    reaction_strings: Iterable[str],
    *,
    entities: Iterable[str],
    include_rule: bool = False,
    node_attr_keys: tuple[str, ...] = ("kind",),
    edge_attr_keys: Iterable[str] = ("role", "stoich"),
    integer_ids: bool = False,
    include_stoich: bool = True,
    max_depth: Optional[int] = None,
    timeout_sec: Optional[float] = None,
) -> tuple[frozenset[str], ...]:
    """Detect non-trivial automorphism-group orbits of abstract entities."""
    reaction_strings = tuple(str(reaction) for reaction in reaction_strings)
    entity_set = set(str(entity) for entity in entities)

    try:
        try:
            from synkit.CRN.Structure import SynCRN
            from synkit.CRN.Symmetry import CRNCanonicalizer

            network = SynCRN.from_reaction_strings(list(reaction_strings))
            canonicalizer = CRNCanonicalizer(
                network,
                include_rule=include_rule,
                include_stoich=include_stoich,
            )
            raw_orbits = canonicalizer.orbits(timeout_sec=timeout_sec)
            node_to_entity = {
                node: str(attributes.get("label"))
                for node, attributes in canonicalizer.G.nodes(data=True)
                if attributes.get("kind") == "species"
                and str(attributes.get("label")) in entity_set
            }

        except (ImportError, ModuleNotFoundError):
            from synkit.CRN.Hypergraph.conversion import rxns_to_hypergraph
            from synkit.CRN.Topo.canon import CRNCanonicalizer

            hypergraph = rxns_to_hypergraph(
                reaction_strings,
                parse_rule_from_suffix=False,
            )
            canonicalizer = CRNCanonicalizer(
                hypergraph,
                include_rule=include_rule,
                node_attr_keys=node_attr_keys,
                edge_attr_keys=edge_attr_keys,
                integer_ids=integer_ids,
                include_stoich=include_stoich,
            )
            information = canonicalizer.summary(
                max_depth=max_depth,
                timeout_sec=timeout_sec,
            )
            raw_orbits = information.get("orbits", []) or []
            node_to_entity = {entity: entity for entity in entity_set}

    except Exception as exc:
        logger.warning("Symmetry detection failed; returning no orbits: %r", exc)
        return tuple()

    group_orbits: set[frozenset[str]] = set()
    for orbit in raw_orbits:
        try:
            orbit_entities = {
                node_to_entity.get(node, str(node))
                for node in orbit
                if node_to_entity.get(node, str(node)) in entity_set
            }
        except Exception:
            continue

        if len(orbit_entities) >= 2:
            group_orbits.add(frozenset(orbit_entities))

    return tuple(
        sorted(
            group_orbits,
            key=lambda orbit: (
                tuple(sorted(orbit))[0],
                len(orbit),
                tuple(sorted(orbit)),
            ),
        )
    )


def detect_pure_swap_orbits(
    reaction_strings: Iterable[str],
    *,
    entities: Iterable[str],
    include_rule: bool = False,
    node_attr_keys: tuple[str, ...] = ("kind",),
    edge_attr_keys: Iterable[str] = ("role", "stoich"),
    integer_ids: bool = False,
    include_stoich: bool = True,
    max_depth: Optional[int] = None,
    timeout_sec: Optional[float] = None,
) -> tuple[frozenset[str], ...]:
    """Detect solver-safe blocks formed by independently valid swaps."""
    strings = tuple(str(reaction) for reaction in reaction_strings)
    group_orbits = detect_symmetry_orbits(
        strings,
        entities=entities,
        include_rule=include_rule,
        node_attr_keys=node_attr_keys,
        edge_attr_keys=edge_attr_keys,
        integer_ids=integer_ids,
        include_stoich=include_stoich,
        max_depth=max_depth,
        timeout_sec=timeout_sec,
    )
    return independent_symmetry_blocks(strings, group_orbits)


__all__ = [
    "detect_pure_swap_orbits",
    "detect_symmetry_orbits",
    "independent_symmetry_blocks",
    "reaction_multiset_signature",
]
