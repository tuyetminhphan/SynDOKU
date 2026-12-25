"""Network orbits and independent entities swaps.

Use ``detect_symmetry_orbits`` to report which entities an automorphism can
move between. Use ``independent_symmetry_blocks`` before pruning that treats
those entities as freely interchangeable. Coupled lex-leader constraints
are derived in ``lex_leader.py``.
"""

from __future__ import annotations

import logging
from collections import Counter
from itertools import combinations
from typing import Iterable, Optional

import networkx as nx

from ..chem.reaction import Reaction, ReactionTerm

logger = logging.getLogger(__name__)

ReactionSignature = Counter[
    tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]]
]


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
    """
    Report nontrivial automorphism orbits of the abstract network.

    An orbit can contain entities whose exchange requires moving entities in
    another orbit. Use :func:`independent_symmetry_blocks` to check which
    exchanges can be used independently.

    :param reaction_strings: Abstract reactions written with ``>>`` separators.
    :param entities: Abstract entity labels.
    :param include_rule: Whether reaction rule labels are considered when matching.
    :param node_attr_keys: Node attributes to compare when detecting graph symmetry.
    :param edge_attr_keys: Edge attributes to compare when detecting graph symmetry.
    :param integer_ids: Whether to use integers as graph node identifiers.
    :param include_stoich: Whether to include stoichiometric coefficients in symmetry
        matching.
    :param max_depth: Optional depth limit for the symmetry search.
    :param timeout_sec: Wall-clock limit in seconds, or ``None`` to disable the limit.
    :return: Nontrivial sets of entities related by network automorphisms.

    **Example**

    .. code-block:: pycon

        >>> reactions = ["A>>C", "B>>D", "C+D>>A+B"]
        >>> orbits = detect_symmetry_orbits(reactions, entities="ABCD")
        >>> [sorted(orbit) for orbit in orbits]
        [['A', 'B'], ['C', 'D']]
    """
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


def reaction_multiset_signature(
    reactions: Iterable[Reaction],
    *,
    swap: Optional[tuple[str, str]] = None,
) -> ReactionSignature:
    """
    Return a direction- and stoichiometry-aware network signature.

    :param reactions: Reactions to process.
    :param swap: Optional pair of abstract labels to exchange before computing the
        signature.
    :return: A direction- and stoichiometry-aware network signature.

    **Example**

    .. code-block:: python

        from syndoku.chem.reaction import Reaction
        signature = reaction_multiset_signature([Reaction.parse("A+B>>C")], swap=("A", "B"))
    """
    relabel = dict(zip(swap, reversed(swap))) if swap is not None else {}

    def side_signature(side: Iterable[ReactionTerm]) -> tuple[tuple[str, int], ...]:
        """Return coefficient totals in entity order after relabeling."""
        counts: Counter[str] = Counter()
        for term in side:
            entity_label = str(term.entity_label)
            counts[relabel.get(entity_label, entity_label)] += int(term.coeff)
        return tuple(sorted(counts.items()))

    return Counter(
        (side_signature(reaction.lhs), side_signature(reaction.rhs))
        for reaction in reactions
    )


def independent_symmetry_blocks(
    reaction_strings: Iterable[str],
    group_orbits: Iterable[Iterable[str]],
) -> tuple[frozenset[str], ...]:
    """
    Return maximal blocks whose pairwise swaps preserve the network.

    :param reaction_strings: Abstract reactions written with ``>>`` separators.
    :param group_orbits: Candidate groups of entities to test for pure swaps.
    :return: Maximal blocks whose pairwise swaps preserve the network.

    **Example**

    .. code-block:: pycon

        >>> from syndoku.symmetry.detection import independent_symmetry_blocks
        >>> blocks = independent_symmetry_blocks(["A+B>>C"], [("A", "B")])
        >>> tuple(sorted(block) for block in blocks)
        (['A', 'B'],)
    """
    reactions = tuple(Reaction.parse(str(text)) for text in reaction_strings)
    baseline = reaction_multiset_signature(reactions)
    blocks: set[frozenset[str]] = set()

    for raw_orbit in group_orbits:
        members = tuple(sorted(set(str(entity) for entity in raw_orbit)))
        if len(members) < 2:
            continue

        swap_graph = nx.Graph()
        swap_graph.add_nodes_from(members)
        swap_graph.add_edges_from(
            pair
            for pair in combinations(members, 2)
            if reaction_multiset_signature(reactions, swap=pair) == baseline
        )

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


__all__ = [
    "detect_symmetry_orbits",
    "independent_symmetry_blocks",
    "reaction_multiset_signature",
]
