"""Build ordering constraints for backtracking symmetry pruning."""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import networkx as nx

from ..chem.reaction import ReactionNetwork
from .detection import independent_symmetry_blocks, reaction_multiset_signature


def _lex_leader_constraints(
    network: ReactionNetwork,
    domains: Mapping[str, Sequence[str]],
) -> tuple[tuple[frozenset[str], ...], tuple[tuple[str, str], ...]]:
    """
    Choose independent swap blocks or exact ordering pairs for a complete solve.

    :param network: Network whose symmetries can be used.
    :param domains: Initial candidate IDs for each entity.
    :return: Independent blocks for per-orbit pruning and ordering pairs for
        coupled symmetries. At most one collection is nonempty.

    **Example**

    .. code-block:: pycon

        >>> network = ReactionNetwork.from_str(["A>>C", "B>>D", "C+D>>A+B"])
        >>> domains = dict.fromkeys(network.entities, ("m1", "m2", "m3", "m4"))
        >>> _lex_leader_constraints(network, domains)
        ((), (('A', 'B'),))
    """
    graph, candidate_orbits = _prepare_symmetry_graph(network, domains)
    if not candidate_orbits:
        return (), ()

    swap_blocks = independent_symmetry_blocks(network.text(), candidate_orbits)
    if swap_blocks == candidate_orbits:
        return swap_blocks, ()

    return (), _stabilizer_order_pairs(graph, network.entities, candidate_orbits)


def _prepare_symmetry_graph(
    network: ReactionNetwork,
    domains: Mapping[str, Sequence[str]],
) -> tuple[nx.DiGraph, tuple[frozenset[str], ...]]:
    """
    Prepare the reaction graph and SynKit's candidate orbit partition.

    :param network: Network to represent.
    :param domains: Initial candidate IDs for each entity.
    :return: Directed stoichiometric graph and its non-singleton entities
        color classes. A class can contain several true automorphism orbits.

    **Example**

    .. code-block:: pycon

        >>> network = ReactionNetwork.from_str(["A>>B", "B>>C", "C>>A"])
        >>> domains = dict.fromkeys(network.entities, ("m1", "m2", "m3"))
        >>> graph, groups = _prepare_symmetry_graph(network, domains)
        >>> [sorted(group) for group in groups]
        [['A', 'B', 'C']]
    """
    from synkit.CRN.Symmetry import SymmetryConfig, WLCanonicalizer

    graph = nx.DiGraph()
    entities = set(network.entities)
    for entity_label in network.entities:
        graph.add_node(entity_label, color=("entity", tuple(sorted(set(domains[entity_label])))))
    for node, ((lhs, rhs), multiplicity) in enumerate(
        reaction_multiset_signature(network).items()
    ):
        graph.add_node(node, color=("reaction", multiplicity))
        graph.add_edges_from((label, node, {"stoich": coeff}) for label, coeff in lhs)
        graph.add_edges_from((node, label, {"stoich": coeff}) for label, coeff in rhs)

    config = SymmetryConfig(
        require_kind=False,
        species_identity_keys=(),
        rule_identity_keys=(),
        generic_node_attr_keys=("color",),
        edge_attr_keys=("stoich",),
    )
    refinement = WLCanonicalizer(graph, config=config, estimate_automorphisms=False)
    groups = (frozenset(entities.intersection(cell)) for cell in refinement.orbits())
    return graph, tuple(sorted((group for group in groups if len(group) > 1), key=min))


def _stabilizer_order_pairs(
    graph: nx.DiGraph,
    entities: Sequence[str],
    candidate_orbits: Iterable[Iterable[str]],
) -> tuple[tuple[str, str], ...]:
    """
    Derive lex-leader inequalities for an injective entity assignment.

    At each entity, find which later entities can replace it under an
    automorphism fixing the earlier entities. Requiring its value to be
    smaller than each such replacement makes the assignment lexicographically
    minimal in its orbit. Each test checks the entire reaction graph, so it
    can account for entities that must move together.

    :param graph: Directed reaction graph with domain and stoichiometry labels.
    :param entities: Entity labels in lex-leader order.
    :param candidate_orbits: Color classes limiting which mappings to test.
    :return: Entities pairs whose assigned values must be strictly increasing.

    **Example**

    .. code-block:: pycon

        >>> network = ReactionNetwork.from_str(["A>>C", "B>>D", "C+D>>A+B"])
        >>> domains = dict.fromkeys(network.entities, ("m1", "m2", "m3", "m4"))
        >>> graph, groups = _prepare_symmetry_graph(network, domains)
        >>> _stabilizer_order_pairs(graph, network.entities, groups)
        (('A', 'B'),)
    """
    orbit_by_entity = {}
    for orbit in candidate_orbits:
        members = tuple(sorted(orbit))
        orbit_by_entity.update(dict.fromkeys(members, members))

    source = graph.copy()
    target = graph.copy()
    node_match = nx.algorithms.isomorphism.categorical_node_match(
        ("color", "fixed"), (None, None)
    )
    edge_match = nx.algorithms.isomorphism.categorical_edge_match("stoich", None)
    positions = {entity_label: index for index, entity_label in enumerate(entities)}
    pairs = []
    for index, first in enumerate(entities):
        source.nodes[first]["fixed"] = first
        for second in orbit_by_entity.get(first, ()):
            if positions[second] <= index:
                continue
            target.nodes[second]["fixed"] = first
            matcher = nx.algorithms.isomorphism.DiGraphMatcher(
                source, target, node_match=node_match, edge_match=edge_match
            )
            if matcher.is_isomorphic():
                pairs.append((first, second))
            del target.nodes[second]["fixed"]
        target.nodes[first]["fixed"] = first
    return tuple(pairs)
