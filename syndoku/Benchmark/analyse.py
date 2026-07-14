from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
import re
from typing import (
    Counter as CounterType,
    DefaultDict,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)


_TERM_PATTERN = re.compile(r"^(?:(\d+))?([A-Za-z][A-Za-z0-9_]*)$")

StoichiometricSide = Tuple[Tuple[str, int], ...]
NormalizedReaction = Tuple[StoichiometricSide, StoichiometricSide]


@dataclass(frozen=True)
class NetworkMetrics:
    """
    Structural statistics for an abstract reaction network.

    Reaction participation is counted once per entity per reaction. Therefore,
    a reaction such as ``2A+B>>A+C`` contributes one participation to each of
    ``A``, ``B``, and ``C``.

    :param n_entities: Number of entities in the network.
    :type n_entities: int
    :param n_reactions: Number of unique non-identity reactions.
    :type n_reactions: int
    :param dR: Average number of reactions involving an entity.
    :type dR: float
    :param dRmax: Maximum number of reactions involving one entity.
    :type dRmax: int
    :param participation: Reaction-participation count by entity.
    :type participation: Dict[str, int]
    :param connected: Whether the molecule-reaction incidence network is
        connected.
    :type connected: bool
    :param n_components: Number of connected entity components.
    :type n_components: int
    :param components: Connected components represented by entity names.
    :type components: Tuple[Tuple[str, ...], ...]
    :param all_entities_used: Whether every declared entity occurs in at least
        one retained reaction.
    :type all_entities_used: bool
    :param unused_entities: Declared entities that occur in no retained
        reaction.
    :type unused_entities: Tuple[str, ...]
    :param input_reaction_count: Number of reactions before cleaning.
    :type input_reaction_count: int
    :param identity_reactions_removed: Number of identity reactions removed.
    :type identity_reactions_removed: int
    :param duplicate_reactions_removed: Number of duplicate reactions removed.
    :type duplicate_reactions_removed: int
    """

    n_entities: int
    n_reactions: int

    dR: float
    dRmax: int
    participation: Dict[str, int]

    connected: bool
    n_components: int
    components: Tuple[Tuple[str, ...], ...]

    all_entities_used: bool
    unused_entities: Tuple[str, ...]

    input_reaction_count: int
    identity_reactions_removed: int
    duplicate_reactions_removed: int

    def to_dict(self) -> Dict[str, object]:
        """
        Convert the metrics to a JSON-compatible dictionary.

        :return: Metrics dictionary.
        :rtype: Dict[str, object]
        """
        return asdict(self)


def _parse_abstract_side(side: str) -> CounterType[str]:
    """
    Parse one abstract reaction side into stoichiometric coefficients.

    The parser supports terms such as:

    - ``A``
    - ``2A``
    - ``A+B``
    - ``2AA+B``

    Repeated terms and explicit coefficients are combined, so ``A+A`` and
    ``2A`` have the same normalized representation.

    :param side: Abstract reaction side.
    :type side: str
    :return: Stoichiometric coefficient by entity.
    :rtype: Counter[str]
    :raises ValueError: If a reaction term cannot be parsed.
    """
    counts: CounterType[str] = Counter()

    for raw_term in str(side).split("+"):
        term = raw_term.strip()

        if not term:
            continue

        match = _TERM_PATTERN.fullmatch(term)

        if match is None:
            raise ValueError(
                f"Cannot parse abstract reaction term {term!r} "
                f"from side {side!r}"
            )

        coefficient_text, entity = match.groups()
        coefficient = int(coefficient_text) if coefficient_text else 1

        if coefficient <= 0:
            raise ValueError(
                f"Stoichiometric coefficient must be positive: {term!r}"
            )

        counts[str(entity)] += coefficient

    return counts


def _normalize_side(side: str) -> StoichiometricSide:
    """
    Normalize one abstract reaction side.

    Entity order is ignored, but stoichiometric coefficients are retained.

    :param side: Abstract reaction side.
    :type side: str
    :return: Sorted ``(entity, coefficient)`` tuples.
    :rtype: StoichiometricSide
    """
    counts = _parse_abstract_side(side)

    return tuple(
        sorted(
            (str(entity), int(coefficient))
            for entity, coefficient in counts.items()
            if int(coefficient) > 0
        )
    )


def normalize_abstract_reaction(reaction: str) -> NormalizedReaction:
    """
    Normalize an abstract reaction.

    For example, the following reactions obtain the same normalized key:

    - ``A+B>>C+D``
    - ``B+A>>D+C``

    Direction is retained, so ``A+B>>C+D`` and ``C+D>>A+B`` are considered
    different reactions.

    :param reaction: Abstract reaction string using ``">>"``.
    :type reaction: str
    :return: Normalized left and right sides.
    :rtype: NormalizedReaction
    :raises ValueError: If the reaction does not contain ``">>"``.
    """
    text = str(reaction).strip()

    if ">>" not in text:
        raise ValueError(
            f"Not an abstract reaction; missing '>>': {reaction!r}"
        )

    left, right = text.split(">>", 1)

    return _normalize_side(left), _normalize_side(right)


def _reaction_entities(
    reaction: NormalizedReaction,
) -> Set[str]:
    """
    Return all entities involved in one normalized reaction.

    An entity is returned only once even when it has a coefficient greater
    than one or occurs on both sides.

    :param reaction: Normalized reaction.
    :type reaction: NormalizedReaction
    :return: Involved entity set.
    :rtype: Set[str]
    """
    left, right = reaction

    return (
        {entity for entity, _ in left}
        | {entity for entity, _ in right}
    )


def clean_abstract_reactions(
    reactions: Iterable[str],
) -> Tuple[
    List[NormalizedReaction],
    int,
    int,
    int,
]:
    """
    Normalize and clean abstract reactions.

    This function:

    1. Ignores molecule ordering within each side.
    2. Combines repeated terms and coefficients.
    3. Removes identity reactions.
    4. Removes duplicated directed reactions.

    :param reactions: Abstract reaction strings.
    :type reactions: Iterable[str]
    :return: Tuple containing:

        - retained normalized reactions;
        - original reaction count;
        - number of removed identity reactions;
        - number of removed duplicate reactions.

    :rtype: Tuple[List[NormalizedReaction], int, int, int]
    """
    reaction_list = [str(reaction) for reaction in reactions]

    retained: List[NormalizedReaction] = []
    seen: Set[NormalizedReaction] = set()

    identity_removed = 0
    duplicate_removed = 0

    for reaction_text in reaction_list:
        normalized = normalize_abstract_reaction(reaction_text)
        left, right = normalized

        # A+B>>B+A, A+A>>2A, etc.
        if left == right:
            identity_removed += 1
            continue

        if normalized in seen:
            duplicate_removed += 1
            continue

        seen.add(normalized)
        retained.append(normalized)

    return (
        retained,
        len(reaction_list),
        identity_removed,
        duplicate_removed,
    )


def _entity_components(
    entities: Set[str],
    reactions: Sequence[NormalizedReaction],
) -> Tuple[Tuple[str, ...], ...]:
    """
    Compute connected components of the reaction hypergraph.

    Two entities are connected when one can move between them through a
    sequence alternating between entities and reactions. This is equivalent
    to connectivity of the bipartite molecule-reaction incidence graph.

    Declared entities that occur in no reaction form singleton components.

    :param entities: All entities that should be included.
    :type entities: Set[str]
    :param reactions: Unique non-identity reactions.
    :type reactions: Sequence[NormalizedReaction]
    :return: Connected entity components.
    :rtype: Tuple[Tuple[str, ...], ...]
    """
    reaction_entities: List[Set[str]] = [
        _reaction_entities(reaction)
        for reaction in reactions
    ]

    entity_to_reactions: DefaultDict[str, Set[int]] = defaultdict(set)

    for reaction_index, involved in enumerate(reaction_entities):
        for entity in involved:
            entity_to_reactions[entity].add(reaction_index)

    unvisited = set(entities)
    components: List[Tuple[str, ...]] = []

    while unvisited:
        start = min(unvisited)
        queue = deque([start])
        component: Set[str] = set()

        while queue:
            entity = queue.popleft()

            if entity in component:
                continue

            component.add(entity)
            unvisited.discard(entity)

            for reaction_index in entity_to_reactions.get(entity, set()):
                for neighbor in reaction_entities[reaction_index]:
                    if neighbor not in component:
                        queue.append(neighbor)

        components.append(tuple(sorted(component)))

    return tuple(
        sorted(
            components,
            key=lambda component: (
                component[0] if component else "",
                len(component),
                component,
            ),
        )
    )


def analyze_abstract_network(
    reactions: Iterable[str],
    *,
    declared_entities: Optional[Iterable[str]] = None,
) -> NetworkMetrics:
    """
    Calculate reaction density and connectivity.

    The reaction density is defined as:

    .. math::

        d_R =
        \\frac{1}{|M|}
        \\sum_{m \\in M} \\deg_R(m),

    where ``deg_R(m)`` is the number of unique non-identity reactions involving
    entity ``m``.

    The maximum participation is:

    .. math::

        d_R^{\\max}
        =
        \\max_{m \\in M} \\deg_R(m).

    Each entity contributes at most once per reaction. Thus, ``2A+B>>A+C``
    contributes one participation each to ``A``, ``B``, and ``C``.

    Reactions are normalized before analysis, meaning:

    - ``A+B>>C+D`` and ``B+A>>D+C`` count as one reaction;
    - ``A+B>>A+B`` is removed;
    - ``A+A>>B`` and ``2A>>B`` count as one reaction.

    :param reactions: Abstract reaction strings.
    :type reactions: Iterable[str]
    :param declared_entities: Optional complete entity collection. Use this when
        isolated or unused entities should influence density and connectivity.
        If omitted, entities are inferred from retained reactions.
    :type declared_entities: Optional[Iterable[str]]
    :return: Network metrics.
    :rtype: NetworkMetrics
    """
    (
        normalized_reactions,
        input_count,
        identity_removed,
        duplicate_removed,
    ) = clean_abstract_reactions(reactions)

    participating_entities: Set[str] = set()

    for reaction in normalized_reactions:
        participating_entities.update(_reaction_entities(reaction))

    if declared_entities is None:
        entities = set(participating_entities)
    else:
        entities = {
            str(entity)
            for entity in declared_entities
        }
        entities.update(participating_entities)

    participation: Dict[str, int] = {
        entity: 0
        for entity in sorted(entities)
    }

    for reaction in normalized_reactions:
        for entity in _reaction_entities(reaction):
            participation[entity] += 1

    n_entities = len(entities)

    if n_entities:
        dR = sum(participation.values()) / n_entities
        dRmax = max(participation.values(), default=0)
    else:
        dR = 0.0
        dRmax = 0

    unused_entities = tuple(
        entity
        for entity in sorted(entities)
        if participation[entity] == 0
    )

    components = _entity_components(
        entities,
        normalized_reactions,
    )

    # An empty network is not considered connected.
    connected = bool(entities) and len(components) == 1

    return NetworkMetrics(
        n_entities=n_entities,
        n_reactions=len(normalized_reactions),
        dR=float(dR),
        dRmax=int(dRmax),
        participation=participation,
        connected=connected,
        n_components=len(components),
        components=components,
        all_entities_used=not unused_entities,
        unused_entities=unused_entities,
        input_reaction_count=input_count,
        identity_reactions_removed=identity_removed,
        duplicate_reactions_removed=duplicate_removed,
    )