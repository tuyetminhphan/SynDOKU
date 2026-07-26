from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
import re
import json
import pandas as pd
from pathlib import Path
from itertools import combinations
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
    Any
)
from syndoku.Benchmark.load_data import from_json
from syndoku.Benchmark.mod_network_control import (
    analyse_reaction_patterns,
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



# =============================================================================
# Output columns
# =============================================================================

OUTPUT_COLUMNS = [
    "Network",
    "Data path",

    # Network information
    "|X|",
    "|R|",
    "dR",
    "dRmax",

    # Reaction-pattern information
    "N_1-1",
    "P_1-1 (%)",
    "N_1-m",
    "P_1-m (%)",
    "N_m-m",
    "P_m-m (%)",

    # Obligatory relations
    "Sym.",
    "Iso.",
    "Olig.",
    "Iso. density (%)",
    "Olig. density (%)",

    # Additional diagnostics
    "Sym. orbits",
    "Iso. groups",
    "Olig. group pairs",
    "IO groups",
    "Connected",
    "Components",
    "All entities used",
    "Unused entities",
    "Identity reactions removed",
    "Duplicate reactions removed",

    # Detailed information retained as JSON strings
    "Symmetry orbit details",
    "IO group details",
    "Participation",
    "Distinct arity counts",
    "Stoichiometric arity counts",
]


# =============================================================================
# General helpers
# =============================================================================

def normalize_path(path: str | Path) -> str:
    """Return an absolute normalized path."""
    return str(Path(path).expanduser().resolve())


def infer_network_name(path: str | Path) -> str:
    """
    Infer a display name from the filename.

    Examples
    --------
    network_21.json -> NOG-21
    network_50.json -> NOG-50
    nog_60.json     -> NOG-60
    """
    stem = Path(path).stem

    digits = "".join(
        character
        for character in stem
        if character.isdigit()
    )

    if digits:
        return f"NOG-{digits}"

    return stem


def normalize_networks(
    data_paths: (
        str
        | Path
        | Sequence[str | Path]
        | Mapping[str, str | Path]
    ),
) -> dict[str, str]:
    """
    Normalize network input.

    Accepted forms
    --------------
    One path:
        "Data/NOG/network_21.json"

    Several paths:
        [
            "Data/NOG/network_21.json",
            "Data/NOG/network_30.json",
        ]

    Explicit names:
        {
            "NOG-21": "Data/NOG/network_21.json",
            "NOG-30": "Data/NOG/network_30.json",
        }
    """
    if isinstance(data_paths, Mapping):
        networks = {
            str(name): normalize_path(path)
            for name, path in data_paths.items()
        }

    elif isinstance(data_paths, (str, Path)):
        path = normalize_path(data_paths)
        networks = {
            infer_network_name(path): path
        }

    else:
        networks = {}

        for path_value in data_paths:
            path = normalize_path(path_value)
            name = infer_network_name(path)

            if name in networks:
                raise ValueError(
                    f"Duplicate network name {name!r}. "
                    "Use a mapping with explicit names."
                )

            networks[name] = path

    if not networks:
        raise ValueError("No network paths were supplied.")

    for name, path in networks.items():
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Network {name!r} does not exist: {path}"
            )

    return networks


def to_json_text(value: Any) -> str:
    """
    Serialize tuples, fractions, frozensets, and custom objects safely.
    """
    return json.dumps(
        value,
        default=str,
        ensure_ascii=False,
        sort_keys=True,
    )


def choose2(n: int) -> int:
    """Return n choose 2."""
    n = int(n)

    if n < 2:
        return 0

    return n * (n - 1) // 2


def relation_density_percent(
    n_relations: int,
    n_entities: int,
) -> float:
    """
    Return the percentage of unordered entity pairs carrying a relation.

    The denominator is the number of possible unordered pairs,
    ``C(n_entities, 2)``. Networks with fewer than two entities have no
    possible pairs and therefore receive density zero.
    """
    possible_pairs = choose2(n_entities)

    if possible_pairs == 0:
        return 0.0

    return 100.0 * int(n_relations) / possible_pairs


# =============================================================================
# JSON example extraction
# =============================================================================

def load_example(
    path: str | Path,
    example_index: int = 0,
) -> dict[str, Any]:
    """
    Read one SynDOKU example from a JSON benchmark file.
    """
    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    examples = data.get("examples", [])

    if not examples:
        raise ValueError(
            f"{path} contains no entries under 'examples'."
        )

    if example_index < 0 or example_index >= len(examples):
        raise IndexError(
            f"example_index={example_index} is invalid for {path}; "
            f"the file contains {len(examples)} example(s)."
        )

    return examples[example_index]


# =============================================================================
# Symmetry-relation analysis
# =============================================================================

def analyze_symmetry_relations(
    symmetry_orbits: Sequence[Any] | None,
) -> dict[str, Any]:
    """
    Analyze nontrivial symmetry orbits.

    Main table count
    ----------------
    pairwise_relations:
        Sum of C(|orbit|, 2).

    For example:
        {A, B}       -> 1 relation
        {A, B, C}    -> 3 relations
        {A, B, C, D} -> 6 relations
    """
    normalized_orbits: list[tuple[str, ...]] = []

    for orbit in symmetry_orbits or ():
        if hasattr(orbit, "letters"):
            members = getattr(orbit, "letters")
        else:
            members = orbit

        normalized = tuple(
            sorted(
                {
                    str(member)
                    for member in members
                }
            )
        )

        if len(normalized) >= 2:
            normalized_orbits.append(normalized)

    normalized_orbits.sort(
        key=lambda orbit: (
            orbit[0],
            len(orbit),
            orbit,
        )
    )

    pairwise_relations = sum(
        choose2(len(orbit))
        for orbit in normalized_orbits
    )

    relation_pairs = [
        pair
        for orbit in normalized_orbits
        for pair in combinations(orbit, 2)
    ]

    return {
        "n_orbits": len(normalized_orbits),
        "pairwise_relations": pairwise_relations,
        "orbits": normalized_orbits,
        "relation_pairs": relation_pairs,
    }


# =============================================================================
# IO-group analysis
# =============================================================================

def normalize_io_group_levels(
    io_group: Any,
) -> list[tuple[int, tuple[str, ...]]]:
    """
    Convert one IOGroup into:

        [
            (level, ("A", "B")),
            (level, ("C",)),
            ...
        ]
    """
    raw_levels = getattr(io_group, "levels", ()) or ()

    normalized: list[tuple[int, tuple[str, ...]]] = []

    for level_entry in raw_levels:
        if len(level_entry) != 2:
            continue

        level, members = level_entry

        normalized_members = tuple(
            sorted(
                {
                    str(member)
                    for member in members
                }
            )
        )

        if not normalized_members:
            continue

        normalized.append(
            (
                int(level),
                normalized_members,
            )
        )

    normalized.sort(
        key=lambda item: (
            item[0],
            item[1],
        )
    )

    return normalized


def analyze_io_groups(
    io_groups: Sequence[Any] | None,
) -> dict[str, Any]:
    """
    Count obligatory isomer and oligomer relations from IOGroups.

    Isomer relations
    -----------------
    Members at the same level have equal formula scale.

    A level containing k species contributes:

        C(k, 2)

    Oligomer relations
    -------------------
    Members in different levels of the same IOGroup have proportional
    formulas. Two levels with sizes p and q contribute:

        p * q

    Every unordered pair of distinct levels is included.
    """
    total_isomer_relations = 0
    total_oligomer_relations = 0

    isomer_level_groups = 0
    oligomer_level_pairs = 0

    isomer_pairs: list[dict[str, Any]] = []
    oligomer_pairs: list[dict[str, Any]] = []
    group_details: list[dict[str, Any]] = []

    for group_index, io_group in enumerate(
        io_groups or (),
        start=1,
    ):
        levels = normalize_io_group_levels(io_group)
        ray = getattr(io_group, "ray", None)

        group_isomer_relations = 0
        group_oligomer_relations = 0

        # -------------------------------------------------------------
        # Same-level isomer relations
        # -------------------------------------------------------------
        for level, members in levels:
            n_members = len(members)
            n_relations = choose2(n_members)

            if n_relations > 0:
                isomer_level_groups += 1
                group_isomer_relations += n_relations
                total_isomer_relations += n_relations

                for left, right in combinations(members, 2):
                    isomer_pairs.append(
                        {
                            "group": group_index,
                            "level": level,
                            "left": left,
                            "right": right,
                        }
                    )

        # -------------------------------------------------------------
        # Cross-level oligomer relations
        # -------------------------------------------------------------
        for left_index in range(len(levels)):
            left_level, left_members = levels[left_index]

            for right_index in range(
                left_index + 1,
                len(levels),
            ):
                right_level, right_members = levels[right_index]

                n_relations = (
                    len(left_members)
                    * len(right_members)
                )

                if n_relations <= 0:
                    continue

                oligomer_level_pairs += 1
                group_oligomer_relations += n_relations
                total_oligomer_relations += n_relations

                for left_member in left_members:
                    for right_member in right_members:
                        oligomer_pairs.append(
                            {
                                "group": group_index,
                                "lower_level": left_level,
                                "higher_level": right_level,
                                "left": left_member,
                                "right": right_member,
                                "scale": (
                                    f"{right_level}/{left_level}"
                                    if left_level != 0
                                    else None
                                ),
                            }
                        )

        group_details.append(
            {
                "group": group_index,
                "ray": str(ray),
                "levels": [
                    {
                        "level": level,
                        "members": list(members),
                    }
                    for level, members in levels
                ],
                "isomer_relations": group_isomer_relations,
                "oligomer_relations": group_oligomer_relations,
            }
        )

    return {
        "n_io_groups": len(tuple(io_groups or ())),
        "isomer_relations": total_isomer_relations,
        "oligomer_relations": total_oligomer_relations,
        "isomer_level_groups": isomer_level_groups,
        "oligomer_level_pairs": oligomer_level_pairs,
        "isomer_pairs": isomer_pairs,
        "oligomer_pairs": oligomer_pairs,
        "group_details": group_details,
    }


# =============================================================================
# Analysis of one network
# =============================================================================

def analyze_network_file(
    *,
    network_name: str,
    data_path: str | Path,
    example_index: int = 0,
    max_io_level: int = 12,
) -> dict[str, Any]:
    """
    Analyze one SynDOKU JSON network and return one CSV row.
    """
    data_path = normalize_path(data_path)

    # -----------------------------------------------------------------
    # Read raw example for reactions and declared ground-truth entities
    # -----------------------------------------------------------------
    example = load_example(
        data_path,
        example_index=example_index,
    )

    reactions = example.get("reactions", [])
    ground_truth = example.get("ground_truth", {}) or {}

    declared_entities = (
        ground_truth.keys()
        if isinstance(ground_truth, Mapping)
        else None
    )

    # -----------------------------------------------------------------
    # Basic topology/density metrics
    # -----------------------------------------------------------------
    network_metrics = analyze_abstract_network(
        reactions,
        declared_entities=declared_entities,
    )

    network_data = network_metrics.to_dict()

    # -----------------------------------------------------------------
    # Reaction patterns
    # -----------------------------------------------------------------
    pattern_data = analyse_reaction_patterns(
        example,
    )

    pattern_counts = pattern_data.get("counts", {})
    pattern_fractions = pattern_data.get("fractions", {})

    n_one_to_one = int(
        pattern_counts.get("one_to_one", 0)
    )
    n_one_to_many = int(
        pattern_counts.get("one_to_many", 0)
    )
    n_many_to_many = int(
        pattern_counts.get("many_to_many", 0)
    )

    p_one_to_one = 100.0 * float(
        pattern_fractions.get("one_to_one", 0.0)
    )
    p_one_to_many = 100.0 * float(
        pattern_fractions.get("one_to_many", 0.0)
    )
    p_many_to_many = 100.0 * float(
        pattern_fractions.get("many_to_many", 0.0)
    )

    # -----------------------------------------------------------------
    # Build Problem for symmetry and conservation-law information
    # -----------------------------------------------------------------
    problem, _ = from_json(
        path=data_path,
        detect_symmetry=True,
        build_mass_poset=True,
        reaction_pattern_order="ascending",
    )

    symmetry_data = analyze_symmetry_relations(
        problem.symmetry_orbits
    )

    # Use cached conservation law when from_json already built it;
    # otherwise calculate it lazily.
    conservation_law = getattr(
        problem,
        "conservation_law",
        None,
    )

    if conservation_law is None:
        if not hasattr(problem, "get_conservation_law"):
            raise AttributeError(
                "The loaded Problem has no conservation_law and does not "
                "provide get_conservation_law()."
            )

        conservation_law = problem.get_conservation_law(
            max_level=max_io_level,
        )

    io_groups = getattr(
        conservation_law,
        "io_groups",
        (),
    ) or ()

    io_data = analyze_io_groups(io_groups)
    n_entities = int(network_data["n_entities"])
    n_isomer_relations = int(
        io_data["isomer_relations"]
    )
    n_oligomer_relations = int(
        io_data["oligomer_relations"]
    )

    # -----------------------------------------------------------------
    # Compose CSV row
    # -----------------------------------------------------------------
    return {
        "Network": network_name,
        "Data path": data_path,

        "|X|": n_entities,
        "|R|": int(network_data["n_reactions"]),
        "dR": float(network_data["dR"]),
        "dRmax": int(network_data["dRmax"]),

        "N_1-1": n_one_to_one,
        "P_1-1 (%)": p_one_to_one,
        "N_1-m": n_one_to_many,
        "P_1-m (%)": p_one_to_many,
        "N_m-m": n_many_to_many,
        "P_m-m (%)": p_many_to_many,

        "Sym.": int(
            symmetry_data["pairwise_relations"]
        ),
        "Iso.": n_isomer_relations,
        "Olig.": n_oligomer_relations,
        "Iso. density (%)": relation_density_percent(
            n_isomer_relations,
            n_entities,
        ),
        "Olig. density (%)": relation_density_percent(
            n_oligomer_relations,
            n_entities,
        ),

        "Sym. orbits": int(
            symmetry_data["n_orbits"]
        ),
        "Iso. groups": int(
            io_data["isomer_level_groups"]
        ),
        "Olig. group pairs": int(
            io_data["oligomer_level_pairs"]
        ),
        "IO groups": int(
            io_data["n_io_groups"]
        ),

        "Connected": bool(
            network_data["connected"]
        ),
        "Components": int(
            network_data["n_components"]
        ),
        "All entities used": bool(
            network_data["all_entities_used"]
        ),
        "Unused entities": to_json_text(
            network_data["unused_entities"]
        ),

        "Identity reactions removed": int(
            network_data.get(
                "identity_reactions_removed",
                0,
            )
        ),
        "Duplicate reactions removed": int(
            network_data.get(
                "duplicate_reactions_removed",
                0,
            )
        ),

        "Symmetry orbit details": to_json_text(
            symmetry_data["orbits"]
        ),
        "IO group details": to_json_text(
            io_data["group_details"]
        ),
        "Participation": to_json_text(
            network_data["participation"]
        ),
        "Distinct arity counts": to_json_text(
            pattern_data.get(
                "distinct_arity_counts",
                {},
            )
        ),
        "Stoichiometric arity counts": to_json_text(
            pattern_data.get(
                "stoichiometric_arity_counts",
                {},
            )
        ),
    }


# =============================================================================
# Analyze multiple networks and save CSV
# =============================================================================

def analyze_networks_to_csv(
    *,
    data_paths: (
        str
        | Path
        | Sequence[str | Path]
        | Mapping[str, str | Path]
    ),
    output_csv: str | Path,
    example_index: int = 0,
    max_io_level: int = 12,
    decimal_places: int = 3,
    append: bool = False,
) -> pd.DataFrame:
    """
    Analyze one or more network files and save the table to CSV.

    Parameters
    ----------
    data_paths:
        One JSON file, a sequence of JSON files, or a mapping
        network-name -> JSON file.

    output_csv:
        Destination CSV file.

    example_index:
        Which example to read from each JSON file.

    max_io_level:
        Maximum conservation-law IO level.

    decimal_places:
        Rounding precision for dR, reaction percentages, and obligatory
        relation densities.

    append:
        If True and output_csv already exists:
          - preserve rows for networks not currently analyzed;
          - replace existing rows having the same Network name;
          - save the updated combined table.
    """
    networks = normalize_networks(data_paths)

    new_rows: list[dict[str, Any]] = []

    for index, (
        network_name,
        data_path,
    ) in enumerate(
        networks.items(),
        start=1,
    ):
        print(
            f"[{index}/{len(networks)}] "
            f"Analyzing {network_name}: {data_path}"
        )

        row = analyze_network_file(
            network_name=network_name,
            data_path=data_path,
            example_index=example_index,
            max_io_level=max_io_level,
        )

        new_rows.append(row)

        print(
            "    "
            f"|X|={row['|X|']}, "
            f"|R|={row['|R|']}, "
            f"dR={row['dR']:.3f}, "
            f"dRmax={row['dRmax']}, "
            f"patterns=({row['N_1-1']}, "
            f"{row['N_1-m']}, "
            f"{row['N_m-m']}), "
            f"Sym={row['Sym.']}, "
            f"Iso={row['Iso.']} "
            f"({row['Iso. density (%)']:.3f}%), "
            f"Olig={row['Olig.']} "
            f"({row['Olig. density (%)']:.3f}%)"
        )

    new_df = pd.DataFrame(
        new_rows,
        columns=OUTPUT_COLUMNS,
    )

    numeric_to_round = [
        "dR",
        "P_1-1 (%)",
        "P_1-m (%)",
        "P_m-m (%)",
        "Iso. density (%)",
        "Olig. density (%)",
    ]

    new_df[numeric_to_round] = new_df[
        numeric_to_round
    ].round(decimal_places)

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if append and output_csv.exists():
        old_df = pd.read_csv(output_csv)

        for column in OUTPUT_COLUMNS:
            if column not in old_df.columns:
                old_df[column] = ""

        # Replace old entries for networks analyzed in this call.
        old_df = old_df.loc[
            ~old_df["Network"].astype(str).isin(
                new_df["Network"].astype(str)
            )
        ].copy()

        result_df = pd.concat(
            [
                old_df[OUTPUT_COLUMNS],
                new_df,
            ],
            ignore_index=True,
        )

    else:
        result_df = new_df

    # Preserve the order supplied in data_paths for new rows.
    supplied_order = {
        name: index
        for index, name in enumerate(networks)
    }

    result_df["_new_order"] = (
        result_df["Network"]
        .map(supplied_order)
        .fillna(len(supplied_order) + 1)
    )

    result_df = (
        result_df
        .sort_values(
            "_new_order",
            kind="stable",
        )
        .drop(columns="_new_order")
        .reset_index(drop=True)
    )

    result_df.to_csv(
        output_csv,
        index=False,
    )

    print(
        f"\nSaved network analysis to:\n{output_csv}"
    )

    return result_df
