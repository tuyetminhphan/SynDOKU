"""Controlled reaction-network generation and extension with MØD.

The module uses MØD to generate a candidate derivation graph. It can return
either the complete cleaned expansion, an exact-size connected subnetwork, or
both results from the same expansion.

It intentionally imports ``mod`` lazily, so the file can be imported and its
selection/export helpers can be tested outside a MØD environment.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
import random
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence
from syndoku.benchmarks.make_abs import (
    AbstractedNetwork,
    _canonicalize_molecule,
    abstract_reactions,
    problem_example,
    process_reactions,
)
from syndoku.chem.conservation_law import ConservationLawFinder
from syndoku.chem.reaction import Reaction, ReactionTerm, ReactionNetwork
from syndoku.benchmarks.reaction_patterns import REACTION_PATTERN_ORDER
from syndoku.symmetry.detection import (
    detect_symmetry_orbits,
    independent_symmetry_blocks,
)


class NetworkTargetError(RuntimeError):
    """Exception raised when an exact network-size target cannot be realized.

    The exception is raised after candidate expansion and repeated connected
    subnetwork-selection attempts fail to satisfy the requested molecule and/or
    reaction counts.
    """


# ---------------------------------------------------------------------------
# Concrete network representation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConcreteReaction:
    """Represent one directed concrete reaction.

    Repeated entries in :attr:`lhs` and :attr:`rhs` preserve stoichiometric
    multiplicity.

    :param lhs: Canonical reactant molecule strings.
    :type lhs: tuple[str, ...]
    :param rhs: Canonical product molecule strings.
    :type rhs: tuple[str, ...]
    :param rule_ids: Identifiers of MØD rules associated with the derivation.
    :type rule_ids: tuple[str, ...]
    :param dg_edge_id: Optional MØD derivation-graph hyperedge identifier.
    :type dg_edge_id: Optional[int]
    """

    lhs: tuple[str, ...]
    rhs: tuple[str, ...]
    rule_ids: tuple[str, ...] = ()
    dg_edge_id: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate that both reaction sides are non-empty.

        :return: ``None``.
        :rtype: None
        :raises ValueError: If either reaction side is empty.
        """
        if not self.lhs:
            raise ValueError("A concrete reaction must have at least one reactant")
        if not self.rhs:
            raise ValueError("A concrete reaction must have at least one product")

    @property
    def species(self) -> frozenset[str]:
        """Return all distinct molecule strings occurring in the reaction.

        :return: Distinct reactant and product molecules.
        :rtype: frozenset[str]
        """
        return frozenset(self.lhs) | frozenset(self.rhs)

    @property
    def key(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Canonical directed reaction key, preserving multiplicities."""

        return tuple(sorted(self.lhs)), tuple(sorted(self.rhs))

    def text(self) -> str:
        """Render the reaction as a dot-separated reaction SMILES string.

        :return: Reaction text in ``reactants>>products`` form.
        :rtype: str
        """
        return f"{'.'.join(self.lhs)}>>{'.'.join(self.rhs)}"

    def to_dict(self) -> dict[str, Any]:
        """Convert the reaction to a JSON-serializable mapping.

        :return: Serialized reaction data.
        :rtype: dict[str, Any]
        """
        return {
            "lhs": list(self.lhs),
            "rhs": list(self.rhs),
            "reaction_smiles": self.text(),
            "rule_ids": list(self.rule_ids),
            "dg_edge_id": self.dg_edge_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConcreteReaction":
        """Construct a reaction from serialized data.

        :param data: Mapping containing ``lhs`` and ``rhs`` lists or a
            ``reaction_smiles`` string.
        :type data: Mapping[str, Any]
        :return: Parsed concrete reaction.
        :rtype: ConcreteReaction
        :raises ValueError: If the mapping does not contain a supported
            reaction representation.
        """
        if "lhs" in data and "rhs" in data:
            return cls(
                lhs=tuple(str(x) for x in data["lhs"]),
                rhs=tuple(str(x) for x in data["rhs"]),
                rule_ids=tuple(str(x) for x in data.get("rule_ids", ())),
                dg_edge_id=(
                    int(data["dg_edge_id"])
                    if data.get("dg_edge_id") is not None
                    else None
                ),
            )
        if "reaction_smiles" in data:
            return parse_concrete_reaction(str(data["reaction_smiles"]))
        raise ValueError("Reaction mapping must contain lhs/rhs or reaction_smiles")


@dataclass(frozen=True)
class SelectedNetwork:
    """Represent a selected connected concrete reaction network.

    :param reactions: Directed concrete reactions in the selected network.
    :type reactions: tuple[ConcreteReaction, ...]
    :param seed_molecules: Canonical seed molecules used for generation.
    :type seed_molecules: tuple[str, ...]
    :param metadata: Additional JSON-compatible provenance information.
    :type metadata: Mapping[str, Any]
    """

    reactions: tuple[ConcreteReaction, ...]
    seed_molecules: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def molecules(self) -> tuple[str, ...]:
        """Return all network molecules in deterministic sorted order.

        :return: Unique molecule strings occurring in at least one reaction.
        :rtype: tuple[str, ...]
        """
        species: set[str] = set()
        for reaction in self.reactions:
            species.update(reaction.species)
        return tuple(sorted(species))

    @property
    def n_molecules(self) -> int:
        """Return the number of distinct network molecules.

        :return: Molecule count.
        :rtype: int
        """
        return len(self.molecules)

    @property
    def n_reactions(self) -> int:
        """Return the number of selected reactions.

        :return: Reaction count.
        :rtype: int
        """
        return len(self.reactions)

    def validate(
        self,
        *,
        target_molecules: Optional[int] = None,
        target_reactions: Optional[int] = None,
        required_molecules: Iterable[str] = (),
    ) -> None:
        """Validate connectivity, coverage, and optional exact target counts.

        :param target_molecules: Optional required number of distinct molecules.
        :type target_molecules: Optional[int]
        :param target_reactions: Optional required number of reactions.
        :type target_reactions: Optional[int]
        :param required_molecules: Molecules that must occur in the network.
        :type required_molecules: Iterable[str]
        :return: ``None``.
        :rtype: None
        :raises ValueError: If any network invariant or target is violated.
        """
        validate_concrete_network(
            self.reactions,
            target_molecules=target_molecules,
            target_reactions=target_reactions,
            required_molecules=required_molecules,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the network to a JSON-serializable mapping.

        :return: Serialized network data including counts and reactions.
        :rtype: dict[str, Any]
        """
        return {
            "meta": {
                **dict(self.metadata),
                "n_molecules": self.n_molecules,
                "n_reactions": self.n_reactions,
            },
            "seed_molecules": list(self.seed_molecules),
            "molecules": list(self.molecules),
            "reactions": [r.to_dict() for r in self.reactions],
        }

    def to_json(self, path: str | Path, *, indent: int = 2) -> None:
        """Write the network to a UTF-8 JSON file.

        :param path: Destination path.
        :type path: str | Path
        :param indent: JSON indentation level.
        :type indent: int
        :return: ``None``.
        :rtype: None
        """
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=indent, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SelectedNetwork":
        """Construct a selected network from serialized data.

        :param data: Network mapping produced by :meth:`to_dict` or a compatible
            representation.
        :type data: Mapping[str, Any]
        :return: Parsed selected network.
        :rtype: SelectedNetwork
        :raises TypeError: If a reaction entry has an unsupported type.
        """
        raw_reactions = data.get("reactions", ())
        reactions: list[ConcreteReaction] = []
        for item in raw_reactions:
            if isinstance(item, str):
                reactions.append(parse_concrete_reaction(item))
            elif isinstance(item, Mapping):
                reactions.append(ConcreteReaction.from_dict(item))
            else:
                raise TypeError(f"Unsupported reaction item: {type(item).__name__}")
        return cls(
            reactions=tuple(reactions),
            seed_molecules=tuple(str(x) for x in data.get("seed_molecules", ())),
            metadata=dict(data.get("meta", {})),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "SelectedNetwork":
        """Load a selected network from a UTF-8 JSON file.

        :param path: Source JSON path.
        :type path: str | Path
        :return: Parsed selected network.
        :rtype: SelectedNetwork
        """
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_syndoku_example(
        self,
        *,
        name: str = "MØD/controlled-network",
        rules: Optional[Mapping[str, Any]] = None,
        order: str = "appearance",
        canonicalize: bool = True,
        strict_target_check: bool = True,
    ) -> dict[str, Any]:
        """Convert the concrete network to one SynDOKU benchmark example.

        This method delegates molecule canonicalization, identity removal,
        side-order normalization, duplicate removal, and abstract-letter
        assignment to :func:`abstract_reactions`.

        When ``strict_target_check`` is enabled, the method raises an error if
        abstraction would reduce the reaction or molecule count. Networks
        returned by :func:`generate_mod_network` and :func:`extend_mod_network`
        are cleaned before selection, so this check should normally pass.

        :param name: Name stored in benchmark metadata.
        :type name: str
        :param rules: Optional reaction-rule mapping.
        :type rules: Optional[Mapping[str, Any]]
        :param order: Molecule ordering strategy, ``"appearance"`` or
            ``"sorted"``.
        :type order: str
        :param canonicalize: Whether to canonicalize molecule SMILES before
            abstraction.
        :type canonicalize: bool
        :param strict_target_check: Whether to require the abstract molecule and
            reaction counts to equal the concrete selected-network counts.
        :type strict_target_check: bool
        :return: SynDOKU-compatible benchmark mapping.
        :rtype: dict[str, Any]
        :raises ValueError: If cleaning during abstraction changes the selected
            network counts while ``strict_target_check`` is enabled.
        """
        abstracted = abstract_reactions(
            full_reactions=[reaction.text() for reaction in self.reactions],
            clean_and_dedup=True,
            tpool=dict(rules or {}),
            order=order,
            canonicalize=canonicalize,
            save_as=None,
        )

        if strict_target_check:
            if len(abstracted.reactions) != self.n_reactions:
                raise ValueError(
                    "Abstraction reduced the reaction count from "
                    f"{self.n_reactions} to {len(abstracted.reactions)}. "
                    "Clean the network before export or generate it with the "
                    "updated selection functions."
                )
            if len(abstracted.spool) != self.n_molecules:
                raise ValueError(
                    "Abstraction changed the molecule count from "
                    f"{self.n_molecules} to {len(abstracted.spool)}."
                )

        example = problem_example(
            reactions=abstracted.reactions,
            molecular_structures=abstracted.spool,
            rules=abstracted.tpool,
            ground_truth=abstracted.ground_truth,
        )
        return {
            "meta": {
                "name": name,
                "version": 1,
                "canonicalize_smiles": canonicalize,
                "n_molecules": len(abstracted.spool),
                "n_reactions": len(abstracted.reactions),
            },
            "examples": [example],
        }


# ---------------------------------------------------------------------------
# MØD candidate expansion
# ---------------------------------------------------------------------------


def _import_mod() -> Any:
    """Import and return the PyMØD module lazily.

    :return: Imported ``mod`` module.
    :rtype: Any
    :raises ImportError: If PyMØD is unavailable in the active environment.
    """
    try:
        import mod  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on local MØD install
        raise ImportError(
            "MØD's Python module 'mod' is required. Run this script with the "
            "MØD wrapper or in the conda environment where PyMØD is installed."
        ) from exc
    return mod


def canonicalize_with_mod(smiles_text: str) -> str:
    """Canonicalize a molecule with MØD's graph representation.

    :param smiles_text: Input molecule SMILES.
    :type smiles_text: str
    :return: Canonical SMILES reported by MØD.
    :rtype: str
    :raises ImportError: If PyMØD is unavailable.
    """

    mod = _import_mod()
    graph = mod.Graph.fromSMILES(str(smiles_text).strip())
    return str(graph.smiles)


def _unique_mod_graphs(
    smiles_values: Iterable[str],
) -> tuple[list[Any], tuple[str, ...]]:
    """Create unique MØD graph objects from seed SMILES.

    :param smiles_values: Seed molecule SMILES.
    :type smiles_values: Iterable[str]
    :return: Pair containing unique MØD graph objects and canonical SMILES.
    :rtype: tuple[list[Any], tuple[str, ...]]
    :raises ValueError: If no valid seed molecule is provided.
    :raises ImportError: If PyMØD is unavailable.
    """
    mod = _import_mod()
    graphs: list[Any] = []
    canonical: list[str] = []
    seen: set[str] = set()

    for i, value in enumerate(smiles_values):
        graph = mod.Graph.fromSMILES(str(value).strip(), name=f"seed_{i}")
        key = str(graph.smiles)
        if key in seen:
            continue
        seen.add(key)
        graphs.append(graph)
        canonical.append(key)

    if not graphs:
        raise ValueError("At least one valid seed molecule is required")

    return graphs, tuple(canonical)


def expand_mod_candidate_dg(  # noqa: C901
    seed_molecules: Sequence[str],
    rules: Sequence[Any],
    *,
    max_shells: int = 5,
    max_atoms: Optional[int] = None,
    max_carbons: Optional[int] = None,
    candidate_edge_limit: Optional[int] = None,
    derivation_filter: Optional[Callable[[Any], bool]] = None,
    verbosity: int = 0,
) -> tuple[Any, tuple[str, ...], tuple[ConcreteReaction, ...]]:
    """Expand a MØD derivation graph and extract concrete hyperedges.

    Rules are applied in repeated shells from the active seed subset. Optional
    predicates restrict accepted product derivations before the graph is stored.

    :param seed_molecules: Molecule SMILES used as the initial active subset.
    :type seed_molecules: Sequence[str]
    :param rules: MØD ``Rule`` objects applied in parallel in each shell.
    :type rules: Sequence[Any]
    :param max_shells: Maximum number of repeated expansion shells.
    :type max_shells: int
    :param max_atoms: Optional maximum number of vertices in each product graph.
    :type max_atoms: Optional[int]
    :param max_carbons: Optional maximum number of carbon-labelled vertices in
        each product graph.
    :type max_carbons: Optional[int]
    :param candidate_edge_limit: Optional approximate upper bound on accepted
        derivations.
    :type candidate_edge_limit: Optional[int]
    :param derivation_filter: Optional additional predicate for MØD derivations.
    :type derivation_filter: Optional[Callable[[Any], bool]]
    :param verbosity: Verbosity passed to MØD strategy execution.
    :type verbosity: int
    :return: Tuple ``(dg, canonical_seeds, candidate_reactions)``.
    :rtype: tuple[Any, tuple[str, ...], tuple[ConcreteReaction, ...]]
    :raises ValueError: If no rules are supplied or numeric limits are invalid.
    :raises ImportError: If PyMØD is unavailable.
    """

    if max_shells < 1:
        raise ValueError("max_shells must be at least 1")
    if not rules:
        raise ValueError("At least one MØD rule is required")
    if candidate_edge_limit is not None and candidate_edge_limit <= 0:
        raise ValueError("candidate_edge_limit must be positive")

    mod = _import_mod()
    seed_graphs, canonical_seeds = _unique_mod_graphs(seed_molecules)
    accepted_count = 0

    def accept_derivation(derivation: Any) -> bool:
        """Return whether a MØD derivation satisfies expansion filters.

        :param derivation: MØD derivation object.
        :type derivation: Any
        :return: Whether the derivation should be accepted.
        :rtype: bool
        """
        nonlocal accepted_count

        try:
            products = tuple(derivation.right)
        except Exception:
            return False
        if not products:
            return False

        if max_atoms is not None:
            if any(int(g.numVertices) > int(max_atoms) for g in products):
                return False

        if max_carbons is not None:
            if any(int(g.vLabelCount("C")) > int(max_carbons) for g in products):
                return False

        if derivation_filter is not None and not bool(derivation_filter(derivation)):
            return False

        if candidate_edge_limit is not None and accepted_count >= candidate_edge_limit:
            return False

        accepted_count += 1
        return True

    rule_strategy: Any = tuple(rules)
    if (
        max_atoms is not None
        or max_carbons is not None
        or candidate_edge_limit is not None
        or derivation_filter is not None
    ):
        rule_strategy = mod.rightPredicate[accept_derivation](rule_strategy)

    strategy = mod.addSubset(seed_graphs) >> mod.repeat[max_shells](rule_strategy)
    dg = mod.DG(graphDatabase=seed_graphs)

    with dg.build() as builder:
        builder.execute(strategy, verbosity=int(verbosity))

    candidates = extract_reactions_from_dg(dg)
    return dg, canonical_seeds, candidates


def _rule_name(rule: Any) -> str:
    """Return a stable display identifier for a MØD rule-like object.

    :param rule: Rule-like object.
    :type rule: Any
    :return: Rule name, identifier, or string representation.
    :rtype: str
    """
    for attr in ("name", "ruleID", "id"):
        try:
            value = getattr(rule, attr)
        except Exception:
            continue
        if value is not None:
            text = str(value)
            if text:
                return text
    return str(rule)


def extract_reactions_from_dg(
    dg: Any,
    *,
    drop_identity_reactions: bool = True,
) -> tuple[ConcreteReaction, ...]:
    """Extract unique directed concrete reactions from a locked MØD DG.

    Hyperedges with identical directed reactant/product multisets are merged,
    while their rule identifiers are combined.

    :param dg: Locked MØD derivation graph.
    :type dg: Any
    :param drop_identity_reactions: Whether to remove hyperedges whose source
        and target multisets are identical.
    :type drop_identity_reactions: bool
    :return: Deterministically sorted unique concrete reactions.
    :rtype: tuple[ConcreteReaction, ...]
    """

    by_key: dict[tuple[tuple[str, ...], tuple[str, ...]], ConcreteReaction] = {}

    for edge in dg.edges:
        lhs = tuple(str(vertex.graph.smiles) for vertex in edge.sources)
        rhs = tuple(str(vertex.graph.smiles) for vertex in edge.targets)
        if not lhs or not rhs:
            continue

        lhs_sorted = tuple(sorted(lhs))
        rhs_sorted = tuple(sorted(rhs))
        if drop_identity_reactions and lhs_sorted == rhs_sorted:
            continue

        rule_ids = tuple(sorted({_rule_name(rule) for rule in edge.rules}))
        reaction = ConcreteReaction(
            lhs=lhs_sorted,
            rhs=rhs_sorted,
            rule_ids=rule_ids,
            dg_edge_id=int(edge.id),
        )
        key = reaction.key

        previous = by_key.get(key)
        if previous is None:
            by_key[key] = reaction
        else:
            merged_rule_ids = tuple(sorted(set(previous.rule_ids) | set(rule_ids)))
            by_key[key] = ConcreteReaction(
                lhs=previous.lhs,
                rhs=previous.rhs,
                rule_ids=merged_rule_ids,
                dg_edge_id=previous.dg_edge_id,
            )

    return clean_concrete_reactions(
        by_key.values(),
        canonicalize=True,
        drop_identity_reactions=drop_identity_reactions,
    )


def extract_molecules_from_dg(  # noqa: C901
    dg: Any,
    *,
    canonicalize: bool = True,
) -> tuple[str, ...]:
    """Extract all molecule vertices stored in a locked MØD DG.

    Unlike :attr:`SelectedNetwork.molecules`, this function also returns DG
    vertices that do not participate in any retained non-identity reaction.
    This can include an inactive seed molecule or a molecule occurring only in
    an identity hyperedge that is later removed.

    :param dg: Locked MØD derivation graph.
    :type dg: Any
    :param canonicalize: Whether to canonicalize extracted molecule SMILES.
    :type canonicalize: bool
    :return: Deterministically sorted unique DG molecule SMILES.
    :rtype: tuple[str, ...]
    """
    values: set[str] = set()

    try:
        vertices = tuple(dg.vertices)
    except Exception:
        vertices = ()

    for vertex in vertices:
        try:
            smiles = str(vertex.graph.smiles).strip()
        except Exception:
            continue

        if not smiles:
            continue

        if canonicalize:
            smiles = _canonicalize_molecule(smiles)
        values.add(smiles)

    # Some MØD bindings may not expose ``dg.vertices`` uniformly. Fall back to
    # traversing the edge endpoints so all reaction-participating molecules are
    # still returned.
    if not values:
        try:
            edges = tuple(dg.edges)
        except Exception:
            edges = ()

        for edge in edges:
            for vertex in (*tuple(edge.sources), *tuple(edge.targets)):
                try:
                    smiles = str(vertex.graph.smiles).strip()
                except Exception:
                    continue
                if not smiles:
                    continue
                if canonicalize:
                    smiles = _canonicalize_molecule(smiles)
                values.add(smiles)

    return tuple(sorted(values))


# ---------------------------------------------------------------------------
# Reaction-pattern control and analysis
# ---------------------------------------------------------------------------


def concrete_reaction_to_reaction(reaction: ConcreteReaction) -> Reaction:
    """Adapt a concrete MØD reaction to the canonical ``Reaction`` model."""
    lhs_counts = Counter(reaction.lhs)
    rhs_counts = Counter(reaction.rhs)
    return Reaction(
        rxn_str=reaction.text(),
        lhs=tuple(
            ReactionTerm(int(coeff), str(species))
            for species, coeff in sorted(lhs_counts.items())
        ),
        rhs=tuple(
            ReactionTerm(int(coeff), str(species))
            for species, coeff in sorted(rhs_counts.items())
        ),
    )


def classify_concrete_reaction_pattern(reaction: ConcreteReaction) -> str:
    """Classify through the canonical :attr:`Reaction.pattern` property."""
    return concrete_reaction_to_reaction(reaction).pattern


def normalize_reaction_pattern_ratios(
    ratios: Sequence[float] | Mapping[str, float],
) -> dict[str, float]:
    """Normalize ``(1, 1, 2)`` or a pattern-name mapping."""
    if isinstance(ratios, Mapping):
        out = {name: float(ratios.get(name, 0.0)) for name in REACTION_PATTERN_ORDER}
    else:
        values = tuple(float(value) for value in ratios)
        if len(values) != 3:
            raise ValueError(
                "reaction_pattern_ratios must have three values in the order "
                "(one_to_one, one_to_many, many_to_many)"
            )
        out = dict(zip(REACTION_PATTERN_ORDER, values))
    if any(value < 0 for value in out.values()):
        raise ValueError("reaction-pattern ratios cannot be negative")
    if sum(out.values()) <= 0:
        raise ValueError("at least one reaction-pattern ratio must be positive")
    return out


def reaction_pattern_target_counts(
    total_reactions: int,
    ratios: Sequence[float] | Mapping[str, float],
) -> dict[str, int]:
    """Allocate integer pattern counts with largest remainders."""
    if total_reactions < 0:
        raise ValueError("total_reactions cannot be negative")
    normalized = normalize_reaction_pattern_ratios(ratios)
    total_weight = sum(normalized.values())
    raw = {
        name: total_reactions * normalized[name] / total_weight
        for name in REACTION_PATTERN_ORDER
    }
    counts = {name: int(raw[name]) for name in REACTION_PATTERN_ORDER}
    remaining = total_reactions - sum(counts.values())
    order = sorted(
        REACTION_PATTERN_ORDER,
        key=lambda name: (
            -(raw[name] - counts[name]),
            REACTION_PATTERN_ORDER.index(name),
        ),
    )
    for name in order[:remaining]:
        counts[name] += 1
    return counts


def _extract_analysis_reactions(  # noqa: C901
    source: Any,
    *,
    example_index: Optional[int] = None,
) -> tuple[Reaction, ...]:
    """Normalize MØD networks and SynDOKU examples to ``Reaction`` objects."""
    if isinstance(source, SelectedNetwork):
        return tuple(concrete_reaction_to_reaction(r) for r in source.reactions)
    if isinstance(source, ReactionNetwork):
        return tuple(source.reactions)
    if isinstance(source, Mapping):
        if "examples" in source:
            examples = source.get("examples") or []
            if example_index is not None:
                if example_index < 0 or example_index >= len(examples):
                    raise IndexError(
                        f"example_index={example_index} is outside 0..{len(examples)-1}"
                    )
                return _extract_analysis_reactions(examples[example_index])
            out: list[Reaction] = []
            for example in examples:
                out.extend(_extract_analysis_reactions(example))
            return tuple(out)
        if "reactions" in source:
            return _extract_analysis_reactions(source.get("reactions") or ())
        if "network" in source:
            network = source.get("network") or {}
            return _extract_analysis_reactions(network.get("reactions") or ())
        raise ValueError("Mapping input must contain 'network' or 'examples'.")
    if isinstance(source, (str, bytes)):
        raise TypeError("Pass a reaction collection, not one bare reaction string.")
    out: list[Reaction] = []
    for item in source:
        if isinstance(item, ConcreteReaction):
            out.append(concrete_reaction_to_reaction(item))
        elif isinstance(item, Reaction):
            out.append(item)
        elif isinstance(item, str):
            out.append(Reaction.parse(item))
        else:
            raise TypeError(f"Unsupported reaction item: {type(item).__name__}")
    return tuple(out)


def analyse_reaction_patterns(
    source: Any,
    *,
    example_index: Optional[int] = None,
) -> dict[str, Any]:
    """Analyze MØD networks, reaction lists, or SynDOKU examples."""
    reactions = _extract_analysis_reactions(source, example_index=example_index)
    pattern_counts = Counter(reaction.pattern for reaction in reactions)
    distinct_arity_counts = Counter(
        f"{reaction.distinct_arity[0]}-to-{reaction.distinct_arity[1]}"
        for reaction in reactions
    )
    stoichiometric_arity_counts = Counter(
        f"{sum(t.coeff for t in reaction.lhs)}-to-{sum(t.coeff for t in reaction.rhs)}"
        for reaction in reactions
    )
    total = len(reactions)
    counts = {name: int(pattern_counts[name]) for name in REACTION_PATTERN_ORDER}
    fractions = {
        name: (counts[name] / total if total else 0.0)
        for name in REACTION_PATTERN_ORDER
    }
    positive = [count for count in counts.values() if count > 0]
    denominator = min(positive) if positive else 1
    return {
        "n_reactions": total,
        "counts": counts,
        "fractions": fractions,
        "normalized_ratio": {
            name: counts[name] / denominator for name in REACTION_PATTERN_ORDER
        },
        "distinct_arity_counts": dict(sorted(distinct_arity_counts.items())),
        "stoichiometric_arity_counts": dict(
            sorted(stoichiometric_arity_counts.items())
        ),
    }


def analyse_symmetry_orbits(
    source: SelectedNetwork | AbstractedNetwork,
    *,
    canonicalize: bool = True,
) -> dict[str, Any]:
    """Analyze independently permutable species blocks using solver semantics.

    Concrete selected networks are abstracted before analysis. Full
    automorphism-group orbits and independently valid pure-swap blocks are
    detected from the same abstract network. Reaction direction and
    stoichiometry are respected, while reaction-rule labels are not included.
    Every transposition within a reported pure block preserves the full
    reaction multiset without changing letters outside that block. Full orbits
    that do not coincide with a pure block are reported as coupled symmetry.

    ``independent_permutation_count`` is the order of the direct product of the
    reported symmetric groups. The full network automorphism group may still
    contain additional coupled automorphisms, so the legacy
    ``factorial_redundancy_proxy`` key is retained as an alias rather than a
    claim about the complete group order.

    :param source: Concrete selected network or already abstracted network.
    :type source: SelectedNetwork | AbstractedNetwork
    :param canonicalize: Whether concrete molecule strings are canonicalized
        during abstraction.
    :type canonicalize: bool
    :return: JSON-compatible symmetry-orbit analysis.
    :rtype: dict[str, Any]
    :raises TypeError: If ``source`` has an unsupported type.
    """
    if isinstance(source, SelectedNetwork):
        abstracted = abstract_reactions(
            full_reactions=[reaction.text() for reaction in source.reactions],
            clean_and_dedup=True,
            canonicalize=canonicalize,
            save_as=None,
        )
    elif isinstance(source, AbstractedNetwork):
        abstracted = source
    else:
        raise TypeError(
            "source must be a SelectedNetwork or AbstractedNetwork, got "
            f"{type(source).__name__}"
        )

    group_orbits = detect_symmetry_orbits(
        abstracted.reactions,
        entities=abstracted.ground_truth.keys(),
        include_rule=False,
        node_attr_keys=("kind",),
        edge_attr_keys=("role", "stoich"),
        integer_ids=False,
        include_stoich=True,
        max_depth=None,
        timeout_sec=None,
    )
    orbits = independent_symmetry_blocks(
        abstracted.reactions,
        group_orbits,
    )
    ordered_orbits = [sorted(orbit) for orbit in orbits]
    ordered_orbits.sort(key=lambda orbit: (orbit[0], len(orbit), orbit))
    pure_orbit_sets = {frozenset(orbit) for orbit in orbits}
    coupled_orbits = [
        sorted(orbit)
        for orbit in group_orbits
        if frozenset(orbit) not in pure_orbit_sets
    ]
    coupled_orbits.sort(key=lambda orbit: (orbit[0], len(orbit), orbit))
    orbit_sizes = sorted(len(orbit) for orbit in ordered_orbits)
    independent_permutation_count = math.prod(
        math.factorial(size) for size in orbit_sizes
    )
    return {
        "semantics": "independently_permutable_blocks",
        "n_orbits": len(ordered_orbits),
        "orbit_sizes": orbit_sizes,
        "n_symmetric_species": sum(orbit_sizes),
        "independent_permutation_count": independent_permutation_count,
        "factorial_redundancy_proxy": independent_permutation_count,
        "orbits": ordered_orbits,
        "full_group_orbits": [sorted(orbit) for orbit in group_orbits],
        "has_coupled_symmetry": bool(coupled_orbits),
        "n_coupled_orbits": len(coupled_orbits),
        "coupled_orbits": coupled_orbits,
    }


def analyse_obligatory_relations(abstracted: AbstractedNetwork) -> dict[str, int]:
    """Count obligatory isomer and oligomer relations in an abstract network.

    The counts use the same conservation-law IO-group semantics as the
    benchmark-information analysis: same-level member pairs are obligatory
    isomers, while member pairs at distinct levels in one IO group are
    obligatory oligomers.
    """
    reactions = ReactionNetwork.from_str(abstracted.reactions)
    law = ConservationLawFinder.find(
        reactions,
        species=tuple(str(letter) for letter in abstracted.ground_truth),
        max_level=12,
    )
    isomer_relations = 0
    oligomer_relations = 0

    for group in law.io_groups:
        levels = tuple(group.levels)
        for _, members in levels:
            n_members = len(members)
            isomer_relations += n_members * (n_members - 1) // 2
        for index, (_, left_members) in enumerate(levels):
            for _, right_members in levels[index + 1 :]:
                oligomer_relations += len(left_members) * len(right_members)

    return {
        "n_io_groups": len(law.io_groups),
        "isomer_relations": isomer_relations,
        "oligomer_relations": oligomer_relations,
    }


def _normalize_symmetry_targets(
    target_symmetry_orbits: Optional[int],
    target_symmetry_orbit_sizes: Optional[Sequence[int]],
) -> tuple[Optional[int], Optional[tuple[int, ...]]]:
    """Validate and normalize optional exact symmetry constraints."""
    if target_symmetry_orbits is not None:
        if isinstance(target_symmetry_orbits, bool):
            raise ValueError("target_symmetry_orbits must be a non-negative integer")
        normalized_count = int(target_symmetry_orbits)
        if normalized_count != target_symmetry_orbits or normalized_count < 0:
            raise ValueError("target_symmetry_orbits must be a non-negative integer")
        target_symmetry_orbits = normalized_count

    normalized_sizes: Optional[tuple[int, ...]] = None
    if target_symmetry_orbit_sizes is not None:
        if isinstance(target_symmetry_orbit_sizes, (str, bytes)):
            raise ValueError(
                "target_symmetry_orbit_sizes must be a sequence of integers"
            )
        sizes: list[int] = []
        for value in target_symmetry_orbit_sizes:
            if isinstance(value, bool):
                raise ValueError("symmetry orbit sizes must be integers of at least 2")
            size = int(value)
            if size != value or size < 2:
                raise ValueError("symmetry orbit sizes must be integers of at least 2")
            sizes.append(size)
        normalized_sizes = tuple(sorted(sizes))
        implied_count = len(normalized_sizes)
        if (
            target_symmetry_orbits is not None
            and target_symmetry_orbits != implied_count
        ):
            raise ValueError(
                "target_symmetry_orbits conflicts with the number of entries in "
                "target_symmetry_orbit_sizes"
            )
        target_symmetry_orbits = implied_count

    return target_symmetry_orbits, normalized_sizes


def _normalize_open_relation_range(
    target: Optional[Sequence[int]],
    *,
    name: str,
) -> Optional[tuple[int, int]]:
    """Validate a strict open interval for an obligatory-relation count."""
    if target is None:
        return None
    if isinstance(target, (str, bytes)):
        raise ValueError(f"{name} must be a two-integer range")

    try:
        lower, upper = tuple(target)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a two-integer range") from exc

    for value in (lower, upper):
        if isinstance(value, bool):
            raise ValueError(f"{name} bounds must be non-negative integers")
        normalized = int(value)
        if normalized != value or normalized < 0:
            raise ValueError(f"{name} bounds must be non-negative integers")

    lower, upper = int(lower), int(upper)
    if lower >= upper:
        raise ValueError(f"{name} requires lower < upper")
    return lower, upper


def _normalize_open_density_range(
    target: Optional[Sequence[float]],
    *,
    name: str,
) -> Optional[tuple[float, float]]:
    """Validate a strict open percentage interval for relation density."""
    if target is None:
        return None
    if isinstance(target, (str, bytes)):
        raise ValueError(f"{name} must be a two-number percentage range")

    try:
        lower, upper = tuple(target)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a two-number percentage range") from exc

    normalized_bounds: list[float] = []
    for value in (lower, upper):
        if isinstance(value, bool):
            raise ValueError(f"{name} bounds must be numbers from 0 to 100")
        try:
            normalized = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} bounds must be numbers from 0 to 100") from exc
        if not math.isfinite(normalized) or not 0.0 <= normalized <= 100.0:
            raise ValueError(f"{name} bounds must be numbers from 0 to 100")
        normalized_bounds.append(normalized)

    lower, upper = normalized_bounds
    if lower >= upper:
        raise ValueError(f"{name} requires lower < upper")
    return lower, upper


def _relation_density_percent(
    n_relations: int,
    n_entities: int,
) -> float:
    """Return relations as a percentage of all unordered entity pairs."""
    possible_pairs = int(n_entities) * (int(n_entities) - 1) // 2
    if possible_pairs <= 0:
        return 0.0
    return 100.0 * int(n_relations) / possible_pairs


def _pattern_counts(reactions: Iterable[ConcreteReaction]) -> Counter[str]:
    """Perform the internal pattern counts operation.

    :param reactions: Value for ``reactions``.
    :type reactions: Iterable[ConcreteReaction]
    :return: Result of the operation.
    :rtype: Counter[str]
    """
    return Counter(
        concrete_reaction_to_reaction(reaction).pattern for reaction in reactions
    )


# ---------------------------------------------------------------------------
# Exact connected subnetwork selection
# ---------------------------------------------------------------------------


def select_connected_subnetwork(  # noqa: C901
    candidates: Sequence[ConcreteReaction],
    *,
    target_molecules: Optional[int] = None,
    target_reactions: Optional[int] = None,
    required_molecules: Iterable[str] = (),
    base_reactions: Sequence[ConcreteReaction] = (),
    growth_mode: str = "forward",
    attempts: int = 500,
    top_k: int = 24,
    max_candidates_per_step: int = 2500,
    random_seed: int = 0,
    canonicalize: bool = True,
    reaction_pattern_ratios: Optional[Sequence[float] | Mapping[str, float]] = None,
    strict_pattern_counts: bool = True,
    target_symmetry_orbits: Optional[int] = None,
    target_symmetry_orbit_sizes: Optional[Sequence[int]] = None,
    exclude_coupled_symmetry: bool = True,
    target_isomer_relations: Optional[Sequence[int]] = None,
    target_oligomer_relations: Optional[Sequence[int]] = None,
    target_isomer_density_percent: Optional[Sequence[float]] = None,
    target_oligomer_density_percent: Optional[Sequence[float]] = None,
) -> SelectedNetwork:
    """Select an exact-size connected subnetwork from candidate reactions.

    Reactions in ``base_reactions`` are mandatory and preserved. In
    ``forward`` mode, all reactants of each newly added reaction must already be
    available. In ``connected`` mode, each added reaction only needs to overlap
    the current undirected incidence component. When both ``base_reactions``
    and ``required_molecules`` are empty, connected selection may start from any
    candidate reaction. This permits a proper connected subsample of a much
    larger first-shell network.

    :param candidates: Candidate concrete reactions.
    :type candidates: Sequence[ConcreteReaction]
    :param target_molecules: Optional exact number of distinct molecules.
    :type target_molecules: Optional[int]
    :param target_reactions: Optional exact number of reactions.
    :type target_reactions: Optional[int]
    :param required_molecules: Molecules that must occur in the selected network.
    :type required_molecules: Iterable[str]
    :param base_reactions: Mandatory reactions retained in every solution.
    :type base_reactions: Sequence[ConcreteReaction]
    :param growth_mode: Either ``"forward"`` or ``"connected"``.
    :type growth_mode: str
    :param attempts: Number of randomized restart attempts.
    :type attempts: int
    :param top_k: Number of highest-scoring eligible reactions considered at
        each step.
    :type top_k: int
    :param max_candidates_per_step: Maximum eligible candidates scored per step.
    :type max_candidates_per_step: int
    :param random_seed: Master random seed for reproducible restarts.
    :type random_seed: int
    :param canonicalize: Whether to canonicalize molecule SMILES before
        identity removal, duplicate removal, counting, and selection.
    :type canonicalize: bool
    :param target_symmetry_orbits: Optional exact number of independently
        permutable species blocks in the completed abstract network.
    :type target_symmetry_orbits: Optional[int]
    :param target_symmetry_orbit_sizes: Optional exact independent-block size
        profile. Every transposition inside a selected block must preserve the
        complete network while fixing all outside species. The
        order is ignored; for example, ``(2, 2)`` requires two independent
        pair blocks.
        An empty sequence requires an asymmetric network.
    :type target_symmetry_orbit_sizes: Optional[Sequence[int]]
    :param exclude_coupled_symmetry: When symmetry control is active, reject
        networks having full automorphism-group orbits that are not pure,
        independently permutable blocks.
    :type exclude_coupled_symmetry: bool
    :param target_isomer_relations: Optional strict open interval for the
        number of obligatory isomer relations. For example, ``(50, 80)``
        requires ``50 < n_isomers < 80``.
    :type target_isomer_relations: Optional[Sequence[int]]
    :param target_oligomer_relations: Optional strict open interval for the
        number of obligatory oligomer relations.
    :type target_oligomer_relations: Optional[Sequence[int]]
    :param target_isomer_density_percent: Optional strict open interval for
        obligatory isomer-relation density as a percentage of all unordered
        entity pairs.
    :type target_isomer_density_percent: Optional[Sequence[float]]
    :param target_oligomer_density_percent: Optional strict open interval for
        obligatory oligomer-relation density as a percentage of all unordered
        entity pairs.
    :type target_oligomer_density_percent: Optional[Sequence[float]]
    :return: Exact connected selected network.
    :rtype: SelectedNetwork
    :raises ValueError: If arguments or the mandatory base network are invalid.
    :raises NetworkTargetError: If no exact target network is found.
    """

    if target_molecules is None and target_reactions is None:
        raise ValueError("Specify target_molecules and/or target_reactions")
    if target_molecules is not None and target_molecules <= 0:
        raise ValueError("target_molecules must be positive")
    if target_reactions is not None and target_reactions <= 0:
        raise ValueError("target_reactions must be positive")
    if attempts <= 0:
        raise ValueError("attempts must be positive")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if growth_mode not in {"forward", "connected"}:
        raise ValueError("growth_mode must be 'forward' or 'connected'")
    if reaction_pattern_ratios is not None and target_reactions is None:
        raise ValueError(
            "target_reactions is required when reaction_pattern_ratios is set"
        )

    target_symmetry_orbits, normalized_orbit_sizes = _normalize_symmetry_targets(
        target_symmetry_orbits,
        target_symmetry_orbit_sizes,
    )
    symmetry_control_enabled = target_symmetry_orbits is not None
    normalized_isomer_range = _normalize_open_relation_range(
        target_isomer_relations,
        name="target_isomer_relations",
    )
    normalized_oligomer_range = _normalize_open_relation_range(
        target_oligomer_relations,
        name="target_oligomer_relations",
    )
    normalized_isomer_density_range = _normalize_open_density_range(
        target_isomer_density_percent,
        name="target_isomer_density_percent",
    )
    normalized_oligomer_density_range = _normalize_open_density_range(
        target_oligomer_density_percent,
        name="target_oligomer_density_percent",
    )
    relation_control_enabled = (
        normalized_isomer_range is not None
        or normalized_oligomer_range is not None
        or normalized_isomer_density_range is not None
        or normalized_oligomer_density_range is not None
    )

    pattern_targets = (
        reaction_pattern_target_counts(target_reactions, reaction_pattern_ratios)
        if reaction_pattern_ratios is not None and target_reactions is not None
        else None
    )

    canonicalize_value = (
        _canonicalize_molecule if canonicalize else lambda x: str(x).strip()
    )
    required = frozenset(canonicalize_value(str(x)) for x in required_molecules)
    base = clean_concrete_reactions(
        base_reactions,
        canonicalize=canonicalize,
        drop_identity_reactions=True,
    )
    base_species = _species_of(base)
    base_pattern_counts = _pattern_counts(base)

    if base:
        validate_concrete_network(base)

    if pattern_targets is not None:
        exceeded = {
            name: {
                "base": int(base_pattern_counts[name]),
                "target": pattern_targets[name],
            }
            for name in REACTION_PATTERN_ORDER
            if base_pattern_counts[name] > pattern_targets[name]
        }
        if exceeded:
            raise ValueError(
                "Mandatory base reactions already exceed the requested pattern "
                f"quota: {exceeded}"
            )

    if target_molecules is not None:
        if len(base_species) > target_molecules:
            raise ValueError(
                f"Base network already has {len(base_species)} molecules, "
                f"above target {target_molecules}"
            )
        if len(required | base_species) > target_molecules:
            raise ValueError(
                "The requested molecule target is smaller than the mandatory "
                "base/required molecule set"
            )

    if target_reactions is not None and len(base) > target_reactions:
        raise ValueError(
            f"Base network already has {len(base)} reactions, "
            f"above target {target_reactions}"
        )

    base_keys = {reaction.key for reaction in base}
    cleaned_candidates = clean_concrete_reactions(
        candidates,
        canonicalize=canonicalize,
        drop_identity_reactions=True,
    )
    pool = tuple(
        reaction for reaction in cleaned_candidates if reaction.key not in base_keys
    )
    if not pool and not _targets_satisfied(
        len(base_species), len(base), target_molecules, target_reactions
    ):
        raise NetworkTargetError("Candidate reaction pool is empty")

    incident: dict[str, set[int]] = defaultdict(set)
    lhs_sets: list[frozenset[str]] = []
    rhs_sets: list[frozenset[str]] = []
    species_sets: list[frozenset[str]] = []
    candidate_patterns: list[str] = []

    for i, reaction in enumerate(pool):
        lhs = frozenset(reaction.lhs)
        rhs = frozenset(reaction.rhs)
        species = lhs | rhs
        lhs_sets.append(lhs)
        rhs_sets.append(rhs)
        species_sets.append(species)
        candidate_patterns.append(classify_concrete_reaction_pattern(reaction))
        for molecule in species:
            incident[molecule].add(i)

    max_new_per_edge = max((len(s) for s in species_sets), default=0)
    master_rng = random.Random(random_seed)
    rejected_symmetry_profiles: Counter[tuple[int, ...]] = Counter()
    rejected_coupled_symmetry_profiles: Counter[tuple[tuple[str, ...], ...]] = Counter()
    rejected_obligatory_relation_profiles: Counter[tuple[int, int]] = Counter()
    rejected_obligatory_density_profiles: Counter[tuple[float, float]] = Counter()

    for attempt in range(attempts):
        rng = random.Random(master_rng.randrange(2**63))
        selected_indices: set[int] = set()
        selected: list[ConcreteReaction] = list(base)
        current_pattern_counts: Counter[str] = Counter(base_pattern_counts)
        connected = set(base_species)
        available = set(base_species) | set(required)

        # Fresh generation starts from required seeds but none count as network
        # molecules until a selected reaction actually uses them.
        roots = set(required)

        while True:
            if _selection_complete(
                selected,
                connected,
                required,
                target_molecules,
                target_reactions,
                current_pattern_counts=current_pattern_counts,
                pattern_targets=pattern_targets,
                strict_pattern_counts=strict_pattern_counts,
            ):
                network = SelectedNetwork(
                    reactions=tuple(selected),
                    seed_molecules=tuple(sorted(required)),
                    metadata={
                        "selection_attempt": attempt + 1,
                        "growth_mode": growth_mode,
                        "candidate_reactions": len(pool),
                        "reaction_pattern_targets": dict(pattern_targets or {}),
                        "reaction_pattern_counts": {
                            name: int(current_pattern_counts[name])
                            for name in REACTION_PATTERN_ORDER
                        },
                    },
                )
                network.validate(
                    target_molecules=target_molecules,
                    target_reactions=target_reactions,
                    required_molecules=required,
                )

                abstracted = abstract_reactions(
                    full_reactions=[reaction.text() for reaction in network.reactions],
                    clean_and_dedup=True,
                    canonicalize=canonicalize,
                    save_as=None,
                )
                if not _targets_satisfied(
                    len(abstracted.spool),
                    len(abstracted.reactions),
                    target_molecules,
                    target_reactions,
                ):
                    raise RuntimeError(
                        "Internal selection error: the concrete target was met, "
                        "but canonical abstract cleaning changed the final counts"
                    )

                symmetry_analysis: Optional[dict[str, Any]] = None
                symmetry_matches = True
                if symmetry_control_enabled:
                    symmetry_analysis = analyse_symmetry_orbits(abstracted)
                    observed_sizes = tuple(symmetry_analysis["orbit_sizes"])
                    symmetry_matches = (
                        symmetry_analysis["n_orbits"] == target_symmetry_orbits
                    )
                    if normalized_orbit_sizes is not None:
                        symmetry_matches = (
                            symmetry_matches
                            and observed_sizes == normalized_orbit_sizes
                        )
                    coupled_profile = tuple(
                        tuple(orbit) for orbit in symmetry_analysis["coupled_orbits"]
                    )
                    if exclude_coupled_symmetry and coupled_profile:
                        symmetry_matches = False
                        rejected_coupled_symmetry_profiles[coupled_profile] += 1
                    if not symmetry_matches:
                        rejected_symmetry_profiles[observed_sizes] += 1

                obligatory_relation_analysis: Optional[dict[str, Any]] = None
                relation_matches = True
                if relation_control_enabled:
                    obligatory_relation_analysis = analyse_obligatory_relations(
                        abstracted
                    )
                    observed_relations = (
                        obligatory_relation_analysis["isomer_relations"],
                        obligatory_relation_analysis["oligomer_relations"],
                    )
                    n_entities = len(abstracted.spool)
                    observed_densities = (
                        _relation_density_percent(
                            observed_relations[0],
                            n_entities,
                        ),
                        _relation_density_percent(
                            observed_relations[1],
                            n_entities,
                        ),
                    )
                    obligatory_relation_analysis.update(
                        {
                            "possible_entity_pairs": (
                                n_entities * (n_entities - 1) // 2
                            ),
                            "isomer_density_percent": observed_densities[0],
                            "oligomer_density_percent": observed_densities[1],
                        }
                    )
                    if normalized_isomer_range is not None:
                        lower, upper = normalized_isomer_range
                        relation_matches = lower < observed_relations[0] < upper
                    if normalized_oligomer_range is not None:
                        lower, upper = normalized_oligomer_range
                        relation_matches = (
                            relation_matches and lower < observed_relations[1] < upper
                        )
                    if normalized_isomer_density_range is not None:
                        lower, upper = normalized_isomer_density_range
                        relation_matches = (
                            relation_matches and lower < observed_densities[0] < upper
                        )
                    if normalized_oligomer_density_range is not None:
                        lower, upper = normalized_oligomer_density_range
                        relation_matches = (
                            relation_matches and lower < observed_densities[1] < upper
                        )
                    if not relation_matches:
                        rejected_obligatory_relation_profiles[observed_relations] += 1
                        rounded_densities = tuple(
                            round(value, 6) for value in observed_densities
                        )
                        rejected_obligatory_density_profiles[rounded_densities] += 1

                if symmetry_matches and relation_matches:
                    metadata = dict(network.metadata)
                    if symmetry_control_enabled:
                        metadata.update(
                            {
                                "target_symmetry_orbits": target_symmetry_orbits,
                                "target_symmetry_orbit_sizes": (
                                    list(normalized_orbit_sizes)
                                    if normalized_orbit_sizes is not None
                                    else None
                                ),
                                "exclude_coupled_symmetry": bool(
                                    exclude_coupled_symmetry
                                ),
                                "symmetry_analysis": symmetry_analysis,
                            }
                        )
                    if relation_control_enabled:
                        metadata.update(
                            {
                                "target_isomer_relations": (
                                    list(normalized_isomer_range)
                                    if normalized_isomer_range is not None
                                    else None
                                ),
                                "target_oligomer_relations": (
                                    list(normalized_oligomer_range)
                                    if normalized_oligomer_range is not None
                                    else None
                                ),
                                "target_isomer_density_percent": (
                                    list(normalized_isomer_density_range)
                                    if normalized_isomer_density_range is not None
                                    else None
                                ),
                                "target_oligomer_density_percent": (
                                    list(normalized_oligomer_density_range)
                                    if normalized_oligomer_density_range is not None
                                    else None
                                ),
                                "obligatory_relation_analysis": (
                                    obligatory_relation_analysis
                                ),
                            }
                        )
                    return SelectedNetwork(
                        reactions=network.reactions,
                        seed_molecules=network.seed_molecules,
                        metadata=metadata,
                    )

                # With a molecule-only target, internal reactions can still
                # alter the symmetry and conservation-law profiles without
                # exceeding the molecule count. An exact reaction target has
                # no remaining slots, so a new randomized attempt is required.
                if target_reactions is not None:
                    break

            if target_reactions is not None and len(selected) >= target_reactions:
                break

            eligible = _eligible_indices(
                pool_size=len(pool),
                incident=incident,
                connected=connected,
                roots=roots,
                available=available,
                lhs_sets=lhs_sets,
                species_sets=species_sets,
                selected_indices=selected_indices,
                growth_mode=growth_mode,
            )
            if not eligible:
                break

            if len(eligible) > max_candidates_per_step:
                eligible = set(rng.sample(tuple(eligible), max_candidates_per_step))

            feasible: list[tuple[float, int]] = []
            for idx in eligible:
                pattern_name = candidate_patterns[idx]
                if (
                    pattern_targets is not None
                    and current_pattern_counts[pattern_name]
                    >= pattern_targets[pattern_name]
                ):
                    continue

                reaction_species = species_sets[idx]
                connected_after = connected | set(reaction_species)
                selected_count_after = len(selected) + 1

                if (
                    target_molecules is not None
                    and len(connected_after) > target_molecules
                ):
                    continue
                if (
                    target_reactions is not None
                    and selected_count_after > target_reactions
                ):
                    continue

                delta_molecules = len(connected_after) - len(connected)

                # If only a molecule target is requested, zero-growth reactions
                # do not help before the target has been reached.
                if (
                    target_reactions is None
                    and target_molecules is not None
                    and len(connected) < target_molecules
                    and delta_molecules == 0
                ):
                    continue

                if not _future_count_feasible(
                    connected_after=connected_after,
                    selected_count_after=selected_count_after,
                    required=required,
                    target_molecules=target_molecules,
                    target_reactions=target_reactions,
                    max_new_per_edge=max_new_per_edge,
                ):
                    continue

                score = _candidate_score(
                    idx=idx,
                    connected=connected,
                    connected_after=connected_after,
                    required=required,
                    selected_count=len(selected),
                    target_molecules=target_molecules,
                    target_reactions=target_reactions,
                    lhs_sets=lhs_sets,
                    rhs_sets=rhs_sets,
                    species_sets=species_sets,
                    rng=rng,
                )
                if pattern_targets is not None:
                    remaining = (
                        pattern_targets[pattern_name]
                        - current_pattern_counts[pattern_name]
                    )
                    target_for_pattern = max(1, pattern_targets[pattern_name])
                    score += 40.0 * (remaining / target_for_pattern)

                feasible.append((score, idx))

            if not feasible:
                break

            feasible.sort(reverse=True)
            shortlist = feasible[: min(top_k, len(feasible))]

            # Softmax choice: preserves restart diversity without frequently
            # selecting candidates whose count fit is much worse than the best.
            best_score = shortlist[0][0]
            temperature = 2.0
            weights = [
                math.exp((score - best_score) / temperature) for score, _ in shortlist
            ]
            chosen_idx = rng.choices(
                [idx for _, idx in shortlist],
                weights=weights,
                k=1,
            )[0]

            selected_indices.add(chosen_idx)
            chosen = pool[chosen_idx]
            selected.append(chosen)
            current_pattern_counts[candidate_patterns[chosen_idx]] += 1
            connected.update(species_sets[chosen_idx])
            if growth_mode == "forward":
                available.update(rhs_sets[chosen_idx])
                available.update(lhs_sets[chosen_idx])

    internal_to_base = sum(
        1 for reaction in pool if reaction.species.issubset(base_species)
    )
    diagnostics = {
        "base_molecules": len(base_species),
        "base_reactions": len(base),
        "raw_candidate_reactions": len(candidates),
        "cleaned_candidate_reactions": len(cleaned_candidates),
        "candidate_reactions": len(pool),
        "candidate_molecules": len(_species_of(pool)),
        "candidate_reactions_internal_to_base": internal_to_base,
        "target_molecules": target_molecules,
        "target_reactions": target_reactions,
        "attempts": attempts,
        "growth_mode": growth_mode,
        "reaction_pattern_targets": pattern_targets,
        "target_symmetry_orbits": target_symmetry_orbits,
        "target_symmetry_orbit_sizes": (
            list(normalized_orbit_sizes) if normalized_orbit_sizes is not None else None
        ),
        "exclude_coupled_symmetry": bool(exclude_coupled_symmetry),
        "target_isomer_relations": (
            list(normalized_isomer_range)
            if normalized_isomer_range is not None
            else None
        ),
        "target_oligomer_relations": (
            list(normalized_oligomer_range)
            if normalized_oligomer_range is not None
            else None
        ),
        "target_isomer_density_percent": (
            list(normalized_isomer_density_range)
            if normalized_isomer_density_range is not None
            else None
        ),
        "target_oligomer_density_percent": (
            list(normalized_oligomer_density_range)
            if normalized_oligomer_density_range is not None
            else None
        ),
        "rejected_symmetry_profiles": {
            str(list(profile)): count
            for profile, count in sorted(rejected_symmetry_profiles.items())
        },
        "rejected_coupled_symmetry_profiles": {
            str([list(orbit) for orbit in profile]): count
            for profile, count in sorted(rejected_coupled_symmetry_profiles.items())
        },
        "rejected_obligatory_relation_profiles": {
            str(list(profile)): count
            for profile, count in sorted(rejected_obligatory_relation_profiles.items())
        },
        "rejected_obligatory_density_profiles": {
            str(list(profile)): count
            for profile, count in sorted(rejected_obligatory_density_profiles.items())
        },
        "base_reaction_pattern_counts": {
            name: int(base_pattern_counts[name]) for name in REACTION_PATTERN_ORDER
        },
        "candidate_reaction_pattern_counts": analyse_reaction_patterns(pool)["counts"],
    }
    raise NetworkTargetError(
        "Could not find an exact connected subnetwork with the requested "
        f"counts. Diagnostics: {json.dumps(diagnostics, sort_keys=True)}. "
        "Increase max_shells/candidate_edge_limit/attempts, or relax one exact target."
    )


def _eligible_indices(
    *,
    pool_size: int,
    incident: Mapping[str, set[int]],
    connected: set[str],
    roots: set[str],
    available: set[str],
    lhs_sets: Sequence[frozenset[str]],
    species_sets: Sequence[frozenset[str]],
    selected_indices: set[int],
    growth_mode: str,
) -> set[int]:
    """Return currently selectable candidate-reaction indices.

    :param pool_size: Number of candidate reactions.
    :type pool_size: int
    :param incident: Molecule-to-candidate incidence index.
    :type incident: Mapping[str, set[int]]
    :param connected: Molecules already present in the selected network.
    :type connected: set[str]
    :param roots: Required seed molecules used before the first reaction.
    :type roots: set[str]
    :param available: Molecules currently available in forward-growth mode.
    :type available: set[str]
    :param lhs_sets: Reactant sets indexed by candidate reaction.
    :type lhs_sets: Sequence[frozenset[str]]
    :param species_sets: Full species sets indexed by candidate reaction.
    :type species_sets: Sequence[frozenset[str]]
    :param selected_indices: Candidate indices already selected.
    :type selected_indices: set[int]
    :param growth_mode: ``"forward"`` or ``"connected"``.
    :type growth_mode: str
    :return: Eligible candidate indices.
    :rtype: set[int]
    """
    anchor_species = connected if connected else roots
    if anchor_species:
        eligible: set[int] = set()
        for molecule in anchor_species:
            eligible.update(incident.get(molecule, ()))
    else:
        eligible = set(range(pool_size))

    eligible.difference_update(selected_indices)

    if growth_mode == "forward":
        eligible = {
            idx
            for idx in eligible
            if lhs_sets[idx].issubset(available)
            and (not connected or bool(species_sets[idx] & connected))
        }
    else:
        eligible = {
            idx
            for idx in eligible
            if not connected or bool(species_sets[idx] & connected)
        }

    return eligible


def _future_count_feasible(
    *,
    connected_after: set[str],
    selected_count_after: int,
    required: frozenset[str],
    target_molecules: Optional[int],
    target_reactions: Optional[int],
    max_new_per_edge: int,
) -> bool:
    """Check whether remaining exact-count targets are still reachable.

    :param connected_after: Molecules after a hypothetical reaction addition.
    :type connected_after: set[str]
    :param selected_count_after: Reaction count after the addition.
    :type selected_count_after: int
    :param required: Mandatory molecules.
    :type required: frozenset[str]
    :param target_molecules: Optional exact molecule target.
    :type target_molecules: Optional[int]
    :param target_reactions: Optional exact reaction target.
    :type target_reactions: Optional[int]
    :param max_new_per_edge: Maximum candidate species-set size.
    :type max_new_per_edge: int
    :return: Whether the target remains arithmetically feasible.
    :rtype: bool
    """
    missing_required = required - connected_after

    if target_molecules is not None:
        molecule_slots = target_molecules - len(connected_after)
        if molecule_slots < 0 or len(missing_required) > molecule_slots:
            return False

    if target_reactions is None:
        return True

    remaining_reaction_slots = target_reactions - selected_count_after
    if remaining_reaction_slots < 0:
        return False

    if target_molecules is not None:
        remaining_molecules = target_molecules - len(connected_after)
        if remaining_reaction_slots == 0:
            return remaining_molecules == 0 and not missing_required
        if remaining_molecules > remaining_reaction_slots * max_new_per_edge:
            return False
    elif remaining_reaction_slots == 0 and missing_required:
        return False

    return True


def _candidate_score(
    *,
    idx: int,
    connected: set[str],
    connected_after: set[str],
    required: frozenset[str],
    selected_count: int,
    target_molecules: Optional[int],
    target_reactions: Optional[int],
    lhs_sets: Sequence[frozenset[str]],
    rhs_sets: Sequence[frozenset[str]],
    species_sets: Sequence[frozenset[str]],
    rng: random.Random,
) -> float:
    """Score one candidate reaction for stochastic greedy selection.

    :param idx: Candidate reaction index.
    :type idx: int
    :param connected: Current selected molecule set.
    :type connected: set[str]
    :param connected_after: Molecule set after adding the candidate.
    :type connected_after: set[str]
    :param required: Mandatory molecules.
    :type required: frozenset[str]
    :param selected_count: Current reaction count.
    :type selected_count: int
    :param target_molecules: Optional exact molecule target.
    :type target_molecules: Optional[int]
    :param target_reactions: Optional exact reaction target.
    :type target_reactions: Optional[int]
    :param lhs_sets: Candidate reactant sets.
    :type lhs_sets: Sequence[frozenset[str]]
    :param rhs_sets: Candidate product sets.
    :type rhs_sets: Sequence[frozenset[str]]
    :param species_sets: Candidate full species sets.
    :type species_sets: Sequence[frozenset[str]]
    :param rng: Random-number generator used for tie-breaking noise.
    :type rng: random.Random
    :return: Candidate desirability score.
    :rtype: float
    """
    new_species = connected_after - connected
    delta = len(new_species)
    required_gain = len(new_species & required)
    overlap = len(species_sets[idx] & connected)
    new_products = len(rhs_sets[idx] - connected)

    score = 0.0
    score += 100.0 * required_gain
    score += 1.5 * overlap
    score += 0.5 * new_products

    if target_molecules is not None and target_reactions is not None:
        molecule_need = target_molecules - len(connected)
        reaction_need = target_reactions - selected_count
        desired_delta = molecule_need / max(1, reaction_need)
        score -= 12.0 * abs(delta - desired_delta)
        if molecule_need > 0 and delta == 0:
            score -= 4.0
        if molecule_need == 0 and delta == 0:
            score += 8.0
    elif target_molecules is not None:
        score += 8.0 * delta
    else:
        # Reaction-only target: mildly prefer expansion, but retain internal
        # reactions so a fixed molecule set can also be extended in edge count.
        score += 1.0 * min(delta, 2)

    # Prefer reactions whose left side already has several connected anchors.
    score += 0.75 * len(lhs_sets[idx] & connected)
    score += rng.uniform(-2.0, 2.0)
    return score


def _selection_complete(
    selected: Sequence[ConcreteReaction],
    connected: set[str],
    required: frozenset[str],
    target_molecules: Optional[int],
    target_reactions: Optional[int],
    *,
    current_pattern_counts: Optional[Mapping[str, int]] = None,
    pattern_targets: Optional[Mapping[str, int]] = None,
    strict_pattern_counts: bool = True,
) -> bool:
    """Return whether all required molecules and exact targets are satisfied.

    :param selected: Currently selected reactions.
    :type selected: Sequence[ConcreteReaction]
    :param connected: Molecules in the current connected network.
    :type connected: set[str]
    :param required: Mandatory molecules.
    :type required: frozenset[str]
    :param target_molecules: Optional exact molecule target.
    :type target_molecules: Optional[int]
    :param target_reactions: Optional exact reaction target.
    :type target_reactions: Optional[int]
    :return: Whether selection is complete.
    :rtype: bool
    """
    if required - connected:
        return False
    if pattern_targets is not None and strict_pattern_counts:
        observed = current_pattern_counts or {}
        if any(
            int(observed.get(name, 0)) != int(pattern_targets[name])
            for name in REACTION_PATTERN_ORDER
        ):
            return False
    return _targets_satisfied(
        len(connected), len(selected), target_molecules, target_reactions
    )


def _targets_satisfied(
    n_molecules: int,
    n_reactions: int,
    target_molecules: Optional[int],
    target_reactions: Optional[int],
) -> bool:
    """Compare observed counts with optional exact targets.

    :param n_molecules: Observed number of molecules.
    :type n_molecules: int
    :param n_reactions: Observed number of reactions.
    :type n_reactions: int
    :param target_molecules: Optional exact molecule target.
    :type target_molecules: Optional[int]
    :param target_reactions: Optional exact reaction target.
    :type target_reactions: Optional[int]
    :return: Whether all specified targets are satisfied.
    :rtype: bool
    """
    return (target_molecules is None or n_molecules == target_molecules) and (
        target_reactions is None or n_reactions == target_reactions
    )


# ---------------------------------------------------------------------------
# Public generate / extend entry points
# ---------------------------------------------------------------------------


def generate_mod_network(  # noqa: C901
    seed_molecules: Sequence[str],
    rules: Sequence[Any],
    *,
    target_molecules: Optional[int] = None,
    target_reactions: Optional[int] = None,
    max_shells: int = 5,
    max_atoms: Optional[int] = None,
    max_carbons: Optional[int] = None,
    candidate_edge_limit: Optional[int] = None,
    derivation_filter: Optional[Callable[[Any], bool]] = None,
    growth_mode: str = "forward",
    attempts: int = 500,
    random_seed: int = 0,
    verbosity: int = 0,
    canonicalize: bool = True,
    output_mode: str = "selected",
    selection_scope: str = "seeded",
    reaction_pattern_ratios: Optional[Sequence[float] | Mapping[str, float]] = None,
    strict_pattern_counts: bool = True,
    target_symmetry_orbits: Optional[int] = None,
    target_symmetry_orbit_sizes: Optional[Sequence[int]] = None,
    exclude_coupled_symmetry: bool = True,
    target_isomer_relations: Optional[Sequence[int]] = None,
    target_oligomer_relations: Optional[Sequence[int]] = None,
    target_isomer_density_percent: Optional[Sequence[float]] = None,
    target_oligomer_density_percent: Optional[Sequence[float]] = None,
) -> SelectedNetwork | tuple[SelectedNetwork, SelectedNetwork]:
    """Generate a network from seeds and MØD rules.

    The function supports three output modes:

    - ``"selected"``: select an exact connected subnetwork satisfying
      ``target_molecules`` and/or ``target_reactions``. This is the default and
      preserves the previous return type.
    - ``"all"``: return every unique non-identity concrete reaction produced
      within ``max_shells`` after applying the configured expansion filters.
      No exact-size selection is performed.
    - ``"both"``: return ``(selected_network, full_network)`` from the same
      MØD expansion, avoiding a second expensive derivation-graph build.

    Exact-size selection supports two scopes:

    - ``"seeded"``: every canonical seed molecule is mandatory in the selected
      network. This preserves the previous behavior.
    - ``"any_connected"``: seed molecules are used only to build the MØD
      derivation graph. The returned subnetwork may start from any retained
      reaction and may omit any or all seed molecules. This mode allows targets
      smaller than the number of molecules already present after the first MØD
      shell. The selected network is still connected and every returned molecule
      occurs in at least one selected reaction.

    In ``all`` and ``both`` modes, ``full_network.molecules`` contains all
    molecules participating in retained unique non-identity reactions. Every
    MØD DG molecule vertex, including inactive or isolated vertices, is stored
    in ``full_network.metadata["dg_molecules"]``.

    Duplicate hyperedges such as ``A+B>>C+D`` and ``B+A>>D+C`` are merged,
    identity reactions such as ``A+B>>A+B`` are removed, and rule identifiers
    from merged hyperedges are combined.

    :param seed_molecules: Initial molecule SMILES.
    :type seed_molecules: Sequence[str]
    :param rules: MØD rule objects used for derivation-graph expansion.
    :type rules: Sequence[Any]
    :param target_molecules: Optional exact molecule count for ``selected`` or
        ``both`` mode.
    :type target_molecules: Optional[int]
    :param target_reactions: Optional exact reaction count for ``selected`` or
        ``both`` mode.
    :type target_reactions: Optional[int]
    :param max_shells: Maximum number of repeated MØD expansion shells.
    :type max_shells: int
    :param max_atoms: Optional product-graph atom limit.
    :type max_atoms: Optional[int]
    :param max_carbons: Optional product carbon-count limit.
    :type max_carbons: Optional[int]
    :param candidate_edge_limit: Optional approximate accepted-derivation limit.
        Set this to ``None`` to avoid truncating the expansion when requesting
        all reactions from ``max_shells``.
    :type candidate_edge_limit: Optional[int]
    :param derivation_filter: Optional additional MØD derivation predicate.
    :type derivation_filter: Optional[Callable[[Any], bool]]
    :param growth_mode: Exact-selection mode, ``"forward"`` or
        ``"connected"``. It is unused in ``all`` mode.
    :type growth_mode: str
    :param attempts: Number of randomized exact-selection restarts. It is unused
        in ``all`` mode.
    :type attempts: int
    :param random_seed: Random seed used by the exact selector.
    :type random_seed: int
    :param verbosity: MØD execution verbosity.
    :type verbosity: int
    :param canonicalize: Whether to canonicalize and clean reactions before
        counting, selection, and output.
    :type canonicalize: bool
    :param output_mode: Output mode: ``"selected"``, ``"all"``, or
        ``"both"``.
    :type output_mode: str
    :param selection_scope: Scope used for exact-size selection. Use
        ``"seeded"`` to require every seed molecule, or ``"any_connected"``
        to select an arbitrary connected subnetwork from the full cleaned MØD
        derivation graph. It is unused in ``all`` mode.
    :type selection_scope: str
    :param target_symmetry_orbits: Optional exact number of independently
        permutable species blocks in the selected abstract network.
    :type target_symmetry_orbits: Optional[int]
    :param target_symmetry_orbit_sizes: Optional exact selected-network
        independent-block size profile, such as ``(2, 2)``.
    :type target_symmetry_orbit_sizes: Optional[Sequence[int]]
    :param exclude_coupled_symmetry: When symmetry control is active, reject
        selected networks containing non-pure coupled automorphism orbits.
    :type exclude_coupled_symmetry: bool
    :param target_isomer_relations: Optional strict open interval for
        obligatory isomer relations, e.g. ``(50, 80)`` for ``50 < n < 80``.
    :type target_isomer_relations: Optional[Sequence[int]]
    :param target_oligomer_relations: Optional strict open interval for
        obligatory oligomer relations.
    :type target_oligomer_relations: Optional[Sequence[int]]
    :param target_isomer_density_percent: Optional strict open interval for
        obligatory isomer-relation density, expressed as a percentage of all
        unordered entity pairs.
    :type target_isomer_density_percent: Optional[Sequence[float]]
    :param target_oligomer_density_percent: Optional strict open interval for
        obligatory oligomer-relation density, expressed as a percentage of all
        unordered entity pairs.
    :type target_oligomer_density_percent: Optional[Sequence[float]]
    :return: A selected network, the full expanded network, or a tuple
        ``(selected_network, full_network)`` according to ``output_mode``.
    :rtype: SelectedNetwork | tuple[SelectedNetwork, SelectedNetwork]
    :raises ValueError: If the output mode is invalid, exact targets are missing
        in a mode that requires selection, or exact targets are supplied in
        ``all`` mode.
    :raises NetworkTargetError: If an exact requested subnetwork cannot be
        selected.
    :raises ImportError: If PyMØD is unavailable.
    """
    output_mode = str(output_mode).strip().lower()
    if output_mode not in {"selected", "all", "both"}:
        raise ValueError("output_mode must be 'selected', 'all', or 'both'")

    selection_scope = str(selection_scope).strip().lower()
    if selection_scope not in {"seeded", "any_connected"}:
        raise ValueError("selection_scope must be 'seeded' or 'any_connected'")

    if reaction_pattern_ratios is not None and target_reactions is None:
        raise ValueError(
            "target_reactions is required when reaction_pattern_ratios is set"
        )
    if output_mode == "all" and reaction_pattern_ratios is not None:
        raise ValueError(
            "reaction_pattern_ratios controls selected subnetworks only; "
            "use output_mode='selected' or 'both'"
        )
    if output_mode == "all" and (
        target_symmetry_orbits is not None
        or target_symmetry_orbit_sizes is not None
        or target_isomer_relations is not None
        or target_oligomer_relations is not None
        or target_isomer_density_percent is not None
        or target_oligomer_density_percent is not None
    ):
        raise ValueError(
            "symmetry and obligatory-relation targets control selected "
            "subnetworks only; "
            "use output_mode='selected' or 'both'"
        )

    if output_mode in {"selected", "both"}:
        if target_molecules is None and target_reactions is None:
            raise ValueError(
                "Specify target_molecules and/or target_reactions when "
                f"output_mode={output_mode!r}"
            )
    elif target_molecules is not None or target_reactions is not None:
        raise ValueError(
            "target_molecules and target_reactions are not used when "
            "output_mode='all'; omit both targets or use output_mode='both'"
        )

    target_symmetry_orbits, normalized_orbit_sizes = _normalize_symmetry_targets(
        target_symmetry_orbits,
        target_symmetry_orbit_sizes,
    )
    target_symmetry_orbit_sizes = normalized_orbit_sizes
    target_isomer_relations = _normalize_open_relation_range(
        target_isomer_relations,
        name="target_isomer_relations",
    )
    target_oligomer_relations = _normalize_open_relation_range(
        target_oligomer_relations,
        name="target_oligomer_relations",
    )
    target_isomer_density_percent = _normalize_open_density_range(
        target_isomer_density_percent,
        name="target_isomer_density_percent",
    )
    target_oligomer_density_percent = _normalize_open_density_range(
        target_oligomer_density_percent,
        name="target_oligomer_density_percent",
    )

    dg, canonical_seeds, candidates = expand_mod_candidate_dg(
        seed_molecules,
        rules,
        max_shells=max_shells,
        max_atoms=max_atoms,
        max_carbons=max_carbons,
        candidate_edge_limit=candidate_edge_limit,
        derivation_filter=derivation_filter,
        verbosity=verbosity,
    )

    cleaned_candidates = clean_concrete_reactions(
        candidates,
        canonicalize=canonicalize,
        drop_identity_reactions=True,
    )
    dg_molecules = extract_molecules_from_dg(
        dg,
        canonicalize=canonicalize,
    )
    participating_molecules = _species_of(cleaned_candidates)
    isolated_dg_molecules = tuple(
        sorted(set(dg_molecules) - set(participating_molecules))
    )

    try:
        raw_dg_edges = len(tuple(dg.edges))
    except Exception:
        raw_dg_edges = None

    full_metadata: dict[str, Any] = {
        "operation": "generate",
        "output_mode": "all",
        "max_shells": int(max_shells),
        "raw_dg_edges": raw_dg_edges,
        "raw_extracted_reactions": len(candidates),
        "unique_non_identity_reactions": len(cleaned_candidates),
        "reaction_participating_molecules": len(participating_molecules),
        "n_dg_molecules": len(dg_molecules),
        "dg_molecules": list(dg_molecules),
        "isolated_dg_molecules": list(isolated_dg_molecules),
        "candidate_edge_limit": candidate_edge_limit,
        "max_atoms": max_atoms,
        "max_carbons": max_carbons,
    }
    full_network = SelectedNetwork(
        reactions=cleaned_candidates,
        seed_molecules=canonical_seeds,
        metadata=full_metadata,
    )

    if output_mode == "all":
        return full_network

    required_for_selection: tuple[str, ...]
    effective_growth_mode: str

    if selection_scope == "seeded":
        required_for_selection = canonical_seeds
        effective_growth_mode = growth_mode
    else:
        # The seed set controls only MØD expansion. Starting from an arbitrary
        # retained reaction is necessary when the desired subnetwork is smaller
        # than the first-shell molecule set. Incremental incidence overlap then
        # guarantees that the selected reaction hypergraph remains connected.
        required_for_selection = ()
        effective_growth_mode = "connected"

    selected = select_connected_subnetwork(
        cleaned_candidates,
        target_molecules=target_molecules,
        target_reactions=target_reactions,
        required_molecules=required_for_selection,
        growth_mode=effective_growth_mode,
        attempts=attempts,
        random_seed=random_seed,
        canonicalize=False,
        reaction_pattern_ratios=reaction_pattern_ratios,
        strict_pattern_counts=strict_pattern_counts,
        target_symmetry_orbits=target_symmetry_orbits,
        target_symmetry_orbit_sizes=target_symmetry_orbit_sizes,
        exclude_coupled_symmetry=exclude_coupled_symmetry,
        target_isomer_relations=target_isomer_relations,
        target_oligomer_relations=target_oligomer_relations,
        target_isomer_density_percent=target_isomer_density_percent,
        target_oligomer_density_percent=target_oligomer_density_percent,
    )
    selected_metadata = {
        **dict(selected.metadata),
        "operation": "generate",
        "output_mode": "selected",
        "selection_scope": selection_scope,
        "requested_growth_mode": growth_mode,
        "effective_growth_mode": effective_growth_mode,
        "required_seed_molecules": list(required_for_selection),
        "max_shells": int(max_shells),
        "expanded_molecules": full_network.n_molecules,
        "expanded_reactions": full_network.n_reactions,
        "n_dg_molecules": len(dg_molecules),
        "isolated_dg_molecules": list(isolated_dg_molecules),
        "reaction_pattern_ratios": (
            dict(normalize_reaction_pattern_ratios(reaction_pattern_ratios))
            if reaction_pattern_ratios is not None
            else None
        ),
        "reaction_pattern_analysis": analyse_reaction_patterns(selected.reactions),
    }
    selected_network = SelectedNetwork(
        reactions=selected.reactions,
        seed_molecules=canonical_seeds,
        metadata=selected_metadata,
    )

    if output_mode == "both":
        return selected_network, full_network
    return selected_network


def extend_mod_network(
    original_network: SelectedNetwork | Sequence[ConcreteReaction] | Sequence[str],
    rules: Sequence[Any],
    *,
    target_molecules: Optional[int] = None,
    target_reactions: Optional[int] = None,
    max_shells: int = 4,
    max_atoms: Optional[int] = None,
    max_carbons: Optional[int] = None,
    candidate_edge_limit: Optional[int] = None,
    derivation_filter: Optional[Callable[[Any], bool]] = None,
    growth_mode: str = "forward",
    attempts: int = 500,
    random_seed: int = 0,
    verbosity: int = 0,
    canonicalize: bool = True,
    reaction_pattern_ratios: Optional[Sequence[float] | Mapping[str, float]] = None,
    strict_pattern_counts: bool = True,
    target_symmetry_orbits: Optional[int] = None,
    target_symmetry_orbit_sizes: Optional[Sequence[int]] = None,
    exclude_coupled_symmetry: bool = True,
    target_isomer_relations: Optional[Sequence[int]] = None,
    target_oligomer_relations: Optional[Sequence[int]] = None,
    target_isomer_density_percent: Optional[Sequence[float]] = None,
    target_oligomer_density_percent: Optional[Sequence[float]] = None,
) -> SelectedNetwork:
    """Extend an existing connected network to exact target counts.

    Every original reaction remains mandatory. Setting ``target_molecules`` to
    the original molecule count therefore permits only additional reactions
    internal to the original molecule set. A larger molecule target allows new
    molecules to be introduced through connected rule applications.

    :param original_network: Existing selected network, concrete reactions, or
        concrete reaction SMILES strings.
    :type original_network: SelectedNetwork | Sequence[ConcreteReaction] | Sequence[str]
    :param rules: MØD rule objects used to expand from all original molecules.
    :type rules: Sequence[Any]
    :param target_molecules: Optional exact final molecule count.
    :type target_molecules: Optional[int]
    :param target_reactions: Optional exact final reaction count.
    :type target_reactions: Optional[int]
    :param max_shells: Maximum MØD expansion shells.
    :type max_shells: int
    :param max_atoms: Optional product-graph atom limit.
    :type max_atoms: Optional[int]
    :param max_carbons: Optional product carbon-count limit.
    :type max_carbons: Optional[int]
    :param candidate_edge_limit: Optional approximate accepted-derivation limit.
    :type candidate_edge_limit: Optional[int]
    :param derivation_filter: Optional extra MØD derivation predicate.
    :type derivation_filter: Optional[Callable[[Any], bool]]
    :param growth_mode: Selection mode, ``"forward"`` or ``"connected"``.
    :type growth_mode: str
    :param attempts: Number of randomized selection restarts.
    :type attempts: int
    :param random_seed: Random seed used by the selector.
    :type random_seed: int
    :param verbosity: MØD execution verbosity.
    :type verbosity: int
    :param canonicalize: Whether to canonicalize and clean both the original
        and generated reactions before exact target counting.
    :type canonicalize: bool
    :param target_symmetry_orbits: Optional exact number of independently
        permutable species blocks in the extended abstract network.
    :type target_symmetry_orbits: Optional[int]
    :param target_symmetry_orbit_sizes: Optional exact extended-network
        independent-block size profile, such as ``(2, 2)``.
    :type target_symmetry_orbit_sizes: Optional[Sequence[int]]
    :param exclude_coupled_symmetry: When symmetry control is active, reject
        extended networks containing non-pure coupled automorphism orbits.
    :type exclude_coupled_symmetry: bool
    :param target_isomer_relations: Optional strict open interval for
        obligatory isomer relations.
    :type target_isomer_relations: Optional[Sequence[int]]
    :param target_oligomer_relations: Optional strict open interval for
        obligatory oligomer relations.
    :type target_oligomer_relations: Optional[Sequence[int]]
    :param target_isomer_density_percent: Optional strict open interval for
        obligatory isomer-relation density as a percentage of all unordered
        entity pairs.
    :type target_isomer_density_percent: Optional[Sequence[float]]
    :param target_oligomer_density_percent: Optional strict open interval for
        obligatory oligomer-relation density as a percentage of all unordered
        entity pairs.
    :type target_oligomer_density_percent: Optional[Sequence[float]]
    :return: Extended exact connected network.
    :rtype: SelectedNetwork
    :raises ValueError: If targets are below original counts or inputs are invalid.
    :raises NetworkTargetError: If the exact extension cannot be selected.
    :raises ImportError: If PyMØD is unavailable.
    """

    raw_base = coerce_network(original_network)
    base = SelectedNetwork(
        reactions=clean_concrete_reactions(
            raw_base.reactions,
            canonicalize=canonicalize,
            drop_identity_reactions=True,
        ),
        seed_molecules=tuple(
            _canonicalize_molecule(x) if canonicalize else str(x).strip()
            for x in raw_base.seed_molecules
        ),
        metadata=dict(raw_base.metadata),
    )
    if not base.reactions:
        raise ValueError(
            "The original network contains no non-identity unique reactions "
            "after canonicalization and cleaning"
        )
    base.validate()

    if target_molecules is None and target_reactions is None:
        raise ValueError("Specify target_molecules and/or target_reactions")

    if target_molecules is not None and target_molecules < base.n_molecules:
        raise ValueError("target_molecules cannot be below the original count")
    if target_reactions is not None and target_reactions < base.n_reactions:
        raise ValueError("target_reactions cannot be below the original count")

    target_symmetry_orbits, normalized_orbit_sizes = _normalize_symmetry_targets(
        target_symmetry_orbits,
        target_symmetry_orbit_sizes,
    )
    target_symmetry_orbit_sizes = normalized_orbit_sizes
    target_isomer_relations = _normalize_open_relation_range(
        target_isomer_relations,
        name="target_isomer_relations",
    )
    target_oligomer_relations = _normalize_open_relation_range(
        target_oligomer_relations,
        name="target_oligomer_relations",
    )
    target_isomer_density_percent = _normalize_open_density_range(
        target_isomer_density_percent,
        name="target_isomer_density_percent",
    )
    target_oligomer_density_percent = _normalize_open_density_range(
        target_oligomer_density_percent,
        name="target_oligomer_density_percent",
    )

    _, canonical_base_molecules, candidates = expand_mod_candidate_dg(
        base.molecules,
        rules,
        max_shells=max_shells,
        max_atoms=max_atoms,
        max_carbons=max_carbons,
        candidate_edge_limit=candidate_edge_limit,
        derivation_filter=derivation_filter,
        verbosity=verbosity,
    )

    network = select_connected_subnetwork(
        candidates,
        target_molecules=target_molecules,
        target_reactions=target_reactions,
        required_molecules=canonical_base_molecules,
        base_reactions=base.reactions,
        growth_mode=growth_mode,
        attempts=attempts,
        random_seed=random_seed,
        canonicalize=canonicalize,
        reaction_pattern_ratios=reaction_pattern_ratios,
        strict_pattern_counts=strict_pattern_counts,
        target_symmetry_orbits=target_symmetry_orbits,
        target_symmetry_orbit_sizes=target_symmetry_orbit_sizes,
        exclude_coupled_symmetry=exclude_coupled_symmetry,
        target_isomer_relations=target_isomer_relations,
        target_oligomer_relations=target_oligomer_relations,
        target_isomer_density_percent=target_isomer_density_percent,
        target_oligomer_density_percent=target_oligomer_density_percent,
    )
    metadata = {
        **dict(base.metadata),
        **dict(network.metadata),
        "operation": "extend",
        "original_raw_molecules": raw_base.n_molecules,
        "original_raw_reactions": raw_base.n_reactions,
        "original_molecules": base.n_molecules,
        "original_reactions": base.n_reactions,
        "max_shells": max_shells,
        "reaction_pattern_ratios": (
            dict(normalize_reaction_pattern_ratios(reaction_pattern_ratios))
            if reaction_pattern_ratios is not None
            else None
        ),
        "reaction_pattern_analysis": analyse_reaction_patterns(network.reactions),
    }
    return SelectedNetwork(
        reactions=network.reactions,
        seed_molecules=base.seed_molecules or base.molecules,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Parsing, validation, and SynDOKU conversion helpers
# ---------------------------------------------------------------------------


def parse_concrete_reaction(
    reaction_smiles: str,
    *,
    canonicalizer: Optional[Callable[[str], str]] = None,
) -> ConcreteReaction:
    """Parse a dot-separated concrete reaction SMILES string.

    Dot is used as the molecule separator because ``+`` may occur in charged
    SMILES.

    :param reaction_smiles: Reaction text such as ``mol1.mol2>>mol3``.
    :type reaction_smiles: str
    :param canonicalizer: Optional molecule canonicalization callable.
    :type canonicalizer: Optional[Callable[[str], str]]
    :return: Parsed concrete reaction.
    :rtype: ConcreteReaction
    :raises ValueError: If the reaction is malformed or has an empty side.
    """

    text = str(reaction_smiles).strip()
    if ">>" not in text:
        raise ValueError(f"Invalid concrete reaction: {reaction_smiles!r}")
    left, right = text.split(">>", 1)
    lhs = [part.strip() for part in left.split(".") if part.strip()]
    rhs = [part.strip() for part in right.split(".") if part.strip()]
    if not lhs or not rhs:
        raise ValueError("Concrete reaction must have non-empty lhs and rhs")
    if canonicalizer is not None:
        lhs = [canonicalizer(x) for x in lhs]
        rhs = [canonicalizer(x) for x in rhs]
    return ConcreteReaction(lhs=tuple(sorted(lhs)), rhs=tuple(sorted(rhs)))


def coerce_network(
    value: SelectedNetwork | Sequence[ConcreteReaction] | Sequence[str],
) -> SelectedNetwork:
    """Normalize supported network inputs to :class:`SelectedNetwork`.

    Concrete reaction strings are canonicalized with MØD before conversion.

    :param value: Existing network or sequence of concrete reactions.
    :type value: SelectedNetwork | Sequence[ConcreteReaction] | Sequence[str]
    :return: Normalized selected network.
    :rtype: SelectedNetwork
    :raises TypeError: If a sequence item has an unsupported type.
    :raises ImportError: If string reactions require MØD canonicalization but
        PyMØD is unavailable.
    """
    if isinstance(value, SelectedNetwork):
        return value

    reactions: list[ConcreteReaction] = []
    for item in value:
        if isinstance(item, ConcreteReaction):
            reactions.append(item)
        elif isinstance(item, str):
            reactions.append(
                parse_concrete_reaction(item, canonicalizer=canonicalize_with_mod)
            )
        else:
            raise TypeError(
                "original_network must contain ConcreteReaction objects or "
                f"concrete reaction strings, got {type(item).__name__}"
            )
    return SelectedNetwork(reactions=tuple(reactions))


def network_from_syndoku_example(
    data: Mapping[str, Any],
    *,
    example_index: int = 0,
    canonicalize: bool = True,
) -> SelectedNetwork:
    """Resolve a SynDOKU abstract example through its ground-truth mapping.

    :param data: SynDOKU benchmark mapping containing an ``examples`` list.
    :type data: Mapping[str, Any]
    :param example_index: Index of the example to resolve.
    :type example_index: int
    :param canonicalize: Whether ground-truth SMILES are canonicalized by MØD.
    :type canonicalize: bool
    :return: Concrete selected network reconstructed from abstract reactions.
    :rtype: SelectedNetwork
    :raises ValueError: If required benchmark fields are missing or malformed.
    :raises TypeError: If the selected example is not a mapping.
    :raises IndexError: If ``example_index`` is outside the examples list.
    """

    examples = data.get("examples")
    if not isinstance(examples, Sequence) or not examples:
        raise ValueError("Expected a non-empty 'examples' list")
    example = examples[example_index]
    if not isinstance(example, Mapping):
        raise TypeError("Example must be a mapping")

    ground_truth = example.get("ground_truth")
    if not isinstance(ground_truth, Mapping):
        raise ValueError("ground_truth must map abstract letters to SMILES")

    canonicalizer = canonicalize_with_mod if canonicalize else (lambda x: str(x))
    mapping = {
        str(letter): canonicalizer(str(smiles))
        for letter, smiles in ground_truth.items()
    }

    reactions = tuple(
        _resolve_abstract_reaction(str(text), mapping)
        for text in (example.get("network") or {}).get("reactions", ())
    )
    return SelectedNetwork(
        reactions=reactions,
        seed_molecules=tuple(
            canonicalizer(str(x)) for x in example.get("seed_molecules", ())
        ),
        metadata={"source": "syndoku_example", "example_index": example_index},
    )


def validate_concrete_network(  # noqa: C901
    reactions: Sequence[ConcreteReaction],
    *,
    target_molecules: Optional[int] = None,
    target_reactions: Optional[int] = None,
    required_molecules: Iterable[str] = (),
) -> None:
    """Validate exact counts, molecule coverage, and incidence connectivity.

    Network connectivity is tested on the species projection of the bipartite
    species-reaction incidence graph. Because species are derived exclusively
    from reaction incidence, every returned molecule necessarily participates
    in at least one reaction.

    :param reactions: Concrete reactions forming the network.
    :type reactions: Sequence[ConcreteReaction]
    :param target_molecules: Optional exact required molecule count.
    :type target_molecules: Optional[int]
    :param target_reactions: Optional exact required reaction count.
    :type target_reactions: Optional[int]
    :param required_molecules: Molecules that must participate in the network.
    :type required_molecules: Iterable[str]
    :return: ``None``.
    :rtype: None
    :raises ValueError: If the network is empty, disconnected, misses a required
        molecule, or violates an exact target count.
    """

    if not reactions:
        raise ValueError("The network contains no reactions")

    species = _species_of(reactions)
    required = set(str(x) for x in required_molecules)

    if target_molecules is not None and len(species) != target_molecules:
        raise ValueError(f"Expected {target_molecules} molecules, found {len(species)}")
    if target_reactions is not None and len(reactions) != target_reactions:
        raise ValueError(
            f"Expected {target_reactions} reactions, found {len(reactions)}"
        )
    if not required.issubset(species):
        missing = sorted(required - species)
        raise ValueError(f"Required molecules are not used: {missing}")

    # Species projection of the bipartite incidence graph. Connecting all
    # species within each hyperedge is equivalent for component testing.
    adjacency: dict[str, set[str]] = {molecule: set() for molecule in species}
    for reaction in reactions:
        involved = tuple(reaction.species)
        if not involved:
            raise ValueError("Reaction with no involved molecules")
        anchor = involved[0]
        for molecule in involved[1:]:
            adjacency[anchor].add(molecule)
            adjacency[molecule].add(anchor)

    start = next(iter(species))
    visited = {start}
    stack = [start]
    while stack:
        current = stack.pop()
        for neighbor in adjacency[current]:
            if neighbor not in visited:
                visited.add(neighbor)
                stack.append(neighbor)

    if visited != species:
        components = _connected_components(adjacency)
        raise ValueError(
            "Network is disconnected; component sizes are "
            f"{sorted((len(c) for c in components), reverse=True)}"
        )

    # Every molecule is obtained from reaction incidence itself, so coverage is
    # explicit rather than inferred from an external spool.
    participation = Counter()
    for reaction in reactions:
        for molecule in reaction.species:
            participation[molecule] += 1
    unused = sorted(molecule for molecule in species if participation[molecule] == 0)
    if unused:
        raise ValueError(f"Molecules with zero reaction participation: {unused}")


def _connected_components(adjacency: Mapping[str, set[str]]) -> list[set[str]]:
    """Compute connected components of an undirected adjacency mapping.

    :param adjacency: Node-to-neighbor mapping.
    :type adjacency: Mapping[str, set[str]]
    :return: Connected node sets.
    :rtype: list[set[str]]
    """
    remaining = set(adjacency)
    components: list[set[str]] = []
    while remaining:
        start = next(iter(remaining))
        component = {start}
        stack = [start]
        remaining.remove(start)
        while stack:
            current = stack.pop()
            for neighbor in adjacency[current]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.add(neighbor)
                    stack.append(neighbor)
        components.append(component)
    return components


def clean_concrete_reactions(
    reactions: Iterable[ConcreteReaction],
    *,
    canonicalize: bool = True,
    drop_identity_reactions: bool = True,
) -> tuple[ConcreteReaction, ...]:
    """Canonicalize, remove identities, and deduplicate concrete reactions.

    Reactant and product order is ignored within each side, while reaction
    direction and stoichiometric multiplicity are preserved. Duplicate
    reactions have their rule identifiers merged.

    :param reactions: Concrete reactions to clean.
    :type reactions: Iterable[ConcreteReaction]
    :param canonicalize: Whether to canonicalize every molecule SMILES before
        identity and duplicate checks.
    :type canonicalize: bool
    :param drop_identity_reactions: Whether to remove reactions whose canonical
        reactant and product multisets are equal.
    :type drop_identity_reactions: bool
    :return: Deterministically sorted unique non-identity reactions.
    :rtype: tuple[ConcreteReaction, ...]
    """
    by_key: dict[tuple[tuple[str, ...], tuple[str, ...]], ConcreteReaction] = {}

    for reaction in reactions:
        if canonicalize:
            lhs = tuple(sorted(_canonicalize_molecule(x) for x in reaction.lhs))
            rhs = tuple(sorted(_canonicalize_molecule(x) for x in reaction.rhs))
        else:
            lhs = tuple(sorted(str(x).strip() for x in reaction.lhs))
            rhs = tuple(sorted(str(x).strip() for x in reaction.rhs))

        if not lhs or not rhs:
            continue
        if drop_identity_reactions and lhs == rhs:
            continue

        key = (lhs, rhs)
        previous = by_key.get(key)
        if previous is None:
            by_key[key] = ConcreteReaction(
                lhs=lhs,
                rhs=rhs,
                rule_ids=tuple(sorted(set(reaction.rule_ids))),
                dg_edge_id=reaction.dg_edge_id,
            )
            continue

        by_key[key] = ConcreteReaction(
            lhs=previous.lhs,
            rhs=previous.rhs,
            rule_ids=tuple(sorted(set(previous.rule_ids) | set(reaction.rule_ids))),
            dg_edge_id=previous.dg_edge_id,
        )

    return tuple(sorted(by_key.values(), key=lambda reaction: reaction.key))


def _species_of(reactions: Iterable[ConcreteReaction]) -> set[str]:
    """Collect all distinct molecules occurring in reactions.

    :param reactions: Concrete reactions.
    :type reactions: Iterable[ConcreteReaction]
    :return: Distinct molecule strings.
    :rtype: set[str]
    """
    species: set[str] = set()
    for reaction in reactions:
        species.update(reaction.species)
    return species


def _parse_abstract_side(side: str) -> list[tuple[int, str]]:
    """Parse an abstract reaction side into coefficient-letter pairs.

    :param side: Abstract side such as ``2A+B``.
    :type side: str
    :return: Parsed ``(coefficient, letter)`` pairs.
    :rtype: list[tuple[int, str]]
    :raises ValueError: If a term contains no species label.
    """
    terms: list[tuple[int, str]] = []
    for raw in side.split("+"):
        token = raw.strip()
        if not token:
            continue
        i = 0
        while i < len(token) and token[i].isdigit():
            i += 1
        coeff = int(token[:i]) if i else 1
        letter = token[i:]
        if not letter:
            raise ValueError(f"Missing abstract species in term {token!r}")
        terms.append((coeff, letter))
    return terms


def _resolve_abstract_reaction(
    reaction_text: str,
    ground_truth: Mapping[str, str],
) -> ConcreteReaction:
    """Resolve an abstract reaction through a ground-truth molecule mapping.

    :param reaction_text: Abstract reaction text.
    :type reaction_text: str
    :param ground_truth: Abstract-letter to concrete-molecule mapping.
    :type ground_truth: Mapping[str, str]
    :return: Resolved concrete reaction.
    :rtype: ConcreteReaction
    :raises ValueError: If the reaction text is malformed.
    :raises KeyError: If an abstract species has no ground-truth molecule.
    """
    if ">>" not in reaction_text:
        raise ValueError(f"Invalid abstract reaction: {reaction_text!r}")
    left, right = reaction_text.replace(" ", "").split(">>", 1)

    def expand(side: str) -> tuple[str, ...]:
        """Expand one abstract side to a concrete molecule multiset.

        :param side: Abstract side text.
        :type side: str
        :return: Sorted concrete molecules with repeated stoichiometric entries.
        :rtype: tuple[str, ...]
        :raises KeyError: If a species is absent from ``ground_truth``.
        """
        values: list[str] = []
        for coeff, letter in _parse_abstract_side(side):
            if letter not in ground_truth:
                raise KeyError(f"No ground-truth molecule for letter {letter!r}")
            values.extend([ground_truth[letter]] * coeff)
        return tuple(sorted(values))

    return ConcreteReaction(lhs=expand(left), rhs=expand(right))


__all__ = [
    "AbstractedNetwork",
    "ConcreteReaction",
    "SelectedNetwork",
    "NetworkTargetError",
    "abstract_reactions",
    "process_reactions",
    "analyse_reaction_patterns",
    "analyse_symmetry_orbits",
    "analyse_obligatory_relations",
    "clean_concrete_reactions",
    "canonicalize_with_mod",
    "expand_mod_candidate_dg",
    "extract_reactions_from_dg",
    "select_connected_subnetwork",
    "generate_mod_network",
    "extend_mod_network",
    "parse_concrete_reaction",
    "coerce_network",
    "network_from_syndoku_example",
    "validate_concrete_network",
]
