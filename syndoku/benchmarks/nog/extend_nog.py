"""Add reactions to a NOG benchmark while keeping its molecule set fixed.

The input must be a SynDOKU benchmark JSON with a ``ground_truth`` mapping.
All original reactions are retained.  New reactions are generated with the
NOG MØD rules, but only reactions involving the original molecules can be
selected.

Examples:

    python -m syndoku.benchmarks.nog.extend_nog \
        data/nog/network_with_alternative_solutions.json \
        --target-reactions 63 84 105

    python -m syndoku.benchmarks.nog.extend_nog \
        data/nog/mod_network_control/original_networks \
        --nested --reaction-multiplier-range 1.1 1.65 \
        --reaction-pattern-ratios 1 1 1 \
        --target-symmetry-orbit-sizes 2 2

The second command finds the largest common feasible multiplier in the range,
creates a nested chain for each seed, and writes only the winning datasets.
The symmetry option requires every extended network to have two independent
size-2 orbit groups and no coupled symmetry.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import glob
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
from typing import Any, Mapping, Sequence

from syndoku.benchmarks.nog.generate_nog import RULE_SPECS, _safe_rule_from_gml
from syndoku.benchmarks.mod_network_control import (
    ConcreteReaction,
    NetworkTargetError,
    SelectedNetwork,
    abstract_reactions,
    analyse_reaction_patterns,
    analyse_symmetry_orbits,
    classify_concrete_reaction_pattern,
    clean_concrete_reactions,
    expand_mod_candidate_dg,
    extend_mod_network,
    network_from_syndoku_example,
    normalize_reaction_pattern_ratios,
    reaction_pattern_target_counts,
)
from syndoku.benchmarks.reaction_patterns import REACTION_PATTERN_ORDER
from syndoku.models.problem_io import decode_rule_records


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RULE_DIR = REPOSITORY_ROOT / "data/nog/rules"
SEED_PATTERN = re.compile(r"(?:^|_)seed_?(?P<seed>\d+)(?:_|$)")


def _parse_multiplier(value: str) -> Fraction:
    """Parse a positive decimal or fraction multiplier exactly."""
    try:
        multiplier = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid multiplier {value!r}; use a decimal or fraction"
        ) from exc
    if multiplier <= 1:
        raise argparse.ArgumentTypeError("Reaction multipliers must exceed 1")
    return multiplier


def _load_rules(rule_dir: Path) -> list[Any]:
    """Load the reaction rules used by the NOG benchmark."""
    missing = [
        rule_dir / file_name
        for _, file_name, _ in RULE_SPECS
        if not (rule_dir / file_name).is_file()
    ]
    if missing:
        paths = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing NOG rule file(s):\n{paths}")

    return [
        _safe_rule_from_gml(rule_dir / file_name, name, invert)
        for name, file_name, invert in RULE_SPECS
    ]


def _get_example(
    data: Mapping[str, Any],
    example_index: int,
) -> Mapping[str, Any]:
    """Return one example from a SynDOKU benchmark mapping."""
    examples = data.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError("Input JSON must contain a non-empty 'examples' list")
    if not 0 <= example_index < len(examples):
        raise IndexError(
            f"example_index {example_index} is outside 0..{len(examples) - 1}"
        )
    example = examples[example_index]
    if not isinstance(example, Mapping):
        raise TypeError("The selected example must be a JSON object")
    return example


def _output_path(
    input_path: Path,
    output_dir: Path,
    target_reactions: int,
) -> Path:
    """Build a descriptive path without relying on the input naming scheme."""
    return output_dir / f"{input_path.stem}_r{target_reactions}.json"


def _resolve_input_paths(values: Sequence[str]) -> list[Path]:
    """Expand file, directory, and glob inputs into unique JSON files."""
    resolved: list[Path] = []
    seen: set[Path] = set()

    for value in values:
        matches = [Path(path) for path in glob.glob(value)]
        if not matches:
            matches = [Path(value)]

        candidates: list[Path] = []
        for match in matches:
            if match.is_dir():
                candidates.extend(sorted(match.glob("*.json")))
            elif match.is_file():
                candidates.append(match)
            else:
                raise FileNotFoundError(f"Input path does not exist: {match}")

        for candidate in candidates:
            if candidate.suffix.lower() != ".json":
                continue
            path = candidate.resolve()
            if path not in seen:
                seen.add(path)
                resolved.append(path)

    if not resolved:
        raise FileNotFoundError("No JSON input files were found")
    return resolved


def _load_source_network(
    input_path: Path,
    example_index: int,
) -> tuple[Mapping[str, Any], Mapping[str, Any], SelectedNetwork]:
    """Load and normalize one concrete NOG source network."""
    source_data = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(source_data, Mapping):
        raise TypeError("Input JSON must contain an object at the top level")
    source_example = _get_example(source_data, example_index)

    loaded = network_from_syndoku_example(
        source_data,
        example_index=example_index,
        canonicalize=False,
    )
    network = SelectedNetwork(
        reactions=clean_concrete_reactions(
            loaded.reactions,
            canonicalize=True,
            drop_identity_reactions=True,
        ),
        seed_molecules=loaded.seed_molecules,
        metadata={
            **dict(loaded.metadata),
            "source_example_index": example_index,
        },
    )
    network.validate()
    return source_data, source_example, network


def _source_seed(source_data: Mapping[str, Any], path: Path) -> int:
    """Read a chain seed from metadata, falling back to the file name."""
    meta = source_data.get("meta")
    if isinstance(meta, Mapping) and meta.get("random_seed") is not None:
        return int(meta["random_seed"])

    match = SEED_PATTERN.search(path.stem)
    if match:
        return int(match.group("seed"))
    raise ValueError(
        f"Cannot determine the seed for nested-chain input {path}. "
        "Add meta.random_seed or include '_seedN' in the file name."
    )


def _merge_nested_base(
    source: SelectedNetwork,
    previous_extended: SelectedNetwork,
) -> SelectedNetwork:
    """Merge a larger original network with the preceding extended network."""
    source_molecules = frozenset(source.molecules)
    previous_molecules = frozenset(previous_extended.molecules)
    if not previous_molecules < source_molecules:
        raise ValueError(
            "Nested sources must increase the molecule set strictly: "
            f"previous={len(previous_molecules)}, current={len(source_molecules)}"
        )

    reactions = list(source.reactions)
    seen = {reaction.key for reaction in reactions}
    for reaction in previous_extended.reactions:
        if reaction.key not in seen:
            seen.add(reaction.key)
            reactions.append(reaction)

    merged = SelectedNetwork(
        reactions=tuple(reactions),
        seed_molecules=source.seed_molecules,
        metadata=dict(source.metadata),
    )
    merged.validate(
        target_molecules=source.n_molecules,
        required_molecules=source.molecules,
    )
    return merged


def _normalize_symmetry_orbit_sizes(
    values: Sequence[int] | None,
) -> tuple[int, ...] | None:
    """Normalize an optional exact independent-orbit size profile."""
    if values is None:
        return None
    normalized = tuple(sorted(int(value) for value in values))
    if not normalized:
        raise ValueError("target_symmetry_orbit_sizes must contain at least one size")
    if any(size < 2 for size in normalized):
        raise ValueError("Every symmetry orbit size must be at least 2")
    return normalized


def _normalize_reaction_pattern_ratio_values(
    values: Sequence[float] | None,
) -> tuple[float, float, float] | None:
    """Normalize optional 1-1, 1-many, and many-many pattern weights."""
    if values is None:
        return None
    normalized = normalize_reaction_pattern_ratios(values)
    return tuple(normalized.values())


def _target_reactions_for_multiplier(
    original_reactions: int,
    multiplier: Fraction,
) -> int:
    """Return an exact integer reaction target for one multiplier."""
    target = int(original_reactions) * multiplier
    if target.denominator != 1:
        raise ValueError(
            f"Multiplier {multiplier} gives a non-integer reaction target "
            f"for {original_reactions} reactions: {target}"
        )
    return target.numerator


def _candidate_multipliers_in_range(
    reaction_counts: Sequence[int],
    *,
    lower: Fraction,
    upper: Fraction,
    reaction_pattern_ratios: Sequence[float] | None = None,
) -> tuple[Fraction, ...]:
    """Enumerate valid common multipliers from largest to smallest."""
    if lower <= 1 or upper <= 1:
        raise ValueError("Multiplier-range bounds must exceed 1")
    if lower > upper:
        raise ValueError("Multiplier range requires LOWER <= UPPER")
    counts = tuple(int(count) for count in reaction_counts)
    if not counts or any(count <= 0 for count in counts):
        raise ValueError("Positive source reaction counts are required")

    common_count = math.gcd(*counts)
    first = (lower.numerator * common_count + lower.denominator - 1) // (
        lower.denominator
    )
    last = (upper.numerator * common_count) // upper.denominator
    normalized_ratios = _normalize_reaction_pattern_ratio_values(
        reaction_pattern_ratios
    )
    ratio_weights = (
        tuple(Fraction(str(value)) for value in normalized_ratios)
        if normalized_ratios is not None
        else None
    )
    ratio_total = sum(ratio_weights, Fraction(0)) if ratio_weights else None

    candidates: list[Fraction] = []
    for numerator in range(last, first - 1, -1):
        multiplier = Fraction(numerator, common_count)
        targets = [
            _target_reactions_for_multiplier(count, multiplier) for count in counts
        ]
        if ratio_weights is not None and ratio_total is not None:
            if any(
                any(
                    (Fraction(target) * weight / ratio_total).denominator != 1
                    for weight in ratio_weights
                )
                for target in targets
            ):
                continue
        if multiplier not in candidates:
            candidates.append(multiplier)
    return tuple(candidates)


ReactionKey = tuple[tuple[str, ...], tuple[str, ...]]


def _reaction_key_under_swap(
    key: ReactionKey,
    swap: Mapping[str, str],
) -> ReactionKey:
    """Apply one concrete-molecule transposition to a reaction key."""
    lhs, rhs = key
    return (
        tuple(sorted(swap.get(molecule, molecule) for molecule in lhs)),
        tuple(sorted(swap.get(molecule, molecule) for molecule in rhs)),
    )


def _symmetry_swaps_from_base(
    base: SelectedNetwork,
    target_orbit_sizes: Sequence[int],
) -> tuple[dict[str, str], ...]:
    """Return molecule transpositions for the requested base-network pairs."""
    abstracted = abstract_reactions(
        full_reactions=[reaction.text() for reaction in base.reactions],
        clean_and_dedup=True,
        canonicalize=True,
        save_as=None,
    )
    analysis = analyse_symmetry_orbits(abstracted)
    expected = tuple(sorted(int(size) for size in target_orbit_sizes))
    observed = tuple(analysis["orbit_sizes"])
    if observed != expected:
        raise ValueError(
            "The mandatory base must already have the requested symmetry "
            f"profile for bundle selection: expected={list(expected)}, "
            f"observed={list(observed)}"
        )
    if analysis["has_coupled_symmetry"]:
        raise ValueError(
            "The mandatory base has coupled symmetry and cannot be used for "
            f"pure symmetry bundles: {analysis['coupled_orbits']}"
        )
    if any(size != 2 for size in expected):
        raise ValueError(
            "Fast symmetry-bundle selection currently supports only size-2 "
            "orbit groups"
        )

    swaps: list[dict[str, str]] = []
    for orbit in analysis["orbits"]:
        first, second = orbit
        first_molecule = abstracted.ground_truth[first]
        second_molecule = abstracted.ground_truth[second]
        swaps.append(
            {
                first_molecule: second_molecule,
                second_molecule: first_molecule,
            }
        )
    return tuple(swaps)


def _build_symmetry_closed_bundles(
    candidates: Sequence[ConcreteReaction],
    *,
    base_keys: frozenset[ReactionKey],
    swaps: Sequence[Mapping[str, str]],
) -> tuple[tuple[ConcreteReaction, ...], ...]:
    """Partition candidates into complete reaction orbits under all swaps."""
    by_key = {
        reaction.key: reaction
        for reaction in candidates
        if reaction.key not in base_keys
    }
    remaining = set(by_key)
    bundles: list[tuple[ConcreteReaction, ...]] = []

    while remaining:
        start = min(remaining)
        closure = {start}
        frontier = [start]
        complete = True
        while frontier:
            key = frontier.pop()
            for swap in swaps:
                image = _reaction_key_under_swap(key, swap)
                if image in base_keys or image not in by_key:
                    complete = False
                    continue
                if image not in closure:
                    closure.add(image)
                    frontier.append(image)

        remaining.difference_update(closure)
        if not complete:
            continue

        bundle = tuple(by_key[key] for key in sorted(closure))
        patterns = {classify_concrete_reaction_pattern(reaction) for reaction in bundle}
        if len(patterns) != 1:
            raise RuntimeError(
                "A symmetry-closed reaction bundle changed reaction pattern: "
                f"{sorted(patterns)}"
            )
        bundles.append(bundle)

    return tuple(bundles)


def _choose_bundles_with_exact_size(
    bundles: Sequence[tuple[ConcreteReaction, ...]],
    target_size: int,
    rng: random.Random,
) -> tuple[tuple[ConcreteReaction, ...], ...] | None:
    """Choose a randomized bundle subset whose reaction count is exact."""
    if target_size < 0:
        return None
    if target_size == 0:
        return ()

    shuffled = list(bundles)
    rng.shuffle(shuffled)
    paths: dict[int, tuple[int, ...]] = {0: ()}
    for index, bundle in enumerate(shuffled):
        weight = len(bundle)
        for subtotal, path in sorted(paths.items(), reverse=True):
            total = subtotal + weight
            if total > target_size or total in paths:
                continue
            paths[total] = (*path, index)
        if target_size in paths:
            break

    selected = paths.get(target_size)
    if selected is None:
        return None
    return tuple(shuffled[index] for index in selected)


def _extend_with_symmetry_bundles(
    *,
    base: SelectedNetwork,
    rules: Sequence[Any],
    target_reactions: int,
    reaction_pattern_ratios: Sequence[float],
    target_symmetry_orbit_sizes: Sequence[int],
    attempts: int,
    random_seed: int,
    max_shells: int,
    max_carbons: int | None,
    candidate_edge_limit: int | None,
) -> SelectedNetwork:
    """Extend a fixed-molecule base using symmetry-closed reaction bundles."""
    swaps = _symmetry_swaps_from_base(base, target_symmetry_orbit_sizes)
    base_molecules = frozenset(base.molecules)
    _, _, expanded = expand_mod_candidate_dg(
        base.molecules,
        rules,
        max_shells=max_shells,
        max_carbons=max_carbons,
        candidate_edge_limit=candidate_edge_limit,
    )

    base_keys = frozenset(reaction.key for reaction in base.reactions)
    normalized_candidates = clean_concrete_reactions(
        expanded,
        canonicalize=True,
        drop_identity_reactions=True,
    )
    candidates = tuple(
        reaction
        for reaction in normalized_candidates
        if reaction.entities.issubset(base_molecules)
    )
    bundles = _build_symmetry_closed_bundles(
        candidates,
        base_keys=base_keys,
        swaps=swaps,
    )
    bundles_by_pattern: dict[
        str,
        list[tuple[ConcreteReaction, ...]],
    ] = {name: [] for name in REACTION_PATTERN_ORDER}
    for bundle in bundles:
        pattern = classify_concrete_reaction_pattern(bundle[0])
        bundles_by_pattern[pattern].append(bundle)

    target_counts = reaction_pattern_target_counts(
        target_reactions,
        reaction_pattern_ratios,
    )
    base_counts = Counter(analyse_reaction_patterns(base)["counts"])
    required_counts = {
        name: int(target_counts[name]) - int(base_counts[name])
        for name in REACTION_PATTERN_ORDER
    }
    exceeded = {
        name: {
            "base": int(base_counts[name]),
            "target": int(target_counts[name]),
        }
        for name in REACTION_PATTERN_ORDER
        if required_counts[name] < 0
    }
    if exceeded:
        raise ValueError(
            "Mandatory base reactions exceed the requested pattern quota: "
            f"{exceeded}"
        )

    rng = random.Random(random_seed)
    rejected_profiles: Counter[tuple[int, ...]] = Counter()
    rejected_coupled: Counter[tuple[tuple[str, ...], ...]] = Counter()
    for attempt in range(attempts):
        chosen: list[tuple[ConcreteReaction, ...]] = []
        exact_choice_exists = True
        for pattern in REACTION_PATTERN_ORDER:
            selection = _choose_bundles_with_exact_size(
                bundles_by_pattern[pattern],
                required_counts[pattern],
                rng,
            )
            if selection is None:
                exact_choice_exists = False
                break
            chosen.extend(selection)
        if not exact_choice_exists:
            available = {
                name: Counter(len(bundle) for bundle in bundles_by_pattern[name])
                for name in REACTION_PATTERN_ORDER
            }
            raise NetworkTargetError(
                "Symmetry-closed bundles cannot satisfy the requested reaction "
                f"pattern increments {required_counts}; bundle sizes={available}"
            )

        selected_reactions = list(base.reactions)
        for bundle in chosen:
            selected_reactions.extend(bundle)
        network = SelectedNetwork(
            reactions=tuple(selected_reactions),
            seed_molecules=base.seed_molecules,
            metadata={
                **dict(base.metadata),
                "selection_mode": "symmetry_closed_bundles",
                "selection_attempt": attempt + 1,
                "candidate_reactions": len(candidates),
                "candidate_symmetry_bundles": len(bundles),
                "reaction_pattern_targets": dict(target_counts),
                "reaction_pattern_counts": dict(target_counts),
            },
        )
        network.validate(
            target_molecules=len(base_molecules),
            target_reactions=target_reactions,
            required_molecules=base_molecules,
        )
        symmetry = analyse_symmetry_orbits(network)
        observed_sizes = tuple(symmetry["orbit_sizes"])
        coupled_profile = tuple(tuple(orbit) for orbit in symmetry["coupled_orbits"])
        if (
            observed_sizes
            == tuple(sorted(int(size) for size in target_symmetry_orbit_sizes))
            and not coupled_profile
        ):
            network.metadata.update(
                {
                    "target_symmetry_orbit_sizes": list(observed_sizes),
                    "exclude_coupled_symmetry": True,
                    "symmetry_analysis": symmetry,
                }
            )
            return network
        rejected_profiles[observed_sizes] += 1
        if coupled_profile:
            rejected_coupled[coupled_profile] += 1

    raise NetworkTargetError(
        "No symmetry-closed bundle selection matched the exact final symmetry "
        f"profile after {attempts} attempts; "
        f"rejected_profiles={dict(rejected_profiles)}, "
        f"rejected_coupled={dict(rejected_coupled)}"
    )


def _export_network(
    network: SelectedNetwork,
    *,
    source_data: Mapping[str, Any],
    source_example: Mapping[str, Any],
    source_path: Path,
    output_path: Path,
    target_reactions: int,
    original_molecules: frozenset[str],
    original_reactions: int,
    random_seed: int,
    parent_reactions: int,
    reaction_pattern_ratios: Sequence[float] | None = None,
    target_symmetry_orbit_sizes: Sequence[int] | None = None,
) -> None:
    """Validate and save one fixed-molecule extension."""
    observed_molecules = frozenset(network.molecules)
    if observed_molecules != original_molecules:
        added = sorted(observed_molecules - original_molecules)
        removed = sorted(original_molecules - observed_molecules)
        raise RuntimeError(
            "Molecule-set invariant failed: "
            f"added={added or 'none'}, removed={removed or 'none'}"
        )
    network.validate(
        target_molecules=len(original_molecules),
        target_reactions=target_reactions,
        required_molecules=original_molecules,
    )

    normalized_orbit_sizes = _normalize_symmetry_orbit_sizes(
        target_symmetry_orbit_sizes
    )
    symmetry_analysis: dict[str, Any] | None = None
    if normalized_orbit_sizes is not None:
        symmetry_analysis = analyse_symmetry_orbits(network)
        observed_orbit_sizes = tuple(symmetry_analysis["orbit_sizes"])
        if observed_orbit_sizes != normalized_orbit_sizes:
            raise RuntimeError(
                "Symmetry-orbit invariant failed: "
                f"expected={list(normalized_orbit_sizes)}, "
                f"observed={list(observed_orbit_sizes)}"
            )
        if symmetry_analysis["has_coupled_symmetry"]:
            raise RuntimeError(
                "Symmetry-orbit invariant failed: coupled symmetry detected "
                f"{symmetry_analysis['coupled_orbits']}"
            )

    source_meta = source_data.get("meta")
    source_name = (
        str(source_meta.get("name"))
        if isinstance(source_meta, Mapping) and source_meta.get("name")
        else source_path.stem
    )
    rules = decode_rule_records(source_example.get("rules") or [])

    result = network.to_syndoku_example(
        name=f"{source_name}-R{target_reactions}",
        rules=rules,
        strict_target_check=True,
    )
    exported_example = result["examples"][0]
    exported_molecules = frozenset(exported_example["ground_truth"].values())
    if exported_molecules != original_molecules:
        raise RuntimeError("Export changed the original molecule set")

    result["meta"].update(
        {
            "source_file": str(source_path),
            "source_example_index": network.metadata.get("source_example_index", 0),
            "operation": "extend_reactions_fixed_molecules",
            "random_seed": random_seed,
            "parent_reactions": parent_reactions,
            "original_molecules": len(original_molecules),
            "original_reactions": original_reactions,
            "target_molecules": len(original_molecules),
            "target_reactions": target_reactions,
            "molecule_set_fixed": True,
            "reaction_pattern_analysis": analyse_reaction_patterns(network),
        }
    )
    if symmetry_analysis is not None:
        result["meta"].update(
            {
                "target_symmetry_orbit_sizes": list(normalized_orbit_sizes),
                "exclude_coupled_symmetry": True,
                "symmetry_orbit_analysis": symmetry_analysis,
            }
        )
    normalized_pattern_ratios = _normalize_reaction_pattern_ratio_values(
        reaction_pattern_ratios
    )
    if normalized_pattern_ratios is not None:
        result["meta"].update(
            {
                "reaction_pattern_ratios": list(normalized_pattern_ratios),
                "strict_pattern_counts": True,
            }
        )
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def extend_nog(
    input_path: Path,
    *,
    target_reactions: Sequence[int] | None = None,
    add_reactions: Sequence[int] | None = None,
    output_dir: Path | None = None,
    rule_dir: Path = DEFAULT_RULE_DIR,
    example_index: int = 0,
    attempts: int = 5_000,
    max_shells: int = 2,
    max_carbons: int | None = 12,
    candidate_edge_limit: int | None = None,
    random_seed: int = 0,
    reaction_pattern_ratios: Sequence[float] | None = None,
    target_symmetry_orbit_sizes: Sequence[int] | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """
    Create nested reaction-count extensions with an unchanged molecule set.

    :param input_path: Path to the input file.
    :param target_reactions: Desired total number of reactions.
    :param add_reactions: Number of reactions to add to the existing network.
    :param output_dir: Directory where generated files are written.
    :param rule_dir: Directory containing the reaction rules.
    :param example_index: Zero-based index of the example in a benchmark file.
    :param attempts: Maximum number of randomized attempts.
    :param max_shells: Maximum number of reaction expansion steps.
    :param max_carbons: Maximum carbon count per generated molecule.
    :param candidate_edge_limit: Limit on the number of candidate reaction edges.
    :param random_seed: Seed for reproducible random choices.
    :param reaction_pattern_ratios: Relative target counts for each reaction pattern.
    :param target_symmetry_orbit_sizes: Requested sizes of the nontrivial symmetry orbits.
    :param overwrite: Whether existing output files may be replaced.
    :return: Paths to the generated extension files.

    **Example**

    .. code-block:: python

        paths = extend_nog(Path("nog_8_seed0.json"), add_reactions=[4])
    """
    if (target_reactions is None) == (add_reactions is None):
        raise ValueError("Specify exactly one of target_reactions or add_reactions")

    input_path = input_path.resolve()
    source_data, source_example, current = _load_source_network(
        input_path,
        example_index,
    )

    original_molecules = frozenset(current.molecules)
    original_reactions = current.n_reactions
    if add_reactions is not None:
        additions = tuple(sorted(set(int(value) for value in add_reactions)))
        if not additions or additions[0] <= 0:
            raise ValueError("Every added reaction count must be positive")
        targets = tuple(original_reactions + value for value in additions)
    else:
        targets = tuple(sorted(set(int(value) for value in target_reactions or ())))
    if not targets:
        raise ValueError("At least one target reaction count is required")
    if targets[0] <= original_reactions:
        raise ValueError(
            "Every target reaction count must be greater than the input count "
            f"({original_reactions})"
        )
    if attempts <= 0:
        raise ValueError("attempts must be positive")
    if max_shells <= 0:
        raise ValueError("max_shells must be positive")
    normalized_orbit_sizes = _normalize_symmetry_orbit_sizes(
        target_symmetry_orbit_sizes
    )
    normalized_pattern_ratios = _normalize_reaction_pattern_ratio_values(
        reaction_pattern_ratios
    )

    output_dir = (output_dir or input_path.parent).resolve()
    planned_paths = [_output_path(input_path, output_dir, target) for target in targets]
    existing = [path for path in planned_paths if path.exists()]
    if existing and not overwrite:
        paths = "\n".join(str(path) for path in existing)
        raise FileExistsError(
            "Output file(s) already exist; pass --overwrite to replace them:\n"
            f"{paths}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    rules = _load_rules(rule_dir.resolve())
    written: list[Path] = []

    for target, output_path in zip(targets, planned_paths):
        parent_reactions = current.n_reactions
        print(
            f"Extending {parent_reactions} -> {target} reactions "
            f"with {len(original_molecules)} fixed molecules"
        )
        if (
            normalized_pattern_ratios is not None
            and normalized_orbit_sizes is not None
            and all(size == 2 for size in normalized_orbit_sizes)
        ):
            current = _extend_with_symmetry_bundles(
                base=current,
                rules=rules,
                target_reactions=target,
                reaction_pattern_ratios=normalized_pattern_ratios,
                target_symmetry_orbit_sizes=normalized_orbit_sizes,
                attempts=attempts,
                random_seed=random_seed,
                max_shells=max_shells,
                max_carbons=max_carbons,
                candidate_edge_limit=candidate_edge_limit,
            )
        else:
            current = extend_mod_network(
                original_network=current,
                rules=rules,
                target_molecules=len(original_molecules),
                target_reactions=target,
                max_shells=max_shells,
                max_carbons=max_carbons,
                candidate_edge_limit=candidate_edge_limit,
                growth_mode="connected",
                attempts=attempts,
                random_seed=random_seed,
                reaction_pattern_ratios=normalized_pattern_ratios,
                strict_pattern_counts=True,
                target_symmetry_orbit_sizes=normalized_orbit_sizes,
                exclude_coupled_symmetry=True,
            )
        _export_network(
            current,
            source_data=source_data,
            source_example=source_example,
            source_path=input_path,
            output_path=output_path,
            target_reactions=target,
            original_molecules=original_molecules,
            original_reactions=original_reactions,
            random_seed=random_seed,
            parent_reactions=parent_reactions,
            reaction_pattern_ratios=normalized_pattern_ratios,
            target_symmetry_orbit_sizes=normalized_orbit_sizes,
        )
        written.append(output_path)
        print(f"Saved {output_path}")

    return written


def extend_nog_chains(  # noqa: C901
    input_paths: Sequence[Path],
    *,
    reaction_multiplier: int | float | Fraction = 2,
    output_dir: Path | None = None,
    rule_dir: Path = DEFAULT_RULE_DIR,
    example_index: int = 0,
    attempts: int = 5_000,
    max_shells: int = 2,
    max_carbons: int | None = 12,
    candidate_edge_limit: int | None = None,
    random_seed: int | None = None,
    reaction_pattern_ratios: Sequence[float] | None = None,
    target_symmetry_orbit_sizes: Sequence[int] | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """
    Extend same-seed inputs as molecule- and reaction-nested chains.

    :param input_paths: Paths to the input networks.
    :param reaction_multiplier: Factor used to compute the target reaction count.
    :param output_dir: Directory where generated files are written.
    :param rule_dir: Directory containing the reaction rules.
    :param example_index: Zero-based index of the example in a benchmark file.
    :param attempts: Maximum number of randomized attempts.
    :param max_shells: Maximum number of reaction expansion steps.
    :param max_carbons: Maximum carbon count per generated molecule.
    :param candidate_edge_limit: Limit on the number of candidate reaction edges.
    :param random_seed: Seed for reproducible random choices.
    :param reaction_pattern_ratios: Relative target counts for each reaction pattern.
    :param target_symmetry_orbit_sizes: Requested sizes of the nontrivial symmetry orbits.
    :param overwrite: Whether existing output files may be replaced.
    :return: Paths to the generated nested chains.

    **Example**

    .. code-block:: python

        paths = extend_nog_chains([Path("nog_8_seed0.json")], reaction_multiplier=2)
    """
    reaction_multiplier = Fraction(str(reaction_multiplier))
    if reaction_multiplier <= 1:
        raise ValueError("reaction_multiplier must be greater than one")
    if attempts <= 0:
        raise ValueError("attempts must be positive")
    if max_shells <= 0:
        raise ValueError("max_shells must be positive")
    if not input_paths:
        raise ValueError("At least one input path is required")
    normalized_orbit_sizes = _normalize_symmetry_orbit_sizes(
        target_symmetry_orbit_sizes
    )
    normalized_pattern_ratios = _normalize_reaction_pattern_ratio_values(
        reaction_pattern_ratios
    )

    sources: dict[
        int,
        list[
            tuple[
                Path,
                Mapping[str, Any],
                Mapping[str, Any],
                SelectedNetwork,
            ]
        ],
    ] = {}
    for raw_path in input_paths:
        path = raw_path.resolve()
        source_data, source_example, network = _load_source_network(
            path,
            example_index,
        )
        seed = _source_seed(source_data, path)
        sources.setdefault(seed, []).append(
            (path, source_data, source_example, network)
        )

    for seed, chain in sources.items():
        chain.sort(key=lambda item: item[3].n_molecules)
        sizes = [item[3].n_molecules for item in chain]
        if len(sizes) != len(set(sizes)):
            raise ValueError(f"Seed {seed} has duplicate molecule counts: {sizes}")

    if output_dir is None:
        parents = {path.parent for path in input_paths}
        output_dir = (
            next(iter(parents)) / "extended_reactions"
            if len(parents) == 1
            else REPOSITORY_ROOT / "data/nog/extended_reactions"
        )
    output_dir = output_dir.resolve()

    planned: list[Path] = []
    for chain in sources.values():
        for path, _, _, network in chain:
            target = _target_reactions_for_multiplier(
                network.n_reactions,
                reaction_multiplier,
            )
            planned.append(_output_path(path, output_dir, target))
    existing = [path for path in planned if path.exists()]
    if existing and not overwrite:
        paths = "\n".join(str(path) for path in existing)
        raise FileExistsError(
            "Output file(s) already exist; pass --overwrite to replace them:\n"
            f"{paths}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    rules = _load_rules(rule_dir.resolve())
    written: list[Path] = []

    for seed in sorted(sources):
        chain = sources[seed]
        previous_extended: SelectedNetwork | None = None
        print(f"\nExtending nested chain for seed {seed}")

        for path, source_data, source_example, source in chain:
            target = _target_reactions_for_multiplier(
                source.n_reactions,
                reaction_multiplier,
            )
            base = source
            if previous_extended is not None:
                base = _merge_nested_base(source, previous_extended)
            if base.n_reactions > target:
                raise ValueError(
                    f"seed={seed}, molecules={source.n_molecules}: nested base "
                    f"already has {base.n_reactions} reactions, above target "
                    f"{target}"
                )

            selector_seed = seed if random_seed is None else random_seed
            print(
                f"  {source.n_molecules} molecules: "
                f"{base.n_reactions} -> {target} reactions"
            )
            if (
                normalized_pattern_ratios is not None
                and normalized_orbit_sizes is not None
                and all(size == 2 for size in normalized_orbit_sizes)
            ):
                extended = _extend_with_symmetry_bundles(
                    base=base,
                    rules=rules,
                    target_reactions=target,
                    reaction_pattern_ratios=normalized_pattern_ratios,
                    target_symmetry_orbit_sizes=normalized_orbit_sizes,
                    attempts=attempts,
                    random_seed=selector_seed,
                    max_shells=max_shells,
                    max_carbons=max_carbons,
                    candidate_edge_limit=candidate_edge_limit,
                )
            else:
                extended = extend_mod_network(
                    original_network=base,
                    rules=rules,
                    target_molecules=source.n_molecules,
                    target_reactions=target,
                    max_shells=max_shells,
                    max_carbons=max_carbons,
                    candidate_edge_limit=candidate_edge_limit,
                    growth_mode="connected",
                    attempts=attempts,
                    random_seed=selector_seed,
                    reaction_pattern_ratios=normalized_pattern_ratios,
                    strict_pattern_counts=True,
                    target_symmetry_orbit_sizes=normalized_orbit_sizes,
                    exclude_coupled_symmetry=True,
                )

            if previous_extended is not None:
                previous_keys = {
                    reaction.key for reaction in previous_extended.reactions
                }
                extended_keys = {reaction.key for reaction in extended.reactions}
                if not previous_keys.issubset(extended_keys):
                    raise RuntimeError(
                        "Nested reaction invariant failed after extension"
                    )

            output_path = _output_path(path, output_dir, target)
            _export_network(
                extended,
                source_data=source_data,
                source_example=source_example,
                source_path=path,
                output_path=output_path,
                target_reactions=target,
                original_molecules=frozenset(source.molecules),
                original_reactions=source.n_reactions,
                random_seed=selector_seed,
                parent_reactions=base.n_reactions,
                reaction_pattern_ratios=normalized_pattern_ratios,
                target_symmetry_orbit_sizes=normalized_orbit_sizes,
            )
            written.append(output_path)
            previous_extended = extended
            print(f"  Saved {output_path}")

    return written


def find_largest_feasible_reaction_multiplier(  # noqa: C901
    input_paths: Sequence[Path],
    *,
    multiplier_range: Sequence[Fraction],
    output_dir: Path | None = None,
    rule_dir: Path = DEFAULT_RULE_DIR,
    example_index: int = 0,
    attempts: int = 5_000,
    max_shells: int = 2,
    max_carbons: int | None = 12,
    candidate_edge_limit: int | None = None,
    random_seed: int | None = None,
    reaction_pattern_ratios: Sequence[float] | None = None,
    target_symmetry_orbit_sizes: Sequence[int] | None = None,
    overwrite: bool = False,
) -> tuple[Fraction, list[Path]]:
    """
    Find and save the largest multiplier feasible for every input chain.

    :param input_paths: Paths to the input networks.
    :param multiplier_range: Candidate range of reaction-count multipliers to evaluate.
    :param output_dir: Directory where generated files are written.
    :param rule_dir: Directory containing the reaction rules.
    :param example_index: Zero-based index of the example in a benchmark file.
    :param attempts: Maximum number of randomized attempts.
    :param max_shells: Maximum number of reaction expansion steps.
    :param max_carbons: Maximum carbon count per generated molecule.
    :param candidate_edge_limit: Limit on the number of candidate reaction edges.
    :param random_seed: Seed for reproducible random choices.
    :param reaction_pattern_ratios: Relative target counts for each reaction pattern.
    :param target_symmetry_orbit_sizes: Requested sizes of the nontrivial symmetry orbits.
    :param overwrite: Whether existing output files may be replaced.
    :return: Largest feasible multiplier and paths to the saved networks.

    **Example**

    .. code-block:: python

        multiplier, paths = find_largest_feasible_reaction_multiplier(
            [Path("nog_8_seed0.json")],
            multiplier_range=[Fraction(3, 2), Fraction(2)],
        )
    """
    try:
        lower, upper = tuple(multiplier_range)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "multiplier_range must contain exactly LOWER and UPPER"
        ) from exc

    source_counts: list[int] = []
    for path in input_paths:
        _, _, network = _load_source_network(path.resolve(), example_index)
        source_counts.append(network.n_reactions)
    candidates = _candidate_multipliers_in_range(
        source_counts,
        lower=Fraction(lower),
        upper=Fraction(upper),
        reaction_pattern_ratios=reaction_pattern_ratios,
    )
    if not candidates:
        raise NetworkTargetError(
            "No common multiplier in the requested range gives integer "
            "reaction counts and exact reaction-pattern quotas for every input"
        )

    if output_dir is None:
        parents = {path.resolve().parent for path in input_paths}
        base_output_dir = (
            next(iter(parents)) / "extended_reactions_max_feasible"
            if len(parents) == 1
            else REPOSITORY_ROOT / "data/nog/extended_reactions_max_feasible"
        )
    else:
        base_output_dir = output_dir.resolve()

    failures: list[dict[str, str]] = []
    for multiplier in candidates:
        print("\nTrying reaction multiplier " f"{multiplier} ({float(multiplier):.6g})")
        stage_dir = Path(
            tempfile.mkdtemp(
                prefix=f"nog_multiplier_{multiplier.numerator}_"
                f"{multiplier.denominator}_"
            )
        )
        try:
            staged = extend_nog_chains(
                input_paths,
                reaction_multiplier=multiplier,
                output_dir=stage_dir,
                rule_dir=rule_dir,
                example_index=example_index,
                attempts=attempts,
                max_shells=max_shells,
                max_carbons=max_carbons,
                candidate_edge_limit=candidate_edge_limit,
                random_seed=random_seed,
                reaction_pattern_ratios=reaction_pattern_ratios,
                target_symmetry_orbit_sizes=target_symmetry_orbit_sizes,
                overwrite=False,
            )
        except (NetworkTargetError, ValueError) as exc:
            failures.append(
                {
                    "multiplier": str(multiplier),
                    "reason": str(exc),
                }
            )
            print(f"  Infeasible: {exc}")
            shutil.rmtree(stage_dir)
            continue

        final_dir = (
            base_output_dir
            / f"multiplier_{multiplier.numerator}_{multiplier.denominator}"
        )
        final_dir.mkdir(parents=True, exist_ok=True)
        destinations = [final_dir / path.name for path in staged]
        existing = [path for path in destinations if path.exists()]
        if existing and not overwrite:
            paths = "\n".join(str(path) for path in existing)
            shutil.rmtree(stage_dir)
            raise FileExistsError(
                "Winning multiplier outputs already exist; pass --overwrite "
                f"to replace them:\n{paths}"
            )

        pending: list[tuple[Path, Path]] = []
        try:
            for source, destination in zip(staged, destinations):
                descriptor, temporary_name = tempfile.mkstemp(
                    prefix=f".{destination.name}.",
                    suffix=".tmp",
                    dir=final_dir,
                )
                os.close(descriptor)
                temporary_path = Path(temporary_name)
                shutil.copy2(source, temporary_path)
                pending.append((temporary_path, destination))
            for temporary_path, destination in pending:
                os.replace(temporary_path, destination)
        finally:
            for temporary_path, _ in pending:
                temporary_path.unlink(missing_ok=True)
            shutil.rmtree(stage_dir)

        manifest = {
            "search_lower": str(lower),
            "search_upper": str(upper),
            "selected_multiplier": str(multiplier),
            "selected_multiplier_decimal": float(multiplier),
            "reaction_pattern_ratios": (
                list(reaction_pattern_ratios)
                if reaction_pattern_ratios is not None
                else None
            ),
            "target_symmetry_orbit_sizes": (
                list(target_symmetry_orbit_sizes)
                if target_symmetry_orbit_sizes is not None
                else None
            ),
            "rejected_larger_multipliers": failures,
            "network_files": [path.name for path in destinations],
        }
        (final_dir / "multiplier_search.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
        print(
            "\nLargest feasible multiplier: " f"{multiplier} ({float(multiplier):.6g})"
        )
        print(f"Saved {len(destinations)} networks in {final_dir}")
        return multiplier, destinations

    attempted = ", ".join(str(multiplier) for multiplier in candidates)
    raise NetworkTargetError(
        "No multiplier was feasible for every input chain in the requested "
        f"range; attempted: {attempted}"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="+",
        help=(
            "JSON files, directories, or glob patterns. Directories expand to "
            "their top-level *.json files."
        ),
    )
    reaction_group = parser.add_mutually_exclusive_group(required=True)
    reaction_group.add_argument(
        "--target-reactions",
        nargs="+",
        type=int,
        metavar="N",
        help="One or more exact final reaction counts",
    )
    reaction_group.add_argument(
        "--add-reactions",
        nargs="+",
        type=int,
        metavar="N",
        help=(
            "Reaction counts to add to every input; useful when batch inputs "
            "have different initial sizes"
        ),
    )
    reaction_group.add_argument(
        "--reaction-multiplier",
        type=_parse_multiplier,
        metavar="N",
        help=(
            "Multiply each source reaction count by an exact decimal or "
            "fraction N; use with --nested"
        ),
    )
    reaction_group.add_argument(
        "--reaction-multiplier-range",
        nargs=2,
        type=_parse_multiplier,
        metavar=("LOWER", "UPPER"),
        help=(
            "Search downward for the largest common feasible multiplier in "
            "the inclusive range LOWER..UPPER; use with --nested"
        ),
    )
    parser.add_argument(
        "--nested",
        action="store_true",
        help=(
            "Process each seed as one nested chain instead of extending files "
            "independently"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Destination directory (default: input directory's "
            "extended_reactions subfolder for batch/nested runs)"
        ),
    )
    parser.add_argument("--rule-dir", type=Path, default=DEFAULT_RULE_DIR)
    parser.add_argument("--example-index", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=5_000)
    parser.add_argument("--max-shells", type=int, default=2)
    parser.add_argument("--max-carbons", type=int, default=12)
    parser.add_argument("--candidate-edge-limit", type=int)
    parser.add_argument(
        "--reaction-pattern-ratios",
        nargs=3,
        type=float,
        metavar=("ONE_TO_ONE", "ONE_TO_MANY", "MANY_TO_MANY"),
        help=(
            "Require an exact reaction-pattern ratio in the order one-to-one, "
            "one-to-many, many-to-many (for equal counts: "
            "--reaction-pattern-ratios 1 1 1)."
        ),
    )
    parser.add_argument(
        "--target-symmetry-orbit-sizes",
        nargs="+",
        type=int,
        metavar="N",
        help=(
            "Require this exact profile of independent symmetry-orbit sizes "
            "(for two size-2 groups: --target-symmetry-orbit-sizes 2 2). "
            "Candidates with coupled symmetry are rejected."
        ),
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        help="Selector seed (nested mode defaults to each source-chain seed)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output files",
    )
    return parser.parse_args()


def main() -> None:
    """
    Run this benchmark command.

    **Example**

    .. code-block:: console

        $ python -m syndoku.benchmarks.nog.extend_nog --help
    """
    args = _parse_args()
    input_paths = _resolve_input_paths(args.inputs)
    print(f"Found {len(input_paths)} input JSON file(s)")

    if args.nested:
        if args.reaction_multiplier is None and args.reaction_multiplier_range is None:
            raise ValueError(
                "--nested requires --reaction-multiplier or "
                "--reaction-multiplier-range"
            )
        if args.reaction_multiplier_range is not None:
            find_largest_feasible_reaction_multiplier(
                input_paths,
                multiplier_range=args.reaction_multiplier_range,
                output_dir=args.output_dir,
                rule_dir=args.rule_dir,
                example_index=args.example_index,
                attempts=args.attempts,
                max_shells=args.max_shells,
                max_carbons=args.max_carbons,
                candidate_edge_limit=args.candidate_edge_limit,
                random_seed=args.random_seed,
                reaction_pattern_ratios=args.reaction_pattern_ratios,
                target_symmetry_orbit_sizes=(args.target_symmetry_orbit_sizes),
                overwrite=args.overwrite,
            )
            return
        extend_nog_chains(
            input_paths,
            reaction_multiplier=args.reaction_multiplier,
            output_dir=args.output_dir,
            rule_dir=args.rule_dir,
            example_index=args.example_index,
            attempts=args.attempts,
            max_shells=args.max_shells,
            max_carbons=args.max_carbons,
            candidate_edge_limit=args.candidate_edge_limit,
            random_seed=args.random_seed,
            reaction_pattern_ratios=args.reaction_pattern_ratios,
            target_symmetry_orbit_sizes=args.target_symmetry_orbit_sizes,
            overwrite=args.overwrite,
        )
        return

    if (
        args.reaction_multiplier is not None
        or args.reaction_multiplier_range is not None
    ):
        raise ValueError(
            "--reaction-multiplier and --reaction-multiplier-range require " "--nested"
        )

    for index, input_path in enumerate(input_paths, start=1):
        output_dir = args.output_dir
        if output_dir is None and len(input_paths) > 1:
            output_dir = input_path.parent / "extended_reactions"
        print(f"\n[{index}/{len(input_paths)}] Processing {input_path}")
        extend_nog(
            input_path,
            target_reactions=args.target_reactions,
            add_reactions=args.add_reactions,
            output_dir=output_dir,
            rule_dir=args.rule_dir,
            example_index=args.example_index,
            attempts=args.attempts,
            max_shells=args.max_shells,
            max_carbons=args.max_carbons,
            candidate_edge_limit=args.candidate_edge_limit,
            random_seed=args.random_seed if args.random_seed is not None else 0,
            reaction_pattern_ratios=args.reaction_pattern_ratios,
            target_symmetry_orbit_sizes=args.target_symmetry_orbit_sizes,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
