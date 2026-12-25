"""Analyze paired original and extended-reaction NOG benchmark networks.

Example:

    python -m syndoku.benchmarks.nog \
        --multiplier-search-result \
        data/nog/mod_network_control/original_networks/\
extended_reactions_max_feasible

The search-result mode reads ``multiplier_search.json`` and therefore uses the
exact winning fractional multiplier and output directory automatically.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
from typing import Any, Sequence

from syndoku.benchmarks.analyse import analyze_networks_to_csv


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = REPOSITORY_ROOT / "data/nog/mod_network_control/original_networks"
DEFAULT_EXTENDED_SUBDIR = "extended_reactions"
DEFAULT_SIZES = (42, 63, 84, 105)
DEFAULT_SEEDS = tuple(range(10))
DEFAULT_REACTION_MULTIPLIERS = (Fraction(2),)
DEFAULT_OUTPUT_NAME = "reaction_count_network_information.csv"


def _parse_multiplier(value: str) -> Fraction:
    """Parse a decimal or fraction multiplier exactly."""
    try:
        multiplier = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid multiplier {value!r}; use a decimal or fraction"
        ) from exc
    if multiplier <= 1:
        raise argparse.ArgumentTypeError("Reaction multipliers must exceed 1")
    return multiplier


def _normalize_multiplier(value: int | float | str | Fraction) -> Fraction:
    """Normalize one API multiplier without binary floating-point drift."""
    multiplier = value if isinstance(value, Fraction) else Fraction(str(value))
    if multiplier <= 1:
        raise ValueError("Reaction multipliers must be greater than one")
    return multiplier


def _target_reactions(size: int, multiplier: Fraction) -> int:
    """Return the exact integer reaction target for a network size."""
    target = int(size) * multiplier
    if target.denominator != 1:
        raise ValueError(
            f"Multiplier {multiplier} gives a non-integer reaction target "
            f"for network size {size}: {target}"
        )
    return target.numerator


def load_multiplier_search_result(
    search_result: Path,
) -> tuple[Path, Fraction, dict[str, Any]]:
    """
    Resolve a winning range-search directory and its exact multiplier.

    :param search_result: Path to the saved multiplier search result.
    :return: Path to the winning directory, the exact multiplier, and its metadata.

    **Example**

    .. code-block:: python

        load_multiplier_search_result("results/multiplier_search")
    """
    search_result = search_result.resolve()
    if search_result.is_file():
        manifests = [search_result]
    elif (search_result / "multiplier_search.json").is_file():
        manifests = [search_result / "multiplier_search.json"]
    elif search_result.is_dir():
        manifests = sorted(search_result.glob("multiplier_*/multiplier_search.json"))
    else:
        raise FileNotFoundError(
            f"Multiplier search result does not exist: {search_result}"
        )

    if not manifests:
        raise FileNotFoundError(
            "No multiplier_search.json was found under " f"{search_result}"
        )
    if len(manifests) > 1:
        paths = "\n".join(str(path) for path in manifests)
        raise ValueError(
            "Multiple multiplier search results were found; pass the intended "
            f"winning directory or manifest explicitly:\n{paths}"
        )

    manifest_path = manifests[0]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("multiplier_search.json must contain a JSON object")
    selected = manifest.get("selected_multiplier")
    if selected is None:
        raise ValueError(f"{manifest_path} does not define selected_multiplier")
    multiplier = _normalize_multiplier(str(selected))
    return manifest_path.parent, multiplier, manifest


def build_reaction_count_network_paths(
    *,
    data_dir: Path,
    sizes: Sequence[int],
    seeds: Sequence[int],
    reaction_multipliers: Sequence[
        int | float | str | Fraction
    ] = DEFAULT_REACTION_MULTIPLIERS,
    extended_data_dir: Path | None = None,
) -> dict[str, Path]:
    """
    Build adjacent original/extended paths for every size and seed.

    :param data_dir: Directory containing the benchmark input files.
    :param sizes: Network molecule counts to include.
    :param seeds: Seed identifiers to include.
    :param reaction_multipliers: Ratios of extended to original reaction counts.
    :param extended_data_dir: Directory containing the extended networks.
    :return: Input paths keyed by benchmark display name.

    **Example**

    .. code-block:: python

        paths = build_reaction_count_network_paths(
            data_dir=Path("data"),
            sizes=[8],
            seeds=[0],
        )
    """
    normalized_sizes = tuple(int(size) for size in sizes)
    normalized_seeds = tuple(int(seed) for seed in seeds)
    normalized_multipliers = tuple(
        dict.fromkeys(_normalize_multiplier(value) for value in reaction_multipliers)
    )
    if not normalized_sizes:
        raise ValueError("At least one network size is required")
    if not normalized_seeds:
        raise ValueError("At least one network seed is required")
    if any(size <= 0 for size in normalized_sizes):
        raise ValueError("Network sizes must be positive")
    if any(seed < 0 for seed in normalized_seeds):
        raise ValueError("Network seeds must be non-negative")
    if not normalized_multipliers:
        raise ValueError("At least one reaction multiplier is required")
    extended_dir = (
        extended_data_dir
        if extended_data_dir is not None
        else data_dir / DEFAULT_EXTENDED_SUBDIR
    )
    networks: dict[str, Path] = {}
    for size in normalized_sizes:
        for seed in normalized_seeds:
            source_stem = f"network_{size}_seed{seed}"
            original_name = f"{source_stem}_r{size}"
            networks[original_name] = data_dir / f"{source_stem}.json"
            for multiplier in normalized_multipliers:
                extended_reactions = _target_reactions(size, multiplier)
                extended_name = f"{source_stem}_r{extended_reactions}"
                networks[extended_name] = extended_dir / f"{extended_name}.json"
    return networks


def analyze_reaction_count_nog(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    extended_data_dir: Path | None = None,
    sizes: Sequence[int] = DEFAULT_SIZES,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    reaction_multipliers: Sequence[int | float | str | Fraction] | None = None,
    multiplier_search_result: Path | None = None,
    output_csv: Path | None = None,
    example_index: int = 0,
    max_io_level: int = 12,
    decimal_places: int = 3,
    append: bool = False,
) -> Any:
    """
    Analyze paired NOG files and save their combined information table.

    :param data_dir: Directory containing the benchmark input files.
    :param extended_data_dir: Directory containing the extended networks.
    :param sizes: Network molecule counts to include.
    :param seeds: Seed identifiers to include.
    :param reaction_multipliers: Ratios of extended to original reaction counts.
    :param multiplier_search_result: Path to the multiplier search result used to resolve
        extended networks.
    :param output_csv: Destination CSV path.
    :param example_index: Zero-based index of the example in a benchmark file.
    :param max_io_level: Largest formula multiplier included in isomer and oligomer
        analysis.
    :param decimal_places: Number of decimal places used for numerical output.
    :param append: Whether to include the new results in the existing output.
    :return: Combined structural metrics for the original and extended networks.

    **Example**

    .. code-block:: python

        analyze_reaction_count_nog()
    """
    data_dir = data_dir.resolve()
    if multiplier_search_result is not None:
        if extended_data_dir is not None:
            raise ValueError(
                "extended_data_dir conflicts with multiplier_search_result"
            )
        if reaction_multipliers is not None:
            raise ValueError(
                "reaction_multipliers conflicts with multiplier_search_result"
            )
        (
            resolved_extended_dir,
            selected_multiplier,
            _,
        ) = load_multiplier_search_result(multiplier_search_result)
        normalized_multipliers = (selected_multiplier,)
    else:
        resolved_extended_dir = (
            extended_data_dir.resolve()
            if extended_data_dir is not None
            else data_dir / DEFAULT_EXTENDED_SUBDIR
        )
        normalized_multipliers = (
            tuple(reaction_multipliers)
            if reaction_multipliers is not None
            else DEFAULT_REACTION_MULTIPLIERS
        )
    networks = build_reaction_count_network_paths(
        data_dir=data_dir,
        extended_data_dir=resolved_extended_dir,
        sizes=sizes,
        seeds=seeds,
        reaction_multipliers=normalized_multipliers,
    )

    missing = [path for path in networks.values() if not path.is_file()]
    if missing:
        paths = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Missing {len(missing)} NOG comparison dataset(s):\n{paths}"
        )

    destination = (
        output_csv.resolve()
        if output_csv is not None
        else data_dir / DEFAULT_OUTPUT_NAME
    )
    return analyze_networks_to_csv(
        data_paths=networks,
        output_csv=destination,
        example_index=example_index,
        max_io_level=max_io_level,
        decimal_places=decimal_places,
        append=append,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing the original network JSON files",
    )
    parser.add_argument(
        "--extended-data-dir",
        type=Path,
        help="Extended JSON directory (default: DATA_DIR/extended_reactions)",
    )
    parser.add_argument(
        "--multiplier-search-result",
        type=Path,
        help=(
            "Winning multiplier directory, multiplier_search.json, or parent "
            "directory containing exactly one multiplier_* result"
        ),
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=DEFAULT_SIZES,
        help="Molecule counts (default: 42 63 84 105)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help="Network seeds (default: 0 through 9)",
    )
    parser.add_argument(
        "--reaction-multipliers",
        nargs="+",
        type=_parse_multiplier,
        help=(
            "Exact decimal or fractional multipliers (default: 2); conflicts "
            "with --multiplier-search-result"
        ),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        help=(
            "Destination CSV (default: "
            "DATA_DIR/reaction_count_network_information.csv)"
        ),
    )
    parser.add_argument("--example-index", type=int, default=0)
    parser.add_argument("--max-io-level", type=int, default=12)
    parser.add_argument("--decimal-places", type=int, default=3)
    parser.add_argument(
        "--append",
        action="store_true",
        help="Replace matching rows while preserving other output rows",
    )
    return parser.parse_args()


def main() -> None:
    """
    Run this benchmark command.

    **Example**

    .. code-block:: console

        $ python -m syndoku.benchmarks.nog.analyze_nog --help
    """
    args = _parse_args()
    analyze_reaction_count_nog(
        data_dir=args.data_dir,
        extended_data_dir=args.extended_data_dir,
        sizes=args.sizes,
        seeds=args.seeds,
        reaction_multipliers=args.reaction_multipliers,
        multiplier_search_result=args.multiplier_search_result,
        output_csv=args.output_csv,
        example_index=args.example_index,
        max_io_level=args.max_io_level,
        decimal_places=args.decimal_places,
        append=args.append,
    )


if __name__ == "__main__":
    main()
