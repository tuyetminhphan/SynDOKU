"""Generate seeded, size-controlled NOG benchmark networks.

The default experiment creates one nested network chain for selector seeds
40, 41, 42, 44, 45, and 47. Every chain contains networks with
``|X| = |R|`` equal to 42, 63, 84, 105, and 126, a requested 1:1:1
reaction-pattern ratio, and two
independently permutable symmetry blocks of size two. Obligatory isomer and
oligomer relation counts or densities can optionally be controlled. Networks
with coupled symmetry are rejected.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from syndoku.benchmarks.mod_network_control import (
    SelectedNetwork,
    analyse_reaction_patterns,
    analyse_symmetry_orbits,
    extend_mod_network,
    generate_mod_network,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = Path("data/nog/mod_network_control")
DEFAULT_SIZES = (42, 63, 84, 105)
DEFAULT_SEEDS = range(0, 10)
REACTION_PATTERN_RATIOS = (1, 1, 1)
SYMMETRY_ORBIT_SIZES = (2, 2)
SEED_SMILES = {
    "Pi": "O=P(O)(O)O",
    "AcP": "CC(=O)OP(=O)(O)O",
    "G3P": "O=CC(O)COP(=O)(O)O",
    "DHAP": "OCC(=O)COP(=O)(O)O",
    "E4P": "O=CC(O)C(O)COP(=O)(O)O",
    "R5P": "O=CC(O)C(O)C(O)COP(=O)(O)O",
    "Ru5P": "OCC(=O)C(O)C(O)COP(=O)(O)O",
    "F6P": "OCC(=O)C(O)C(O)C(O)COP(=O)(O)O",
    "S7P": "OCC(=O)C(O)C(O)C(O)C(O)COP(=O)(O)O",
    "FBP": "O=P(O)(O)OCC(=O)C(O)C(O)C(O)COP(=O)(O)O",
    "H2O": "O",
}

RULE_SPECS = (
    ("AL", "AL.gml", False),
    ("AlKe", "AlKe.gml", False),
    ("KeAl", "KeAl.gml", False),
    ("PHL", "PHL.gml", False),
    ("PK", "PK.gml", False),
    ("TAL", "TAL.gml", False),
    ("TKL", "TKL.gml", False),
)


def _safe_rule_from_gml(path: Path, name: str, invert: bool = False) -> Any:
    """Load a rule across the PyMØD API variants used by the notebook."""
    from mod import Rule

    text = path.read_text(encoding="utf-8")
    try:
        return Rule.fromGMLString(text, name=name, invert=invert, add=False)
    except TypeError:
        try:
            return Rule.fromGMLString(text, name=name, invert=invert)
        except TypeError:
            return Rule.fromGMLString(text, invert=invert)


def _strip_gml_comments(gml: str) -> str:
    """Remove comments that the SynKit GML converter does not accept."""
    cleaned = []
    for line in gml.splitlines():
        if "#" in line:
            line = line.split("#", 1)[0]
        if line.strip():
            cleaned.append(line)
    return "\n".join(cleaned)


def _load_rules_and_templates(rule_dir: Path) -> tuple[list[Any], dict[str, str]]:
    """Load MØD rules and convert the same GML files into a template pool."""
    try:
        from synkit.IO.chem_converter import gml_to_smart
    except ImportError:
        from synkit.IO import chem_converter

        gml_to_smart = chem_converter.gml_to_smart

    missing = [
        rule_dir / file_name
        for _, file_name, _ in RULE_SPECS
        if not (rule_dir / file_name).is_file()
    ]
    if missing:
        formatted = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing GML rule file(s):\n{formatted}")

    rules = [
        _safe_rule_from_gml(rule_dir / file_name, name, invert)
        for name, file_name, invert in RULE_SPECS
    ]

    template_pool: dict[str, str] = {}
    for gml_path in sorted(rule_dir.glob("*.gml")):
        template_pool[gml_path.stem] = gml_to_smart(
            _strip_gml_comments(gml_path.read_text(encoding="utf-8")),
            sanitize=False,
            explicit_hydrogen=False,
            useSmiles=True,
        )

    return rules, template_pool


def _save_network(
    network: SelectedNetwork,
    *,
    output_path: Path,
    template_pool: dict[str, str],
    size: int,
    seed: int,
    parent_size: int | None,
    strict_pattern_counts: bool,
) -> None:
    """Validate and export one network as a SynDOKU example."""
    if network.n_molecules != size or network.n_reactions != size:
        raise RuntimeError(
            f"seed={seed}, target={size}: obtained "
            f"|X|={network.n_molecules}, |R|={network.n_reactions}"
        )

    pattern_analysis = analyse_reaction_patterns(network)
    symmetry_analysis = analyse_symmetry_orbits(network)
    if symmetry_analysis["has_coupled_symmetry"]:
        raise RuntimeError(
            f"seed={seed}, target={size}: coupled symmetry is not allowed; "
            f"obtained {symmetry_analysis['coupled_orbits']}"
        )
    if symmetry_analysis["orbit_sizes"] != list(SYMMETRY_ORBIT_SIZES):
        raise RuntimeError(
            f"seed={seed}, target={size}: expected orbit sizes "
            f"{SYMMETRY_ORBIT_SIZES}, obtained "
            f"{symmetry_analysis['orbit_sizes']}"
        )

    data = network.to_syndoku_example(
        name=f"NOG-{size}-seed{seed}",
        rules=template_pool,
        strict_target_check=True,
    )
    data["meta"].update(
        {
            "random_seed": seed,
            "parent_size": parent_size,
            "target_molecules": size,
            "target_reactions": size,
            "reaction_pattern_ratios": list(REACTION_PATTERN_RATIOS),
            "strict_pattern_counts": strict_pattern_counts,
            "reaction_pattern_analysis": pattern_analysis,
            "target_symmetry_orbit_sizes": list(SYMMETRY_ORBIT_SIZES),
            "exclude_coupled_symmetry": True,
            "symmetry_orbit_analysis": symmetry_analysis,
            "target_isomer_relations": network.metadata.get("target_isomer_relations"),
            "target_oligomer_relations": network.metadata.get(
                "target_oligomer_relations"
            ),
            "target_isomer_density_percent": network.metadata.get(
                "target_isomer_density_percent"
            ),
            "target_oligomer_density_percent": network.metadata.get(
                "target_oligomer_density_percent"
            ),
            "obligatory_relation_analysis": network.metadata.get(
                "obligatory_relation_analysis"
            ),
        }
    )
    output_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def generate_experiment(
    *,
    sizes: Sequence[int] = DEFAULT_SIZES,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    attempts: int = 5_000,
    strict_pattern_counts: bool = False,
    target_isomer_density_percent: Sequence[float] | None = None,
    target_oligomer_density_percent: Sequence[float] | None = None,
    overwrite: bool = False,
) -> list[Path]:
    """
    Generate and save all requested nested network chains.

    :param sizes: Network molecule counts to include.
    :param seeds: Seed identifiers to include.
    :param output_dir: Directory where generated files are written.
    :param attempts: Maximum number of randomized attempts.
    :param strict_pattern_counts: Whether to require exact reaction-pattern counts.
    :param target_isomer_density_percent: Requested percentage of entity pairs with an
        isomer relation.
    :param target_oligomer_density_percent: Requested percentage of entity pairs with an
        oligomer relation.
    :param overwrite: Whether existing output files may be replaced.
    :return: Paths to the generated benchmark files.

    **Example**

    .. code-block:: python

        paths = generate_experiment(sizes=[8], seeds=[0], output_dir=Path("generated"))
    """
    normalized_sizes = tuple(sorted(set(int(size) for size in sizes)))
    normalized_seeds = tuple(int(seed) for seed in seeds)
    if not normalized_sizes or normalized_sizes[0] != 42:
        raise ValueError("The nested experiment must start with size 42")
    if any(size <= 0 for size in normalized_sizes):
        raise ValueError("All network sizes must be positive")

    output_dir = (
        output_dir if output_dir.is_absolute() else REPOSITORY_ROOT / output_dir
    )
    planned_paths = [
        output_dir / f"network_{size}_seed{seed}.json"
        for seed in normalized_seeds
        for size in normalized_sizes
    ]
    existing = [path for path in planned_paths if path.exists()]
    if existing and not overwrite:
        preview = "\n".join(str(path) for path in existing[:10])
        raise FileExistsError(
            "Output files already exist. Use --overwrite to replace them:\n"
            f"{preview}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    rules, template_pool = _load_rules_and_templates(REPOSITORY_ROOT / "data/nog/rules")

    generated: list[Path] = []
    for seed in normalized_seeds:
        print(f"\nGenerating nested NOG chain with random_seed={seed}")
        current = generate_mod_network(
            seed_molecules=list(SEED_SMILES.values()),
            rules=rules,
            target_molecules=42,
            target_reactions=42,
            max_shells=2,
            max_carbons=8,
            growth_mode="forward",
            attempts=attempts,
            random_seed=seed,
            output_mode="selected",
            selection_scope="any_connected",
            reaction_pattern_ratios=REACTION_PATTERN_RATIOS,
            strict_pattern_counts=strict_pattern_counts,
            target_symmetry_orbit_sizes=SYMMETRY_ORBIT_SIZES,
            exclude_coupled_symmetry=True,
            target_isomer_relations=None,
            target_oligomer_relations=None,
            target_isomer_density_percent=target_isomer_density_percent,
            target_oligomer_density_percent=target_oligomer_density_percent,
        )

        for index, size in enumerate(normalized_sizes):
            parent_size = normalized_sizes[index - 1] if index else None
            if size != 42:
                print(f"  extending {parent_size} -> {size}")
                current = extend_mod_network(
                    original_network=current,
                    rules=rules,
                    target_molecules=size,
                    target_reactions=size,
                    max_shells=2,
                    max_carbons=12,
                    growth_mode="connected",
                    attempts=attempts,
                    random_seed=seed,
                    reaction_pattern_ratios=REACTION_PATTERN_RATIOS,
                    strict_pattern_counts=strict_pattern_counts,
                    target_symmetry_orbit_sizes=SYMMETRY_ORBIT_SIZES,
                    exclude_coupled_symmetry=True,
                    target_isomer_relations=None,
                    target_oligomer_relations=None,
                    target_isomer_density_percent=(target_isomer_density_percent),
                    target_oligomer_density_percent=(target_oligomer_density_percent),
                )

            output_path = output_dir / f"network_{size}_seed{seed}.json"
            _save_network(
                current,
                output_path=output_path,
                template_pool=template_pool,
                size=size,
                seed=seed,
                parent_size=parent_size,
                strict_pattern_counts=strict_pattern_counts,
            )
            generated.append(output_path)
            try:
                displayed_path = output_path.relative_to(REPOSITORY_ROOT)
            except ValueError:
                displayed_path = output_path
            print(f"  saved {displayed_path}")

    print(f"\nGenerated {len(generated)} network files in {output_dir}")
    return generated


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--attempts", type=int, default=5_000)
    parser.add_argument(
        "--strict-pattern-counts",
        action="store_true",
        help="Require exact equal reaction-pattern counts instead of a soft ratio.",
    )
    parser.add_argument(
        "--isomer-density-range",
        nargs=2,
        type=float,
        metavar=("LOWER", "UPPER"),
        help=(
            "Require LOWER < isomer relation density (%%) < UPPER "
            "for every selected network."
        ),
    )
    parser.add_argument(
        "--oligomer-density-range",
        nargs=2,
        type=float,
        metavar=("LOWER", "UPPER"),
        help=(
            "Require LOWER < oligomer relation density (%%) < UPPER "
            "for every selected network."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing files with the same size and seed names.",
    )
    return parser.parse_args()


def main() -> None:
    """
    Run this benchmark command.

    **Example**

    .. code-block:: console

        $ python -m syndoku.benchmarks.nog.generate_nog --help
    """
    args = _parse_args()
    generate_experiment(
        sizes=args.sizes,
        seeds=args.seeds,
        output_dir=args.output_dir,
        attempts=args.attempts,
        strict_pattern_counts=args.strict_pattern_counts,
        target_isomer_density_percent=args.isomer_density_range,
        target_oligomer_density_percent=args.oligomer_density_range,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
