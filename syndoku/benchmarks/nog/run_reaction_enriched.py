"""Run the backtracking benchmark on reaction-enriched seeded NOG networks.

Example:

    python -m syndoku.benchmarks.nog.run_reaction_enriched
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if __package__ in {None, ""} and str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from syndoku.benchmarks.experiment_setting import (  # noqa: E402
    DEFAULT_BASE_SOLVER_KWARGS,
    DEFAULT_CONFIGURATIONS,
    DEFAULT_RUN_TIMEOUT_SEC,
    run_ablation_benchmark,
)


DEFAULT_DATA_DIR = (
    REPOSITORY_ROOT
    / "data"
    / "nog"
    / "mod_network_control"
    / "original_networks"
    / "extended_reactions"
)
DEFAULT_OUTPUT_CSV = (
    REPOSITORY_ROOT / "results" / "nog_reaction_enriched" / "reaction_extended.csv"
)
DEFAULT_SIZES = (42, 63, 84, 105)
DEFAULT_SEEDS = tuple(range(10))
DEFAULT_CONFIGS = ("B13", "B15", "B16")


def network_paths(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    sizes: Iterable[int] = DEFAULT_SIZES,
    seeds: Iterable[int] = DEFAULT_SEEDS,
) -> list[Path]:
    """
    Resolve one ``*_rN.json`` reaction-enriched file per size and seed.

    :param data_dir: Directory containing the benchmark input files.
    :param sizes: Network molecule counts to include.
    :param seeds: Seed identifiers to include.
    :return: Input paths ordered by size and seed.

    **Example**

    .. code-block:: python

        paths = network_paths("data", sizes=[8], seeds=[0])
    """
    root = Path(data_dir).expanduser().resolve()
    paths: list[Path] = []
    problems: list[str] = []

    for size in sizes:
        for seed in seeds:
            pattern = f"network_{int(size)}_seed{int(seed)}_r*.json"
            matches = sorted(root.glob(pattern))
            if len(matches) == 1:
                paths.append(matches[0].resolve())
            elif not matches:
                problems.append(f"missing: {root / pattern}")
            else:
                names = ", ".join(path.name for path in matches)
                problems.append(f"ambiguous {pattern}: {names}")

    if problems:
        preview = "\n".join(f"  - {problem}" for problem in problems[:10])
        if len(problems) > 10:
            preview += f"\n  ... and {len(problems) - 10} more"
        raise FileNotFoundError(
            "Could not uniquely resolve reaction-enriched input file(s):\n" f"{preview}"
        )
    return paths


def run_reaction_enriched_benchmark(
    *,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_csv: str | Path = DEFAULT_OUTPUT_CSV,
    sizes: Sequence[int] = DEFAULT_SIZES,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    config_names: Sequence[str] = DEFAULT_CONFIGS,
    repeats: int = 1,
    timeout_sec: float | None = DEFAULT_RUN_TIMEOUT_SEC,
    benchmark_mode: str = "performance",
    cache_policy: str = "cold",
    job_order: str = "interleaved",
    random_seed: int = 42,
    resume: bool = True,
    retry_failed: bool = True,
    summary_grouping: str = "network_size",
) -> pd.DataFrame:
    """
    Run selected configurations across reaction-enriched NOG networks.

    :param data_dir: Directory containing the benchmark input files.
    :param output_csv: Destination CSV path.
    :param sizes: Network molecule counts to include.
    :param seeds: Seed identifiers to include.
    :param config_names: Names of the configurations to include.
    :param repeats: Number of benchmark repetitions per configuration.
    :param timeout_sec: Wall-clock limit in seconds, or ``None`` to disable the limit.
    :param benchmark_mode: Benchmark mode controlling timing and trace collection.
    :param cache_policy: Policy for retaining or clearing caches between benchmark runs.
    :param job_order: Policy for ordering benchmark jobs.
    :param random_seed: Seed for reproducible random choices.
    :param resume: Whether to resume from saved benchmark results.
    :param retry_failed: Whether to retry previously failed runs when resuming.
    :param summary_grouping: Group summaries by ``"network"`` or ``"network_size"``.
    :return: Table of results for the reaction-enriched benchmark.

    **Example**

    .. code-block:: python

        table = run_reaction_enriched_benchmark(
            sizes=[8],
            seeds=[0],
            output_csv="enriched.csv",
        )
    """
    paths = network_paths(data_dir, sizes=sizes, seeds=seeds)
    destination = Path(output_csv).expanduser().resolve()
    previous_logging_threshold = logging.root.manager.disable
    logging.disable(logging.INFO)
    try:
        return run_ablation_benchmark(
            data_paths=paths,
            output_csv=destination,
            configurations=DEFAULT_CONFIGURATIONS,
            config_names=tuple(config_names),
            repeats=repeats,
            existing_csv=destination if destination.exists() else None,
            base_solver_kwargs=DEFAULT_BASE_SOLVER_KWARGS,
            benchmark_mode=benchmark_mode,
            cache_policy=cache_policy,
            job_order=job_order,
            random_seed=random_seed,
            resume=resume,
            retry_failed=retry_failed,
            summary_grouping=summary_grouping,
            timeout_sec=timeout_sec,
        )
    finally:
        logging.disable(previous_logging_threshold)


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command-line parser.

    :return: Configured argument parser.

    **Example**

    .. code-block:: python

        parser = build_parser()
        parser.print_help()
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=tuple(DEFAULT_CONFIGURATIONS),
        default=DEFAULT_CONFIGS,
        help="Configurations to run; defaults to B13, B15, and B16.",
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=DEFAULT_RUN_TIMEOUT_SEC)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--benchmark-mode",
        choices=("performance", "diagnostic"),
        default="performance",
    )
    parser.add_argument(
        "--cache-policy",
        choices=("cold", "shared"),
        default="cold",
    )
    parser.add_argument(
        "--job-order",
        choices=("interleaved", "random", "config_major"),
        default="interleaved",
    )
    parser.add_argument(
        "--summary-grouping",
        choices=("network", "network_size"),
        default="network_size",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--retry-failed",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run the reaction-enriched benchmark CLI.

    :param argv: Command-line arguments without the program name. Use ``None`` for the
        process arguments.
    :return: Process exit status.

    **Example**

    .. code-block:: console

        $ python -m syndoku.benchmarks.nog.run_reaction_enriched --help
    """
    parser = build_parser()
    options = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, options.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    if options.repeats <= 0:
        parser.error("--repeats must be positive")
    if options.timeout is not None and options.timeout <= 0:
        parser.error("--timeout must be positive")

    run_reaction_enriched_benchmark(
        data_dir=options.data_dir,
        output_csv=options.output,
        sizes=options.sizes,
        seeds=options.seeds,
        config_names=options.configs,
        repeats=options.repeats,
        timeout_sec=options.timeout,
        benchmark_mode=options.benchmark_mode,
        cache_policy=options.cache_policy,
        job_order=options.job_order,
        random_seed=options.random_seed,
        resume=options.resume,
        retry_failed=options.retry_failed,
        summary_grouping=options.summary_grouping,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
