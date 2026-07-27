"""Run the backtracking ablation configurations on KEGG M00001.

The default input is exactly::

    Data/kegg_M00001/M00001_graphormer_abs_rc.json

The implementation uses ``run_ablation_benchmark`` directly, so solver
construction, constraints, pruning configurations, cold-cache timing,
timeouts, checkpointing, resumption, and CSV summaries are identical to the
NOG backtracking ablation.

Run from the repository root with::

    python -m syndoku.Benchmark.KEGG
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if __package__ in {None, ""} and str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from syndoku.Benchmark.experiment_setting import (  # noqa: E402
    DEFAULT_BASE_SOLVER_KWARGS,
    DEFAULT_CONFIGURATIONS,
    DEFAULT_RUN_TIMEOUT_SEC,
    run_ablation_benchmark,
)
from syndoku.Benchmark.MILP.run_nog import (  # noqa: E402
    DEFAULT_REFERENCE_CONFIGS,
)


DEFAULT_INPUT = (
    REPOSITORY_ROOT
    / "Data"
    / "kegg_M00001"
    / "M00001_graphormer_abs_rc.json"
)
DEFAULT_OUTPUT = (
    REPOSITORY_ROOT
    / "Results"
    / "KEGG"
    / "M00001_backtrack_typesgh.csv"
)
M00001_BASE_SOLVER_KWARGS = {
    **DEFAULT_BASE_SOLVER_KWARGS,
    # The pool SMILES use ordinary implicit hydrogens. SynReactor must not
    # expand the substrates to explicit-H graphs before applying typesGH rules.
    "template_explicit_h": False,
    "template_implicit_temp": False,
}


def run_m00001_backtrack(
    *,
    input_json: str | Path = DEFAULT_INPUT,
    output_csv: str | Path = DEFAULT_OUTPUT,
    config_names: Sequence[str] = DEFAULT_REFERENCE_CONFIGS,
    repeats: int = 1,
    timeout_sec: float | None = DEFAULT_RUN_TIMEOUT_SEC,
    benchmark_mode: str = "performance",
    cache_policy: str = "cold",
    job_order: str = "interleaved",
    random_seed: int = 42,
    resume: bool = True,
    retry_failed: bool = True,
):
    """Run matched BacktrackSolver configurations on M00001."""
    source = Path(input_json).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"KEGG M00001 dataset does not exist: {source}")

    destination = Path(output_csv).expanduser().resolve()
    return run_ablation_benchmark(
        data_paths={"M00001_graphormer_abs_rc": source},
        configurations=DEFAULT_CONFIGURATIONS,
        config_names=tuple(config_names),
        repeats=repeats,
        existing_csv=destination if destination.exists() else None,
        output_csv=destination,
        base_solver_kwargs=M00001_BASE_SOLVER_KWARGS,
        benchmark_mode=benchmark_mode,
        cache_policy=cache_policy,
        job_order=job_order,
        random_seed=random_seed,
        resume=resume,
        retry_failed=retry_failed,
        summary_grouping="network",
        timeout_sec=timeout_sec,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--configs",
        nargs="+",
        default=DEFAULT_REFERENCE_CONFIGS,
        help="Backtracking configurations to run, for example B13 B15 B16",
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
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--retry-failed",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.disable(logging.INFO)
    parser = build_parser()
    options = parser.parse_args(argv)
    if options.repeats <= 0:
        parser.error("--repeats must be positive")
    if options.timeout is not None and options.timeout <= 0:
        parser.error("--timeout must be positive")

    run_m00001_backtrack(
        input_json=options.input,
        output_csv=options.output,
        config_names=options.configs,
        repeats=options.repeats,
        timeout_sec=options.timeout,
        benchmark_mode=options.benchmark_mode,
        cache_policy=options.cache_policy,
        job_order=options.job_order,
        random_seed=options.random_seed,
        resume=options.resume,
        retry_failed=options.retry_failed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
