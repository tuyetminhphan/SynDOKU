"""Implementation helpers for :mod:`syndoku.benchmarks.milp.run_nog`."""

from __future__ import annotations

import argparse
import logging
import math
import random
import traceback
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd


from syndoku.benchmarks.check_result import assess_solve_result
from syndoku.benchmarks.experiment_setting import (
    DEFAULT_CONFIGURATIONS,
    BenchmarkTimeoutError,
    aggregate_traces,
    call_with_timeout,
    clear_benchmark_caches,
    infer_network_size,
    load_problem_and_ground_truth,
)
from syndoku.validation.atom_balance import AtomBalance
from syndoku.validation import TemplateValidation
from syndoku.solvers.milp import MILPSolver
from syndoku.symmetry.base import Orbit


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


DEFAULT_DATA_DIR = (
    REPOSITORY_ROOT / "data" / "nog" / "mod_network_control" / "original_networks"
)
DEFAULT_OUTPUT_CSV = REPOSITORY_ROOT / "results" / "nog_ablation" / "milp_baseline.csv"
DEFAULT_SIZES = (42, 63, 84, 105)
DEFAULT_SEEDS = tuple(range(10))
DEFAULT_TIMEOUT_SEC = 30 * 60
DEFAULT_REFERENCE_CONFIGS = ("B15", "B16")

BASE_COLUMNS = [
    "Network",
    "Network size",
    "Data path",
    "Config.",
    "Benchmark mode",
    "Random seed",
    "Row type",
    "Run",
    "M",
    "I/O",
    "C",
    "F",
    "S",
    "Time (s)",
    "Sol.",
    "Correct sol.",
    "Nodes",
    "Bal.",
    "Mech.",
    "Dom. red.",
    "Status",
    "Error",
]
MILP_COLUMNS = [
    "Reference config",
    "Solve mode",
    "MILP status",
    "Solve rounds",
    "Invalid MILP candidates",
    "No-good cuts",
    "Orbit no-good cuts",
    "Reaction no-good cuts",
    "Binary variables",
    "Candidates after pruning",
    "Atom constraints",
    "Symmetry dominance prunes",
    "Singleton fast path",
]
RESULT_COLUMNS = BASE_COLUMNS + MILP_COLUMNS
SUMMARY_METRICS = [
    "Time (s)",
    "Sol.",
    "Correct sol.",
    "Solve rounds",
    "Invalid MILP candidates",
    "No-good cuts",
    "Binary variables",
]


def network_paths(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    sizes: Iterable[int] = DEFAULT_SIZES,
    seeds: Iterable[int] = DEFAULT_SEEDS,
) -> list[Path]:
    """Return the seeded NOG paths in stable size/seed order."""
    root = Path(data_dir).expanduser().resolve()
    return [
        root / f"network_{int(size)}_seed{int(seed)}.json"
        for size in sizes
        for seed in seeds
    ]


def _empty_row() -> dict[str, Any]:
    """Perform the internal empty row operation.

    :return: Result of the operation.
    :rtype: dict[str, Any]
    """
    return {column: "" for column in RESULT_COLUMNS}


def _load_run_rows(output_csv: Path) -> pd.DataFrame:
    """Perform the internal load run rows operation.

    :param output_csv: Value for ``output_csv``.
    :type output_csv: Path
    :return: Result of the operation.
    :rtype: pd.DataFrame
    """
    if not output_csv.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS)

    frame = pd.read_csv(output_csv)
    for column in RESULT_COLUMNS:
        if column not in frame:
            frame[column] = ""
    return frame.loc[
        frame["Row type"].astype(str).str.lower().eq("run"),
        RESULT_COLUMNS,
    ].copy()


def _completed(
    rows: pd.DataFrame,
    *,
    network: str,
    config: str,
    run: int,
    solve_mode: str,
) -> bool:
    """Perform the internal completed operation.

    :param rows: Value for ``rows``.
    :type rows: pd.DataFrame
    :param network: Value for ``network``.
    :type network: str
    :param config: Value for ``config``.
    :type config: str
    :param run: Value for ``run``.
    :type run: int
    :param solve_mode: Value for ``solve_mode``.
    :type solve_mode: str
    :return: Result of the operation.
    :rtype: bool
    """
    if rows.empty:
        return False
    matched = rows.loc[
        rows["Network"].astype(str).eq(network)
        & rows["Config."].astype(str).eq(config)
        & pd.to_numeric(rows["Run"], errors="coerce").eq(run)
        & rows["Solve mode"].astype(str).eq(solve_mode)
    ]
    return bool(matched["Status"].astype(str).str.lower().eq("ok").any())


def _replace_run(rows: pd.DataFrame, row: Mapping[str, Any]) -> pd.DataFrame:
    """Perform the internal replace run operation.

    :param rows: Value for ``rows``.
    :type rows: pd.DataFrame
    :param row: Value for ``row``.
    :type row: Mapping[str, Any]
    :return: Result of the operation.
    :rtype: pd.DataFrame
    """
    if rows.empty:
        return pd.DataFrame([row], columns=RESULT_COLUMNS)
    if not rows.empty:
        keep = ~(
            rows["Network"].astype(str).eq(str(row["Network"]))
            & rows["Config."].astype(str).eq(str(row["Config."]))
            & pd.to_numeric(rows["Run"], errors="coerce").eq(int(row["Run"]))
            & rows["Solve mode"].astype(str).eq(str(row["Solve mode"]))
        )
        rows = rows.loc[keep].copy()
    return pd.concat([rows, pd.DataFrame([row])], ignore_index=True)


def _summary_rows(
    run_rows: pd.DataFrame,
    *,
    grouping: str = "network_size",
) -> pd.DataFrame:
    """Perform the internal summary rows operation.

    :param run_rows: Value for ``run_rows``.
    :type run_rows: pd.DataFrame
    :param grouping: Value for ``grouping``.
    :type grouping: str
    :return: Result of the operation.
    :rtype: pd.DataFrame
    """
    successful = run_rows.loc[
        run_rows["Status"].astype(str).str.lower().eq("ok")
    ].copy()
    if successful.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    for column in SUMMARY_METRICS:
        successful[column] = pd.to_numeric(
            successful[column],
            errors="coerce",
        )

    rows: list[dict[str, Any]] = []
    if grouping == "network":
        grouping_columns = [
            "Network",
            "Network size",
            "Config.",
            "Benchmark mode",
            "Solve mode",
        ]
    elif grouping == "network_size":
        grouping_columns = [
            "Network size",
            "Config.",
            "Benchmark mode",
            "Solve mode",
        ]
    else:
        raise ValueError("summary grouping must be 'network' or 'network_size'")

    grouped = successful.groupby(
        grouping_columns,
        dropna=False,
        sort=True,
    )
    for keys, group in grouped:
        if grouping == "network":
            network, size, config, mode, solve_mode = keys
        else:
            size, config, mode, solve_mode = keys
            network = f"NOG-{int(size)}"
        for row_type in ("mean", "std", "median", "iqr"):
            row = _empty_row()
            row.update(
                {
                    "Network": network,
                    "Network size": size,
                    "Config.": config,
                    "Benchmark mode": mode,
                    "Row type": row_type,
                    "Run": row_type,
                    "Status": "summary",
                    "Solve mode": solve_mode,
                }
            )
            for column in SUMMARY_METRICS:
                values = group[column].dropna()
                if row_type == "mean":
                    value = values.mean()
                elif row_type == "std":
                    value = values.std(ddof=1)
                elif row_type == "median":
                    value = values.median()
                else:
                    value = values.quantile(0.75) - values.quantile(0.25)
                row[column] = value
            rows.append(row)
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def _checkpoint(
    run_rows: pd.DataFrame,
    output_csv: Path,
    *,
    summary_grouping: str,
) -> None:
    """Perform the internal checkpoint operation.

    :param run_rows: Value for ``run_rows``.
    :type run_rows: pd.DataFrame
    :param output_csv: Value for ``output_csv``.
    :type output_csv: Path
    :param summary_grouping: Value for ``summary_grouping``.
    :type summary_grouping: str
    :return: Result of the operation.
    :rtype: None
    """
    summary = _summary_rows(run_rows, grouping=summary_grouping)
    combined = pd.concat([run_rows, summary], ignore_index=True)
    combined["_size"] = pd.to_numeric(
        combined["Network size"],
        errors="coerce",
    ).fillna(math.inf)
    combined["_row"] = (
        combined["Row type"]
        .map({"run": 0, "mean": 1, "std": 2, "median": 3, "iqr": 4})
        .fillna(99)
    )
    combined = combined.sort_values(
        ["_size", "_row", "Network", "Run"],
        kind="stable",
    ).drop(columns=["_size", "_row"])

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_csv.with_suffix(output_csv.suffix + ".tmp")
    combined.to_csv(temporary, index=False)
    temporary.replace(output_csv)


def _reference_flags(config_name: str) -> dict[str, bool]:
    """Perform the internal reference flags operation.

    :param config_name: Value for ``config_name``.
    :type config_name: str
    :return: Result of the operation.
    :rtype: dict[str, bool]
    """
    try:
        config = DEFAULT_CONFIGURATIONS[config_name]
    except KeyError as exception:
        choices = ", ".join(DEFAULT_CONFIGURATIONS)
        raise ValueError(
            f"Unknown backtracking configuration {config_name!r}; "
            f"choose from: {choices}"
        ) from exception
    return {
        "mass": bool(config["M"]),
        "io": bool(config["I/O"]),
        "composition": bool(config["C"]),
        "symmetry": bool(config["S"]),
    }


def _solve_mode(options: argparse.Namespace) -> str:
    """Perform the internal solve mode operation.

    :param options: Value for ``options``.
    :type options: argparse.Namespace
    :return: Result of the operation.
    :rtype: str
    """
    if options.first_solution:
        return "first"
    if options.max_solutions is not None:
        return f"enumerate-{options.max_solutions}"
    return "enumerate"


def _make_solver(
    options: argparse.Namespace,
    *,
    config_name: str,
) -> MILPSolver:
    """Perform the internal make solver operation.

    :param options: Value for ``options``.
    :type options: argparse.Namespace
    :param config_name: Value for ``config_name``.
    :type config_name: str
    :return: Result of the operation.
    :rtype: MILPSolver
    """
    flags = _reference_flags(config_name)

    return MILPSolver(
        atom=AtomBalance(),
        temp=TemplateValidation(
            explicit_h=False,
            implicit_temp=False,
        ),
        mass=flags["mass"],
        decimals=options.decimals,
        io=flags["io"],
        composition=flags["composition"],
        lex_leader=flags["symmetry"],
        use_orbit_invariant_nogoods=flags["symmetry"],
        sbdd=flags["symmetry"],
        objective=options.objective,
        mip_msg=options.mip_msg,
    )


def _run_once(
    path: Path,
    *,
    repetition: int,
    config_name: str,
    options: argparse.Namespace,
) -> dict[str, Any]:
    """Perform the internal run once operation.

    :param path: Value for ``path``.
    :type path: Path
    :param repetition: Value for ``repetition``.
    :type repetition: int
    :param config_name: Value for ``config_name``.
    :type config_name: str
    :param options: Value for ``options``.
    :type options: argparse.Namespace
    :return: Result of the operation.
    :rtype: dict[str, Any]
    """
    problem, ground_truth = load_problem_and_ground_truth(path)
    solver = _make_solver(options, config_name=config_name)
    flags = _reference_flags(config_name)
    if options.cache_policy == "cold":
        clear_benchmark_caches()

    collect_traces = options.benchmark_mode == "diagnostic"
    result = call_with_timeout(
        lambda: solver.solve(
            problem,
            stop_at_first=options.first_solution,
            max_solutions=options.max_solutions,
            traces=collect_traces,
        ),
        options.timeout,
    )
    info = dict(result.info or {})
    if str(info.get("status", "")) == "SolverError":
        error = str(info.get("solver_error", "MILP solver error"))
        if "BenchmarkTimeoutError" in error:
            raise BenchmarkTimeoutError(error)
        raise RuntimeError(error)

    result.info["orbits"] = tuple(
        Orbit.from_any(orbit)
        for orbit in (
            solver.last_analysis.symmetry_orbits
            if solver.last_analysis is not None
            else ()
        )
    )
    assessment = assess_solve_result(ground_truth, result)
    correct = len(assessment.get("correct_solution_indices", []) or [])
    trace_summary = aggregate_traces(list(getattr(solver, "last_traces", []) or []))

    row = _empty_row()
    row.update(
        {
            "Network": path.stem,
            "Network size": len(problem.entities),
            "Data path": str(path.resolve()),
            "Config.": f"MILP-{config_name}",
            "Benchmark mode": options.benchmark_mode,
            "Random seed": options.random_seed,
            "Row type": "run",
            "Run": repetition,
            "M": flags["mass"],
            "I/O": flags["io"],
            "C": flags["composition"],
            "F": False,
            "S": flags["symmetry"],
            "Time (s)": result.elapsed_sec,
            "Sol.": len(result.solutions),
            "Correct sol.": correct,
            "Dom. red.": (
                trace_summary["domain_reductions"] if collect_traces else math.nan
            ),
            "Status": "ok",
            "Solve mode": _solve_mode(options),
            "Reference config": config_name,
            "MILP status": info.get("status", ""),
            "Solve rounds": info.get("solve_rounds", ""),
            "Invalid MILP candidates": info.get(
                "invalid_milp_candidates",
                "",
            ),
            "No-good cuts": info.get("nogood_cuts", ""),
            "Orbit no-good cuts": info.get(
                "orbit_invariant_nogood_cuts",
                "",
            ),
            "Reaction no-good cuts": info.get(
                "reaction_nogood_cuts",
                "",
            ),
            "Binary variables": info.get("n_binary_variables", ""),
            "Candidates after pruning": info.get(
                "n_candidates_after_pruning",
                "",
            ),
            "Atom constraints": info.get(
                "n_atom_balance_constraints",
                "",
            ),
            "Symmetry dominance prunes": info.get(
                "symmetry_dominance_prunes",
                "",
            ),
            "Singleton fast path": info.get(
                "singleton_fast_path",
                False,
            ),
        }
    )
    return row


def run_paths_benchmark(
    options: argparse.Namespace,
    paths: Sequence[str | Path],
) -> pd.DataFrame:
    """Run matched MILP configurations on explicit benchmark JSON paths."""
    paths = [Path(path).expanduser().resolve() for path in paths]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        preview = "\n".join(str(path) for path in missing[:10])
        raise FileNotFoundError(
            f"{len(missing)} NOG input file(s) are missing:\n{preview}"
        )

    output_csv = Path(options.output).expanduser().resolve()
    summary_grouping = getattr(options, "summary_grouping", "network_size")
    run_rows = (
        _load_run_rows(output_csv)
        if options.resume
        else pd.DataFrame(columns=RESULT_COLUMNS)
    )
    solve_mode = _solve_mode(options)
    for config_name in options.reference_configs:
        _reference_flags(config_name)

    jobs = [
        (path, config_name, repetition)
        for repetition in range(1, options.repeats + 1)
        for path in paths
        for config_name in options.reference_configs
        if not (
            options.resume
            and _completed(
                run_rows,
                network=path.stem,
                config=f"MILP-{config_name}",
                run=repetition,
                solve_mode=solve_mode,
            )
        )
    ]
    random.Random(options.random_seed).shuffle(jobs)

    for index, (path, config_name, repetition) in enumerate(jobs, start=1):
        print(
            f"[{index}/{len(jobs)}] {path.stem} | {config_name} | "
            f"{solve_mode} | run {repetition}",
            flush=True,
        )
        try:
            row = _run_once(
                path,
                repetition=repetition,
                config_name=config_name,
                options=options,
            )
            print(
                f"    time={row['Time (s)']:.3f}s, "
                f"sol={row['Sol.']}, correct={row['Correct sol.']}, "
                f"rounds={row['Solve rounds']}",
                flush=True,
            )
        except Exception as exception:
            flags = _reference_flags(config_name)
            row = _empty_row()
            row.update(
                {
                    "Network": path.stem,
                    "Network size": infer_network_size(path.stem, path),
                    "Data path": str(path.resolve()),
                    "Config.": f"MILP-{config_name}",
                    "Benchmark mode": options.benchmark_mode,
                    "Random seed": options.random_seed,
                    "Row type": "run",
                    "Run": repetition,
                    "M": flags["mass"],
                    "I/O": flags["io"],
                    "C": flags["composition"],
                    "F": False,
                    "S": flags["symmetry"],
                    "Status": "failed",
                    "Error": "".join(
                        traceback.format_exception_only(
                            type(exception),
                            exception,
                        )
                    ).strip(),
                    "Solve mode": solve_mode,
                    "Reference config": config_name,
                }
            )
            print(f"    FAILED: {row['Error']}", flush=True)

        run_rows = _replace_run(run_rows, row)
        _checkpoint(
            run_rows,
            output_csv,
            summary_grouping=summary_grouping,
        )

    _checkpoint(
        run_rows,
        output_csv,
        summary_grouping=summary_grouping,
    )
    print(f"\nSaved MILP benchmark results to:\n{output_csv}")
    return pd.read_csv(output_csv)


def run_benchmark(options: argparse.Namespace) -> pd.DataFrame:
    """Run all requested seeded NOG MILP jobs."""
    paths = network_paths(
        options.data_dir,
        sizes=options.sizes,
        seeds=options.seeds,
    )
    return run_paths_benchmark(options, paths)


def build_parser() -> argparse.ArgumentParser:
    """Perform the build parser operation.

    :return: Result of the operation.
    :rtype: argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--sizes", nargs="+", type=int, default=DEFAULT_SIZES)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument(
        "--reference-configs",
        nargs="+",
        default=DEFAULT_REFERENCE_CONFIGS,
        help="Backtracking configurations whose shared pruning settings are matched.",
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--benchmark-mode",
        choices=("performance", "diagnostic"),
        default="performance",
    )
    parser.add_argument(
        "--summary-grouping",
        choices=("network", "network_size"),
        default="network_size",
    )
    parser.add_argument(
        "--cache-policy",
        choices=("cold", "shared"),
        default="cold",
    )
    parser.add_argument("--first-solution", action="store_true")
    parser.add_argument("--max-solutions", type=int)
    parser.add_argument("--decimals", type=int, default=12)
    parser.add_argument("--objective", choices=("zero", "rank"), default="zero")
    parser.add_argument("--mip-msg", action="store_true")
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Application log verbosity.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Perform the main operation.

    :param argv: Value for ``argv``.
    :type argv: Sequence[str] | None
    :return: Result of the operation.
    :rtype: int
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
    if options.max_solutions is not None and options.max_solutions <= 0:
        parser.error("--max-solutions must be positive")

    try:
        import pulp  # noqa: F401
    except ImportError:
        parser.error("PuLP is required; install the repository requirements")

    run_benchmark(options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
