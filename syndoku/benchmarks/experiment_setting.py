"""Implementation helpers for :mod:`syndoku.benchmarks.experiment_setting`."""

from __future__ import annotations
import gc
import json
import math
import random
import re
import signal
import traceback
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TypeVar

import pandas as pd

from syndoku.benchmarks.check_result import assess_solve_result
from syndoku.benchmarks.load_data import from_json
from syndoku.chem.utils import canonicalize_smiles, clear_chemistry_caches
from syndoku.validation.atom_balance import AtomBalance
from syndoku.validation import (
    TemplateValidation,
    clear_template_validation_caches,
)
from syndoku.solvers.backtrack import BacktrackSolver
from syndoku.symmetry.base import Orbit


# =============================================================================
# Default settings
# =============================================================================

DEFAULT_RUN_TIMEOUT_SEC = 30 * 60

T = TypeVar("T")


class BenchmarkTimeoutError(TimeoutError):
    """Raised when one benchmark solve exceeds its wall-clock limit."""


def call_with_timeout(
    function: Callable[[], T],
    timeout_sec: float | None,
) -> T:
    """Call ``function`` with a Unix wall-clock timeout.

    ``None`` disables the limit. The benchmark runs on Linux, where
    ``setitimer`` can interrupt the Python backtracking search without moving
    the solve into another process and changing its cache/timing behavior.
    """
    if timeout_sec is None:
        return function()

    seconds = float(timeout_sec)
    if seconds <= 0:
        raise ValueError("timeout_sec must be positive or None.")

    if not hasattr(signal, "SIGALRM") or not hasattr(signal, "setitimer"):
        raise RuntimeError(
            "Per-run wall-clock timeouts require SIGALRM and signal.setitimer."
        )

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)

    def raise_timeout(signum: int, frame: Any) -> None:
        """Perform the raise timeout operation.

        :param signum: Value for ``signum``.
        :type signum: int
        :param frame: Value for ``frame``.
        :type frame: Any
        :return: Result of the operation.
        :rtype: None
        """
        del signum, frame
        raise BenchmarkTimeoutError(f"Benchmark solve exceeded {seconds:g} seconds.")

    signal.signal(signal.SIGALRM, raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)

    try:
        return function()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0 or previous_timer[1] > 0:
            signal.setitimer(
                signal.ITIMER_REAL,
                previous_timer[0],
                previous_timer[1],
            )


DEFAULT_BASE_SOLVER_KWARGS = {
    "decimals": 12,
    "max_iters": 1000,
    "propagate_temp": False,
    "explicit_h": False,
    "implicit_temp": False,
}


def _make_default_configuration(
    *,
    mass: bool = False,
    io: bool = False,
    composition: bool = False,
    frontier: bool = False,
    symmetry: bool = False,
) -> dict[str, Any]:
    """Build one ablation configuration on the common solver baseline."""
    return {
        "M": bool(mass),
        "I/O": bool(io),
        "C": bool(composition),
        "F": bool(frontier),
        "S": bool(symmetry),
        "solver_kwargs": {
            "mass": bool(mass),
            "io": bool(io),
            "composition": bool(composition),
            "frontier": bool(frontier),
            "sbds": bool(symmetry),
            "sbdd": bool(symmetry),
            "lex_leader": bool(symmetry),
        },
    }


DEFAULT_CONFIGURATIONS = {
    # Atom balance + template validation baseline.
    "B0": _make_default_configuration(),
    # Individual pruning components.
    "B1": _make_default_configuration(mass=True),
    "B2": _make_default_configuration(io=True),
    "B3": _make_default_configuration(composition=True),
    # Combined pruning components.
    "B4": _make_default_configuration(mass=True, io=True),
    "B5": _make_default_configuration(
        mass=True,
        composition=True,
    ),
    "B6": _make_default_configuration(
        io=True,
        composition=True,
    ),
    "B7": _make_default_configuration(
        mass=True,
        io=True,
        composition=True,
    ),
    # Frontier-scheduled pruning configurations without symmetry breaking.
    "B8": _make_default_configuration(
        mass=True,
        frontier=True,
    ),
    "B9": _make_default_configuration(
        composition=True,
        frontier=True,
    ),
    "B10": _make_default_configuration(
        mass=True,
        io=True,
        frontier=True,
    ),
    "B11": _make_default_configuration(
        io=True,
        composition=True,
        frontier=True,
    ),
    "B12": _make_default_configuration(
        mass=True,
        io=True,
        composition=True,
        frontier=True,
    ),
    "B13": _make_default_configuration(
        composition=True,
        frontier=True,
        symmetry=True,
    ),
    "B14": _make_default_configuration(
        mass=True,
        io=True,
        frontier=True,
        symmetry=True,
    ),
    "B15": _make_default_configuration(
        io=True,
        composition=True,
        frontier=True,
        symmetry=True,
    ),
    "B16": _make_default_configuration(
        mass=True,
        io=True,
        composition=True,
        frontier=True,
        symmetry=True,
    ),
}


CONFIG_COLUMNS = [
    "M",
    "I/O",
    "C",
    "F",
    "S",
]


EXCLUDED_CSV_COLUMNS = [
    "Study ID",
    "Code fingerprint",
    "Config fingerprint",
    "Data SHA256",
    "SynKit version",
    "Cache policy",
    "Job order",
]


NUMERIC_COLUMNS = [
    "Time (s)",
    "Sol.",
    "Correct sol.",
    "Nodes",
    "Bal.",
    "Mech.",
    "Dom. red.",
]


RESULT_COLUMNS = [
    "Network",
    "Network size",
    "Data path",
    "Config.",
    "Benchmark mode",
    "Random seed",
    "Row type",
    "Run",
    *CONFIG_COLUMNS,
    *NUMERIC_COLUMNS,
    "Status",
    "Error",
]


# =============================================================================
# General helpers
# =============================================================================


def safe_int(value: Any, default: int = 0) -> int:
    """Perform the safe int operation.

    :param value: Value for ``value``.
    :type value: Any
    :param default: Value for ``default``.
    :type default: int
    :return: Result of the operation.
    :rtype: int
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def safe_float(value: Any, default: float = math.nan) -> float:
    """Perform the safe float operation.

    :param value: Value for ``value``.
    :type value: Any
    :param default: Value for ``default``.
    :type default: float
    :return: Result of the operation.
    :rtype: float
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def get_mapping_value(
    mapping: Mapping[str, Any] | None,
    key: str,
    default: int = 0,
) -> int:
    """Perform the get mapping value operation.

    :param mapping: Value for ``mapping``.
    :type mapping: Mapping[str, Any] | None
    :param key: Value for ``key``.
    :type key: str
    :param default: Value for ``default``.
    :type default: int
    :return: Result of the operation.
    :rtype: int
    """
    if mapping is None:
        return default

    return safe_int(mapping.get(key, default), default)


def normalize_path(path: str | Path) -> str:
    """Perform the normalize path operation.

    :param path: Value for ``path``.
    :type path: str | Path
    :return: Result of the operation.
    :rtype: str
    """
    return str(Path(path).expanduser().resolve())


def normalize_cache_policy(policy: str) -> str:
    """Normalize benchmark cache handling."""
    normalized = str(policy).strip().lower().replace("-", "_")
    aliases = {"clear": "cold", "isolated": "cold", "warm": "shared"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"cold", "shared"}:
        raise ValueError("cache_policy must be 'cold' or 'shared'.")
    return normalized


def normalize_job_order(order: str) -> str:
    """Normalize benchmark job scheduling."""
    normalized = str(order).strip().lower().replace("-", "_")
    aliases = {"blocked": "config_major", "shuffle": "random"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"interleaved", "random", "config_major"}:
        raise ValueError(
            "job_order must be 'interleaved', 'random', or 'config_major'."
        )
    return normalized


def clear_benchmark_caches() -> None:
    """Reset known process-global caches before one cold timed solve."""
    clear_template_validation_caches()
    clear_chemistry_caches()
    gc.collect()


def infer_network_name(path: str | Path) -> str:
    """
    Infer a network name from the JSON filename.

    Examples
    --------
    network_21.json -> network_21
    nog_50_50.json  -> nog_50_50
    """
    return Path(path).stem


def infer_network_size(
    network_name: str,
    path: str | Path | None = None,
) -> int | str:
    """Infer ``|X|`` from a network name, filename, or SynDOKU JSON file."""
    candidates = [str(network_name)]
    if path is not None:
        candidates.append(Path(path).stem)

    for candidate in candidates:
        match = re.search(
            r"(?:^|[_-])(?:network|nog)[_-]?(\d+)(?:[_-]|$)",
            candidate,
            flags=re.IGNORECASE,
        )
        if match:
            return int(match.group(1))

    if path is None:
        return ""

    json_path = Path(path)
    if not json_path.exists():
        return ""

    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        metadata = data.get("meta", {})
        if metadata.get("n_molecules") is not None:
            return int(metadata["n_molecules"])

        examples = data.get("examples", [])
        if examples:
            example = examples[0]
            pool = example.get("molecules") or example.get("ground_truth") or {}
            return len(pool)
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return ""

    return ""


def ensure_result_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add missing result columns when loading an older CSV.
    """
    df = df.copy()
    df = df.drop(columns=EXCLUDED_CSV_COLUMNS, errors="ignore")

    # Before benchmark modes were recorded, every run unconditionally enabled
    # solver traces.  Classify those rows as diagnostic so a new performance
    # run is never skipped or averaged together with trace-instrumented timing.
    if "Benchmark mode" not in df.columns:
        df["Benchmark mode"] = "diagnostic"
    else:
        df["Benchmark mode"] = (
            df["Benchmark mode"].fillna("diagnostic").replace("", "diagnostic")
        )

    for column in RESULT_COLUMNS:
        if column not in df.columns:
            df[column] = ""

    missing_size = pd.to_numeric(df["Network size"], errors="coerce").isna()
    if missing_size.any():
        df.loc[missing_size, "Network size"] = df.loc[missing_size].apply(
            lambda row: infer_network_size(
                str(row.get("Network", "")),
                (
                    None
                    if pd.isna(row.get("Data path"))
                    or not str(row.get("Data path", "")).strip()
                    else str(row.get("Data path"))
                ),
            ),
            axis=1,
        )

    return df[RESULT_COLUMNS]


def normalize_benchmark_mode(mode: str) -> str:
    """Normalize the trace/timing mode used by one benchmark study."""
    normalized = str(mode).strip().lower()
    if normalized not in {"performance", "diagnostic"}:
        raise ValueError("benchmark_mode must be 'performance' or 'diagnostic'.")
    return normalized


def canonicalize_ground_truth(
    ground_truth: Mapping[str, str],
) -> dict[str, str]:
    """Perform the canonicalize ground truth operation.

    :param ground_truth: Value for ``ground_truth``.
    :type ground_truth: Mapping[str, str]
    :return: Result of the operation.
    :rtype: dict[str, str]
    """
    return {
        str(letter): canonicalize_smiles(smiles)
        for letter, smiles in ground_truth.items()
    }


def load_problem_and_ground_truth(
    path: str | Path,
) -> tuple[Any, dict[str, str]]:
    """Perform the load problem and ground truth operation.

    :param path: Value for ``path``.
    :type path: str | Path
    """
    problem, ground_truth = from_json(
        path=str(path),
        detect_symmetry=True,
        reaction_pattern_order="ascending",
    )

    return problem, canonicalize_ground_truth(ground_truth)


# =============================================================================
# Configuration loading and validation
# =============================================================================


def validate_configuration(
    config_name: str,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Validate and normalize one solver configuration.
    """
    required_flags = CONFIG_COLUMNS

    missing = [flag for flag in required_flags if flag not in config]

    if missing:
        raise ValueError(f"Configuration {config_name!r} is missing flags: {missing}")

    normalized = {flag: bool(config[flag]) for flag in required_flags}

    solver_kwargs = config.get("solver_kwargs", {})

    if not isinstance(solver_kwargs, Mapping):
        raise TypeError(f"{config_name!r}.solver_kwargs must be a mapping.")

    normalized["solver_kwargs"] = dict(solver_kwargs)

    return normalized


def normalize_configurations(
    configurations: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Perform the normalize configurations operation.

    :param configurations: Value for ``configurations``.
    :type configurations: Mapping[str, Mapping[str, Any]]
    :return: Result of the operation.
    :rtype: dict[str, dict[str, Any]]
    """
    return {
        str(config_name): validate_configuration(
            str(config_name),
            config,
        )
        for config_name, config in configurations.items()
    }


def load_configurations_from_json(
    path: str | Path,
) -> dict[str, dict[str, Any]]:
    """
    Load configurations from a JSON file.

    Expected format
    ---------------
    {
        "B0": {
            "M": false,
            "I/O": false,
            "C": false,
            "F": false,
            "S": false,
            "solver_kwargs": {
                "mass": false
            }
        }
    }
    """
    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, Mapping):
        raise TypeError(
            "The configuration JSON must contain an object mapping "
            "configuration names to configuration dictionaries."
        )

    return normalize_configurations(data)


def select_configurations(
    configurations: Mapping[str, Mapping[str, Any]],
    config_names: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Select particular configurations.

    If config_names is None, all configurations are used.
    """
    normalized = normalize_configurations(configurations)

    if config_names is None:
        return normalized

    selected: dict[str, dict[str, Any]] = {}

    for name in config_names:
        name = str(name)

        if name not in normalized:
            raise KeyError(
                f"Unknown configuration {name!r}. "
                f"Available configurations: {list(normalized)}"
            )

        selected[name] = normalized[name]

    return selected


# =============================================================================
# Input network normalization
# =============================================================================


def normalize_networks(
    data_paths: str | Path | Sequence[str | Path] | Mapping[str, str | Path],
) -> dict[str, str]:
    """
    Normalize input data paths.

    Accepted forms
    --------------

    One file:
        "data/network_21.json"

    Several files:
        [
            "data/network_21.json",
            "data/network_30.json",
        ]

    Explicit network names:
        {
            "NOG-21": "data/network_21.json",
            "NOG-30": "data/network_30.json",
        }
    """
    if isinstance(data_paths, Mapping):
        networks = {
            str(name): normalize_path(path) for name, path in data_paths.items()
        }

    elif isinstance(data_paths, (str, Path)):
        normalized_path = normalize_path(data_paths)

        networks = {infer_network_name(normalized_path): normalized_path}

    else:
        networks = {}

        for path in data_paths:
            normalized_path = normalize_path(path)
            name = infer_network_name(normalized_path)

            if name in networks:
                raise ValueError(
                    f"Duplicate inferred network name {name!r}. "
                    "Pass a mapping with explicit names instead."
                )

            networks[name] = normalized_path

    if not networks:
        raise ValueError("No input network files were supplied.")

    for network_name, network_path in networks.items():
        if not Path(network_path).exists():
            raise FileNotFoundError(
                f"Network {network_name!r} does not exist: " f"{network_path}"
            )

    return networks


def order_benchmark_jobs(
    jobs: Sequence[Mapping[str, Any]],
    *,
    job_order: str = "interleaved",
    random_seed: int = 0,
) -> list[dict[str, Any]]:
    """Order jobs reproducibly, preferring one config per repeat block.

    ``interleaved`` groups jobs by network and repetition, then applies a
    seeded shuffle within each group. This prevents all repetitions of one
    configuration from occupying the same temporal/cache block.
    """
    ordered = [dict(job) for job in jobs]
    mode = normalize_job_order(job_order)
    rng = random.Random(int(random_seed))

    if mode == "config_major":
        return ordered
    if mode == "random":
        rng.shuffle(ordered)
        return ordered

    network_rank: dict[str, int] = {}
    for job in ordered:
        name = str(job["network_name"])
        network_rank.setdefault(name, len(network_rank))

    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for job in ordered:
        key = (str(job["network_name"]), int(job["repetition"]))
        grouped.setdefault(key, []).append(job)

    result: list[dict[str, Any]] = []
    keys = sorted(grouped, key=lambda item: (item[1], network_rank[item[0]]))
    for key in keys:
        block = grouped[key]
        rng.shuffle(block)
        result.extend(block)
    return result


# =============================================================================
# Trace aggregation
# =============================================================================


def trace_domain_reduction(trace: Any) -> int:
    """
    Count candidate values removed by one trace event.
    """
    before_sizes = getattr(trace, "before_sizes", None) or {}
    after_sizes = getattr(trace, "after_sizes", None) or {}

    letters = set(before_sizes) | set(after_sizes)

    return sum(
        max(
            0,
            safe_int(before_sizes.get(letter, 0))
            - safe_int(after_sizes.get(letter, 0)),
        )
        for letter in letters
    )


def trace_is_prune(trace: Any) -> bool:
    """
    Count only non-exact pruning events.

    AtomBalance and TemplateValidation checks are reported separately.
    """
    kind = str(getattr(trace, "kind", "") or "").lower()

    if kind == "exact":
        return False

    if trace_domain_reduction(trace) > 0:
        return True

    result = getattr(trace, "result", None)

    event = str(getattr(trace, "event", "") or "").lower()

    prune_keywords = (
        "prune",
        "wipeout",
        "contradiction",
        "failure",
        "failed",
        "nogood",
        "dominance",
        "lex",
    )

    return result is False and any(keyword in event for keyword in prune_keywords)


def aggregate_traces(
    traces: Sequence[Any] | None,
) -> dict[str, Any]:
    """Perform the aggregate traces operation.

    :param traces: Value for ``traces``.
    :type traces: Sequence[Any] | None
    :return: Result of the operation.
    :rtype: dict[str, Any]
    """
    traces = list(traces or [])

    event_counts: Counter[str] = Counter()
    kind_counts: Counter[str] = Counter()

    total_domain_reductions = 0
    total_pruning_events = 0

    for trace in traces:
        kind = str(getattr(trace, "kind", "") or "")
        event = str(getattr(trace, "event", "") or "")

        kind_counts[kind] += 1
        event_counts[f"{kind}:{event}"] += 1

        total_domain_reductions += trace_domain_reduction(trace)

        if trace_is_prune(trace):
            total_pruning_events += 1

    return {
        "domain_reductions": total_domain_reductions,
        "pruning_count": total_pruning_events,
        "trace_count": len(traces),
        "trace_event_counts": dict(event_counts),
        "trace_kind_counts": dict(kind_counts),
    }


# =============================================================================
# Solver construction
# =============================================================================


def make_solver(
    config: Mapping[str, Any],
    base_solver_kwargs: Mapping[str, Any] | None = None,
) -> BacktrackSolver:
    """Perform the make solver operation.

    :param config: Value for ``config``.
    :type config: Mapping[str, Any]
    :param base_solver_kwargs: Value for ``base_solver_kwargs``.
    :type base_solver_kwargs: Mapping[str, Any] | None
    :return: Result of the operation.
    :rtype: BacktrackSolver
    """
    shared_solver_kwargs = dict(
        DEFAULT_BASE_SOLVER_KWARGS if base_solver_kwargs is None else base_solver_kwargs
    )

    solver_kwargs = dict(shared_solver_kwargs)
    solver_kwargs.update(config["solver_kwargs"])
    return BacktrackSolver(
        atom=AtomBalance(),
        temp=TemplateValidation(),
        **solver_kwargs,
    )


# =============================================================================
# One benchmark repetition
# =============================================================================


def run_once(
    *,
    network_name: str,
    network_path: str | Path,
    config_name: str,
    config: Mapping[str, Any],
    repetition: int,
    base_solver_kwargs: Mapping[str, Any] | None = None,
    benchmark_mode: str = "performance",
    cache_policy: str = "cold",
    random_seed: int = 0,
    timeout_sec: float | None = DEFAULT_RUN_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Perform the run once operation.

    :param network_name: Value for ``network_name``.
    :type network_name: str
    :param network_path: Value for ``network_path``.
    :type network_path: str | Path
    :param config_name: Value for ``config_name``.
    :type config_name: str
    :param config: Value for ``config``.
    :type config: Mapping[str, Any]
    :param repetition: Value for ``repetition``.
    :type repetition: int
    :param base_solver_kwargs: Value for ``base_solver_kwargs``.
    :type base_solver_kwargs: Mapping[str, Any] | None
    :param benchmark_mode: Value for ``benchmark_mode``.
    :type benchmark_mode: str
    :param cache_policy: Value for ``cache_policy``.
    :type cache_policy: str
    :param random_seed: Value for ``random_seed``.
    :type random_seed: int
    :param timeout_sec: Value for ``timeout_sec``.
    :type timeout_sec: float | None
    :return: Result of the operation.
    :rtype: dict[str, Any]
    """
    benchmark_mode = normalize_benchmark_mode(benchmark_mode)
    cache_policy = normalize_cache_policy(cache_policy)
    collect_traces = benchmark_mode == "diagnostic"

    problem, ground_truth_canonical = load_problem_and_ground_truth(network_path)

    solver = make_solver(
        config,
        base_solver_kwargs=base_solver_kwargs,
    )

    if cache_policy == "cold":
        # Clear immediately before the timer starts. Problem parsing and solver
        # construction remain outside the solve-time measurement, while no
        # prior configuration can prime process-global chemistry/template data.
        clear_benchmark_caches()

    result = call_with_timeout(
        lambda: solver.solve(
            problem=problem,
            stop_at_first=False,
            traces=collect_traces,
        ),
        timeout_sec,
    )

    result_info = result.info or {}
    stats = result_info.get("stats", {}) or {}

    constraint_checks = stats.get("constraint_checks", {}) or {}

    traces = list(getattr(solver, "last_traces", []) or [])

    trace_summary = aggregate_traces(traces)

    analysis = getattr(solver, "last_analysis", None)
    orbit_objects = tuple(
        Orbit.from_any(orbit)
        for orbit in (analysis.symmetry_orbits if analysis is not None else ())
    )

    result.info["orbits"] = orbit_objects
    result.info["orbits_count"] = len(orbit_objects)

    assessment = assess_solve_result(
        ground_truth_canonical,
        result,
    )

    correct_solution_indices = assessment.get("correct_solution_indices", []) or []

    solution_count = safe_int(
        result_info.get(
            "solution_count",
            len(result.solutions),
        )
    )

    atom_balance_checks = get_mapping_value(
        constraint_checks,
        "AtomBalance",
    )

    mechanism_checks = get_mapping_value(
        constraint_checks,
        "TemplateValidation",
    )

    row = {
        "Network": network_name,
        "Network size": infer_network_size(network_name, network_path),
        "Data path": normalize_path(network_path),
        "Config.": config_name,
        "Benchmark mode": benchmark_mode,
        "Random seed": int(random_seed),
        "Row type": "run",
        "Run": repetition,
        "M": bool(config["M"]),
        "I/O": bool(config["I/O"]),
        "C": bool(config["C"]),
        "F": bool(config["F"]),
        "S": bool(config["S"]),
        "Time (s)": safe_float(result.elapsed_sec),
        "Sol.": solution_count,
        "Correct sol.": len(correct_solution_indices),
        "Nodes": safe_int(stats.get("nodes")),
        # Numbers of exact checks.
        "Bal.": atom_balance_checks,
        "Mech.": mechanism_checks,
        # Domain/search pruning diagnostics.
        "Dom. red.": (
            safe_int(trace_summary["domain_reductions"]) if collect_traces else math.nan
        ),
        "Status": "ok",
        "Error": "",
    }
    return row


def make_failed_row(
    *,
    network_name: str,
    network_path: str | Path,
    config_name: str,
    config: Mapping[str, Any],
    repetition: int,
    exception: Exception,
    benchmark_mode: str = "performance",
    random_seed: int = 0,
) -> dict[str, Any]:
    """Perform the make failed row operation.

    :param network_name: Value for ``network_name``.
    :type network_name: str
    :param network_path: Value for ``network_path``.
    :type network_path: str | Path
    :param config_name: Value for ``config_name``.
    :type config_name: str
    :param config: Value for ``config``.
    :type config: Mapping[str, Any]
    :param repetition: Value for ``repetition``.
    :type repetition: int
    :param exception: Value for ``exception``.
    :type exception: Exception
    :param benchmark_mode: Value for ``benchmark_mode``.
    :type benchmark_mode: str
    :param random_seed: Value for ``random_seed``.
    :type random_seed: int
    :return: Result of the operation.
    :rtype: dict[str, Any]
    """
    row = {
        "Network": network_name,
        "Network size": infer_network_size(network_name, network_path),
        "Data path": normalize_path(network_path),
        "Config.": config_name,
        "Benchmark mode": normalize_benchmark_mode(benchmark_mode),
        "Random seed": int(random_seed),
        "Row type": "run",
        "Run": repetition,
        "M": bool(config["M"]),
        "I/O": bool(config["I/O"]),
        "C": bool(config["C"]),
        "F": bool(config["F"]),
        "S": bool(config["S"]),
        "Status": "failed",
        "Error": (f"{repr(exception)}\n" f"{traceback.format_exc()}"),
    }

    for column in NUMERIC_COLUMNS:
        row[column] = math.nan

    return row


# =============================================================================
# Existing CSV handling
# =============================================================================


def load_existing_results(
    csv_path: str | Path | None,
) -> pd.DataFrame:
    """
    Load an existing result CSV.

    Old mean/std/median/IQR rows are retained initially, but they will be
    removed before new summary rows are calculated.
    """
    if csv_path is None:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    csv_path = Path(csv_path)

    if not csv_path.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS)

    existing = pd.read_csv(csv_path)

    return ensure_result_columns(existing)


def get_existing_run_rows(
    existing_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Keep only individual run rows.

    Existing mean/std/median/IQR rows are discarded because they must be
    recalculated after appending new runs.
    """
    if existing_df.empty:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    rows = existing_df.copy()

    if "Row type" not in rows.columns:
        rows["Row type"] = "run"

    rows["Row type"] = rows["Row type"].fillna("run").astype(str).str.lower()

    rows = rows.loc[rows["Row type"] == "run"].copy()

    return ensure_result_columns(rows)


def matching_existing_runs(
    run_rows_df: pd.DataFrame,
    *,
    network_name: str,
    network_path: str | Path,
    config_name: str,
    config: Mapping[str, Any] | None = None,
    benchmark_mode: str = "performance",
    random_seed: int | None = None,
) -> pd.DataFrame:
    """
    Find existing rows for one benchmark series.

    Data path is included in the identity so that two different files with the
    same display name are not accidentally merged.
    """
    if run_rows_df.empty:
        return run_rows_df.copy()

    normalized_path = normalize_path(network_path)

    network_match = run_rows_df["Network"].astype(str) == str(network_name)

    config_match = run_rows_df["Config."].astype(str) == str(config_name)

    if config is not None:

        def stored_bool(value: Any) -> bool:
            """Perform the stored bool operation.

            :param value: Value for ``value``.
            :type value: Any
            :return: Result of the operation.
            :rtype: bool
            """
            if pd.isna(value):
                return False
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes"}
            return bool(value)

        for column in CONFIG_COLUMNS:
            expected = bool(config[column])
            stored = run_rows_df[column].map(stored_bool)
            config_match &= stored == expected

    mode_match = run_rows_df["Benchmark mode"].astype(
        str
    ).str.lower() == normalize_benchmark_mode(benchmark_mode)

    if random_seed is None:
        seed_match = True
    else:
        seed_match = pd.to_numeric(run_rows_df["Random seed"], errors="coerce") == int(
            random_seed
        )

    if "Data path" in run_rows_df.columns:
        stored_paths = run_rows_df["Data path"].fillna("").astype(str)

        path_match = stored_paths == normalized_path

        # Backward compatibility:
        # rows from older CSV files may not contain Data path.
        path_match = path_match | (stored_paths == "")
    else:
        path_match = True

    return run_rows_df.loc[
        network_match & config_match & mode_match & seed_match & path_match
    ].copy()


def completed_run_numbers(
    run_rows_df: pd.DataFrame,
    *,
    network_name: str,
    network_path: str | Path,
    config_name: str,
    config: Mapping[str, Any] | None = None,
    benchmark_mode: str = "performance",
    only_successful: bool = True,
    random_seed: int | None = None,
) -> set[int]:
    """
    Return already completed run numbers for one study.
    """
    matched = matching_existing_runs(
        run_rows_df,
        network_name=network_name,
        network_path=network_path,
        config_name=config_name,
        config=config,
        benchmark_mode=benchmark_mode,
        random_seed=random_seed,
    )

    if only_successful and "Status" in matched.columns:
        matched = matched.loc[matched["Status"].astype(str).str.lower() == "ok"]

    numbers: set[int] = set()

    for value in matched["Run"]:
        try:
            numbers.add(int(float(value)))
        except (TypeError, ValueError):
            continue

    return numbers


def next_run_number(
    run_rows_df: pd.DataFrame,
    *,
    network_name: str,
    network_path: str | Path,
    config_name: str,
    config: Mapping[str, Any] | None = None,
    benchmark_mode: str = "performance",
    random_seed: int | None = None,
) -> int:
    """Perform the next run number operation.

    :param run_rows_df: Value for ``run_rows_df``.
    :type run_rows_df: pd.DataFrame
    :param network_name: Value for ``network_name``.
    :type network_name: str
    :param network_path: Value for ``network_path``.
    :type network_path: str | Path
    :param config_name: Value for ``config_name``.
    :type config_name: str
    :param config: Value for ``config``.
    :type config: Mapping[str, Any] | None
    :param benchmark_mode: Value for ``benchmark_mode``.
    :type benchmark_mode: str
    :param random_seed: Value for ``random_seed``.
    :type random_seed: int | None
    :return: Result of the operation.
    :rtype: int
    """
    matched = matching_existing_runs(
        run_rows_df,
        network_name=network_name,
        network_path=network_path,
        config_name=config_name,
        config=config,
        benchmark_mode=benchmark_mode,
        random_seed=random_seed,
    )

    numbers = []

    for value in matched["Run"]:
        try:
            numbers.append(int(float(value)))
        except (TypeError, ValueError):
            continue

    return max(numbers, default=0) + 1


# =============================================================================
# Summary rows
# =============================================================================


def make_summary_rows(  # noqa: C901
    run_rows_df: pd.DataFrame,
    *,
    summary_grouping: str = "network",
) -> pd.DataFrame:
    """
    Recalculate mean, sample standard deviation, median, and interquartile
    range using successful runs.

    ``network`` summarizes repetitions of each individual input file.
    ``network_size`` summarizes independent network files having the same
    ``|X|``; this is the appropriate mode for the seeded NOG experiment.
    """
    if run_rows_df.empty:
        return pd.DataFrame(columns=run_rows_df.columns)

    successful_runs = run_rows_df.loc[
        (run_rows_df["Status"].astype(str).str.lower() == "ok")
        & (run_rows_df["Benchmark mode"].astype(str).str.lower() == "performance")
    ].copy()

    if successful_runs.empty:
        return pd.DataFrame(columns=run_rows_df.columns)

    for column in NUMERIC_COLUMNS:
        successful_runs[column] = pd.to_numeric(
            successful_runs[column],
            errors="coerce",
        )

    summary_grouping = str(summary_grouping).strip().lower().replace("-", "_")
    if summary_grouping not in {"network", "network_size"}:
        raise ValueError("summary_grouping must be 'network' or 'network_size'.")

    if summary_grouping == "network_size":
        successful_runs["Network size"] = pd.to_numeric(
            successful_runs["Network size"],
            errors="coerce",
        )
        successful_runs = successful_runs.loc[
            successful_runs["Network size"].notna()
        ].copy()
        grouping_columns = [
            "Network size",
            "Config.",
            "Benchmark mode",
            *CONFIG_COLUMNS,
        ]
    else:
        grouping_columns = [
            "Network",
            "Network size",
            "Data path",
            "Config.",
            "Benchmark mode",
            "Random seed",
            *CONFIG_COLUMNS,
        ]

    mean_rows = (
        successful_runs.groupby(
            grouping_columns,
            dropna=False,
            sort=False,
        )[NUMERIC_COLUMNS]
        .mean()
        .reset_index()
    )

    std_rows = (
        successful_runs.groupby(
            grouping_columns,
            dropna=False,
            sort=False,
        )[NUMERIC_COLUMNS]
        .std(ddof=1)
        .reset_index()
    )

    median_rows = (
        successful_runs.groupby(
            grouping_columns,
            dropna=False,
            sort=False,
        )[NUMERIC_COLUMNS]
        .median()
        .reset_index()
    )

    grouped_numeric = successful_runs.groupby(
        grouping_columns,
        dropna=False,
        sort=False,
    )[NUMERIC_COLUMNS]
    iqr_rows = (
        grouped_numeric.quantile(0.75) - grouped_numeric.quantile(0.25)
    ).reset_index()

    if summary_grouping == "network_size":
        for frame in (mean_rows, std_rows, median_rows, iqr_rows):
            frame["Network"] = frame["Network size"].map(
                lambda value: f"NOG-{int(value)}"
            )
            frame["Data path"] = ""
            frame["Random seed"] = ""

    mean_rows["Row type"] = "mean"
    mean_rows["Run"] = "mean"
    mean_rows["Status"] = "summary"
    mean_rows["Error"] = ""

    std_rows["Row type"] = "std"
    std_rows["Run"] = "std"
    std_rows["Status"] = "summary"
    std_rows["Error"] = ""

    median_rows["Row type"] = "median"
    median_rows["Run"] = "median"
    median_rows["Status"] = "summary"
    median_rows["Error"] = ""

    iqr_rows["Row type"] = "iqr"
    iqr_rows["Run"] = "iqr"
    iqr_rows["Status"] = "summary"
    iqr_rows["Error"] = ""

    for column in run_rows_df.columns:
        if column not in mean_rows.columns:
            mean_rows[column] = ""

        if column not in std_rows.columns:
            std_rows[column] = ""

        if column not in median_rows.columns:
            median_rows[column] = ""

        if column not in iqr_rows.columns:
            iqr_rows[column] = ""

    return pd.concat(
        [
            mean_rows[run_rows_df.columns],
            std_rows[run_rows_df.columns],
            median_rows[run_rows_df.columns],
            iqr_rows[run_rows_df.columns],
        ],
        ignore_index=True,
    )


# =============================================================================
# Final table ordering
# =============================================================================


def sort_combined_results(
    combined_df: pd.DataFrame,
    *,
    network_order: Sequence[str],
    config_order: Sequence[str],
    summary_grouping: str = "network",
) -> pd.DataFrame:
    """Perform the sort combined results operation.

    :param combined_df: Value for ``combined_df``.
    :type combined_df: pd.DataFrame
    :param network_order: Value for ``network_order``.
    :type network_order: Sequence[str]
    :param config_order: Value for ``config_order``.
    :type config_order: Sequence[str]
    :param summary_grouping: Value for ``summary_grouping``.
    :type summary_grouping: str
    :return: Result of the operation.
    :rtype: pd.DataFrame
    """
    result = combined_df.copy()

    network_rank = {name: index for index, name in enumerate(network_order)}

    config_rank = {name: index for index, name in enumerate(config_order)}

    row_type_rank = {
        "run": 0,
        "mean": 1,
        "std": 2,
        "median": 3,
        "iqr": 4,
    }

    mode_rank = {
        "performance": 0,
        "diagnostic": 1,
    }

    result["_network_order"] = (
        result["Network"].map(network_rank).fillna(len(network_rank) + 1)
    )

    result["_config_order"] = (
        result["Config."].map(config_rank).fillna(len(config_rank) + 1)
    )

    result["_mode_order"] = (
        result["Benchmark mode"].astype(str).str.lower().map(mode_rank).fillna(999)
    )

    result["_row_type_order"] = (
        result["Row type"].astype(str).str.lower().map(row_type_rank).fillna(999)
    )

    def run_sort_key(row: pd.Series) -> int:
        """Perform the run sort key operation.

        :param row: Value for ``row``.
        :type row: pd.Series
        :return: Result of the operation.
        :rtype: int
        """
        if str(row["Row type"]).lower() != "run":
            return 999_999

        try:
            return int(float(row["Run"]))
        except (TypeError, ValueError):
            return 999_999

    result["_run_order"] = result.apply(
        run_sort_key,
        axis=1,
    )

    result["_network_size_order"] = pd.to_numeric(
        result["Network size"],
        errors="coerce",
    ).fillna(float("inf"))

    summary_grouping = str(summary_grouping).strip().lower().replace("-", "_")
    if summary_grouping == "network_size":
        sort_columns = [
            "_network_size_order",
            "_config_order",
            "_mode_order",
            "_row_type_order",
            "_network_order",
            "_run_order",
        ]
    else:
        sort_columns = [
            "_network_order",
            "_config_order",
            "_mode_order",
            "_row_type_order",
            "_run_order",
        ]

    result = (
        result.sort_values(
            sort_columns,
            kind="stable",
        )
        .drop(
            columns=[
                "_network_order",
                "_config_order",
                "_mode_order",
                "_row_type_order",
                "_run_order",
                "_network_size_order",
            ]
        )
        .reset_index(drop=True)
    )

    return result


def build_combined_results(
    run_rows_df: pd.DataFrame,
    *,
    network_order: Sequence[str],
    config_order: Sequence[str],
    summary_grouping: str = "network",
) -> pd.DataFrame:
    """Perform the build combined results operation.

    :param run_rows_df: Value for ``run_rows_df``.
    :type run_rows_df: pd.DataFrame
    :param network_order: Value for ``network_order``.
    :type network_order: Sequence[str]
    :param config_order: Value for ``config_order``.
    :type config_order: Sequence[str]
    :param summary_grouping: Value for ``summary_grouping``.
    :type summary_grouping: str
    :return: Result of the operation.
    :rtype: pd.DataFrame
    """
    run_rows_df = ensure_result_columns(run_rows_df)

    summary_df = make_summary_rows(
        run_rows_df,
        summary_grouping=summary_grouping,
    )

    combined_df = pd.concat(
        [
            run_rows_df,
            summary_df,
        ],
        ignore_index=True,
    )

    return sort_combined_results(
        combined_df,
        network_order=network_order,
        config_order=config_order,
        summary_grouping=summary_grouping,
    )


# =============================================================================
# Main benchmark function
# =============================================================================


def run_ablation_benchmark(  # noqa: C901
    *,
    data_paths: str | Path | Sequence[str | Path] | Mapping[str, str | Path],
    output_csv: str | Path,
    configurations: Mapping[str, Mapping[str, Any]] | None = None,
    config_names: Sequence[str] | None = None,
    repeats: int = 6,
    existing_csv: str | Path | None = None,
    base_solver_kwargs: Mapping[str, Any] | None = None,
    benchmark_mode: str = "performance",
    cache_policy: str = "cold",
    job_order: str = "interleaved",
    random_seed: int = 0,
    resume: bool = True,
    retry_failed: bool = True,
    summary_grouping: str = "network",
    timeout_sec: float | None = DEFAULT_RUN_TIMEOUT_SEC,
) -> pd.DataFrame:
    """
    Run benchmark studies and append them to an existing CSV.

    Parameters
    ----------
    data_paths:
        One JSON path, a sequence of JSON paths, or a mapping of
        network-name -> JSON path.

    configurations:
        Mapping of configuration names to configuration dictionaries.
        DEFAULT_CONFIGURATIONS is used when omitted.

    config_names:
        Optional subset of configuration names to run.

    repeats:
        Desired total number of successful repetitions per
        network/configuration when resume=True.

        With resume=False, this is the number of additional new runs.

    existing_csv:
        Existing CSV to continue. When omitted, output_csv is used as the
        existing file when it already exists.

    output_csv:
        File in which old and new results are saved.

    base_solver_kwargs:
        Shared BacktrackSolver keyword arguments.

    benchmark_mode:
        ``"performance"`` disables trace construction for representative
        timings. ``"diagnostic"`` enables traces and populates trace-derived
        columns. The two modes have separate run identities and summaries.

    cache_policy:
        ``"cold"`` clears known process-global chemistry/template caches just
        before every timed solve. ``"shared"`` preserves warm caches and should
        be used only when that steady-state behavior is explicitly desired.

    job_order:
        ``"interleaved"`` (recommended) runs one seeded, shuffled configuration
        block per network/repetition. ``"random"`` shuffles every pending job;
        ``"config_major"`` preserves the legacy B0xN, B1xN, ... ordering.

    random_seed:
        Seed controlling reproducible interleaved/random job ordering.

    resume:
        When True, skip already completed successful run numbers and run only
        the missing repetitions up to `repeats`.

        Example:
            existing runs = 1, 2, 3
            repeats = 6
            new runs = 4, 5, 6

        When False, always append `repeats` additional runs.

    retry_failed:
        When True, failed run numbers do not count as completed and may be
        attempted again.

    summary_grouping:
        ``"network"`` calculates summaries over repeated solves of each file.
        ``"network_size"`` calculates summaries across successful input files
        with the same molecule count.

    timeout_sec:
        Maximum wall-clock time for one solver run. The default is 1,800
        seconds (30 minutes). A timed-out run is saved as failed and the
        benchmark continues with the next job. Use ``None`` to disable.
    """
    if repeats <= 0:
        raise ValueError("repeats must be positive.")

    benchmark_mode = normalize_benchmark_mode(benchmark_mode)
    cache_policy = normalize_cache_policy(cache_policy)
    job_order = normalize_job_order(job_order)
    random_seed = int(random_seed)
    summary_grouping = str(summary_grouping).strip().lower().replace("-", "_")
    if summary_grouping not in {"network", "network_size"}:
        raise ValueError("summary_grouping must be 'network' or 'network_size'.")

    networks = normalize_networks(data_paths)

    all_configs = (
        deepcopy(DEFAULT_CONFIGURATIONS) if configurations is None else configurations
    )

    selected_configs = select_configurations(
        all_configs,
        config_names=config_names,
    )

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if existing_csv is None and output_csv.exists():
        existing_csv = output_csv

    existing_df = load_existing_results(existing_csv)
    run_rows_df = get_existing_run_rows(existing_df)

    # Put existing network/configuration names first, then newly supplied ones.
    existing_network_order = (
        run_rows_df["Network"].dropna().astype(str).drop_duplicates().tolist()
    )

    existing_config_order = (
        run_rows_df["Config."].dropna().astype(str).drop_duplicates().tolist()
    )

    network_order = existing_network_order + [
        name for name in networks if name not in existing_network_order
    ]

    config_order = existing_config_order + [
        name for name in selected_configs if name not in existing_config_order
    ]

    planned_jobs: list[dict[str, Any]] = []

    for network_name, network_path in networks.items():
        for config_name, config in selected_configs.items():
            if resume:
                completed = completed_run_numbers(
                    run_rows_df,
                    network_name=network_name,
                    network_path=network_path,
                    config_name=config_name,
                    config=config,
                    benchmark_mode=benchmark_mode,
                    only_successful=retry_failed,
                    random_seed=random_seed,
                )

                run_numbers = [
                    run_number
                    for run_number in range(1, repeats + 1)
                    if run_number not in completed
                ]

            else:
                first_run = next_run_number(
                    run_rows_df,
                    network_name=network_name,
                    network_path=network_path,
                    config_name=config_name,
                    config=config,
                    benchmark_mode=benchmark_mode,
                    random_seed=random_seed,
                )

                run_numbers = list(
                    range(
                        first_run,
                        first_run + repeats,
                    )
                )

            for run_number in run_numbers:
                planned_jobs.append(
                    {
                        "network_name": network_name,
                        "network_path": network_path,
                        "config_name": config_name,
                        "config": config,
                        "repetition": run_number,
                    }
                )

    planned_jobs = order_benchmark_jobs(
        planned_jobs,
        job_order=job_order,
        random_seed=random_seed,
    )

    total_jobs = len(planned_jobs)

    if total_jobs == 0:
        print(
            "No new runs are required. "
            "The existing CSV already contains the requested repetitions."
        )

        final_df = build_combined_results(
            run_rows_df,
            network_order=network_order,
            config_order=config_order,
            summary_grouping=summary_grouping,
        )

        final_df.to_csv(
            output_csv,
            index=False,
        )

        return final_df

    for job_index, job in enumerate(planned_jobs, start=1):
        network_name = str(job["network_name"])
        network_path = str(job["network_path"])
        config_name = str(job["config_name"])
        config = dict(job["config"])
        repetition = int(job["repetition"])
        print(
            f"[{job_index}/{total_jobs}] "
            f"{network_name} | "
            f"{config_name} | "
            f"{benchmark_mode} | "
            f"run {repetition}"
        )

        try:
            row = run_once(
                network_name=network_name,
                network_path=network_path,
                config_name=config_name,
                config=config,
                repetition=repetition,
                base_solver_kwargs=base_solver_kwargs,
                benchmark_mode=benchmark_mode,
                cache_policy=cache_policy,
                random_seed=random_seed,
                timeout_sec=timeout_sec,
            )

            trace_metrics = ""
            if benchmark_mode == "diagnostic":
                trace_metrics = f", dom_red={row['Dom. red.']}"

            print(
                "    "
                f"time={row['Time (s)']:.3f}s, "
                f"sol={row['Sol.']}, "
                f"correct={row['Correct sol.']}, "
                f"nodes={row['Nodes']}, "
                f"bal={row['Bal.']}, "
                f"mech={row['Mech.']}"
                f"{trace_metrics}"
            )

        except Exception as exception:
            outcome = (
                "TIMED OUT"
                if isinstance(exception, BenchmarkTimeoutError)
                else "FAILED"
            )
            print(f"    {outcome}: {exception}")

            row = make_failed_row(
                network_name=network_name,
                network_path=network_path,
                config_name=config_name,
                config=config,
                repetition=repetition,
                exception=exception,
                benchmark_mode=benchmark_mode,
                random_seed=random_seed,
            )

        # Remove an older row with the same run identity.
        # This is useful when retrying a previously failed run.
        if not run_rows_df.empty:
            same_network = run_rows_df["Network"].astype(str) == str(network_name)

            same_config = run_rows_df["Config."].astype(str) == str(config_name)

            same_mode = (
                run_rows_df["Benchmark mode"].astype(str).str.lower() == benchmark_mode
            )

            same_seed = (
                pd.to_numeric(run_rows_df["Random seed"], errors="coerce")
                == random_seed
            )

            same_run = (
                pd.to_numeric(
                    run_rows_df["Run"],
                    errors="coerce",
                )
                == repetition
            )

            stored_paths = run_rows_df["Data path"].fillna("").astype(str)

            same_path = (stored_paths == normalize_path(network_path)) | (
                stored_paths == ""
            )

            run_rows_df = run_rows_df.loc[
                ~(
                    same_network
                    & same_config
                    & same_mode
                    & same_seed
                    & same_run
                    & same_path
                )
            ].copy()

        new_row_df = pd.DataFrame([row])
        if run_rows_df.empty:
            run_rows_df = ensure_result_columns(new_row_df)
        else:
            run_rows_df = pd.concat(
                [run_rows_df, new_row_df],
                ignore_index=True,
            )

        # Recalculate mean/std/median/IQR and save after every completed run.
        checkpoint_df = build_combined_results(
            run_rows_df,
            network_order=network_order,
            config_order=config_order,
            summary_grouping=summary_grouping,
        )

        checkpoint_df.to_csv(
            output_csv,
            index=False,
        )

        gc.collect()

    final_df = build_combined_results(
        run_rows_df,
        network_order=network_order,
        config_order=config_order,
        summary_grouping=summary_grouping,
    )

    final_df.to_csv(
        output_csv,
        index=False,
    )

    print(f"\nSaved all results to:\n{output_csv}")

    return final_df
