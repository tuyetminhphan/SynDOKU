from __future__ import annotations

import os
import logging
import json
from typing import Any, Dict, List, Mapping, Sequence, Optional

from ..Solver.solver import PartialAssignment, PartialUnknownSolveResult


def setup_logging(log_level: str = "INFO", log_filename: str = None) -> logging.Logger:
    """
    Configure and return a root logger that writes to console or a file.

    This helper resets existing handlers on the root logger and configures
    a simple formatter. If `log_filename` is provided the logger will append
    to that file (creating parent directories if necessary); otherwise it
    logs to the console (stderr) via the default StreamHandler.

    :param log_level: Logging level to set. Case-insensitive. Typical values:
                      ``'DEBUG'``, ``'INFO'``, ``'WARNING'``, ``'ERROR'``, ``'CRITICAL'``.
    :type log_level: str
    :param log_filename: Optional path to a file where logs will be appended.
                         If ``None`` (default) logs are emitted to the console.
    :type log_filename: str or None

    :return: Configured root logger instance.
    :rtype: logging.Logger

    :raises ValueError: If `log_level` is not a valid logging level name.
    """
    log_format = "%(asctime)s - %(levelname)s - %(message)s"
    numeric_level = getattr(logging, log_level.upper(), None)

    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {log_level}")

    logger = logging.getLogger()
    logger.handlers.clear()  # Efficiently remove all existing handlers

    if log_filename:
        # Ensure target directory exists before configuring file handler
        parent_dir = os.path.dirname(log_filename)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        logging.basicConfig(
            level=numeric_level, format=log_format, filename=log_filename, filemode="a"
        )
    else:
        logging.basicConfig(level=numeric_level, format=log_format)

    return logger


def state_repr(state: PartialAssignment) -> str:
    """
    Return a compact string representation of a partial assignment.

    :param state: Partial assignment.
    :type state: PartialAssignment
    :return: Compact representation.
    :rtype: str
    """
    known = dict(sorted(state.known.items()))
    unknown = dict(sorted(state.unknown.items()))
    return f"known={known}, unknown={unknown}"


def solution_repr(solution: Mapping[str, str]) -> str:
    """
    Return a compact deterministic string for a complete solution.

    :param solution: Final solution mapping.
    :type solution: Mapping[str, str]
    :return: Compact representation.
    :rtype: str
    """
    items = ", ".join(f"{k}={v}" for k, v in sorted(solution.items()))
    return "{" + items + "}"


def domains_summary(domains: Dict[str, List[str]]) -> str:
    """
    Return a short summary of domain sizes per letter.

    :param domains: Domain mapping.
    :type domains: Dict[str, List[str]]
    :return: Summary string.
    :rtype: str
    """
    return ", ".join(
        f"{letter}:{len(values)}"
        for letter, values in sorted(domains.items())
    )


def log_domains(
    logger: logging.Logger,
    domains: Dict[str, List[str]],
    title: str = "Domains after pruning",
) -> None:
    """
    Log domains for each letter.

    :param logger: Logger instance.
    :type logger: logging.Logger
    :param domains: Domain mapping.
    :type domains: Dict[str, List[str]]
    :param title: Header text for the log block.
    :type title: str
    """
    logger.info("%s", title)
    logger.info("Domain sizes: %s", domains_summary(domains))
    for letter in sorted(domains):
        logger.info("  %s: %s", letter, domains[letter])


def log_result_info(
    logger: logging.Logger,
    info: Dict[str, Any],
    solutions: Sequence[Mapping[str, str]],
    traces: Optional[Sequence[Any]] = None,
) -> None:
    """
    Log final solver info, solutions, and optionally pruning traces.
    """
    logger.info("Solver result info:")
    for key in sorted(info):
        logger.info("  %s: %r", key, info[key])

    logger.info("Final solutions (%d):", len(solutions))
    for idx, sol in enumerate(solutions, start=1):
        logger.info("  [%d] %s", idx, solution_repr(sol))

    if traces is not None:
        log_pruning_traces(
            logger,
            traces,
            title="Solver last_traces",
        )


def log_partial_unknown_result(
    logger: logging.Logger,
    result: PartialUnknownSolveResult,
) -> None:
    """
    Log derived fields stored in PartialUnknownSolveResult.

    :param logger: Logger instance.
    :type logger: logging.Logger
    :param result: Final partial-unknown solve result.
    :type result: PartialUnknownSolveResult
    """
    logger.info("PartialUnknownSolveResult derived data:")

    logger.info(
        "  collapsed_support (%d letters):",
        len(result.collapsed_support),
    )
    for letter in sorted(result.collapsed_support):
        logger.info(
            "    %s: %s",
            letter,
            result.collapsed_support[letter],
        )

    logger.info(
        "  candidate_count_map (%d letters): %s",
        len(result.candidate_count_map),
        dict(sorted(result.candidate_count_map.items())),
    )

    logger.info(
        "  fixed_letter_map (%d letters): %s",
        len(result.fixed_letter_map),
        dict(sorted(result.fixed_letter_map.items())),
    )

    logger.info(
        "  ambiguous_letter_map (%d letters):",
        len(result.ambiguous_letter_map),
    )
    for letter in sorted(result.ambiguous_letter_map):
        logger.info(
            "    %s: %s",
            letter,
            result.ambiguous_letter_map[letter],
        )


def log_finish_solver(
    logger: logging.Logger,
    *,
    solver_name: str,
    solutions_n: int,
    elapsed: float,
    explored: int | None = None,
    log_tag: str = "",
    suffix: str = "",
) -> None:
    """
    Log standard solver completion message.

    :param logger: Logger instance.
    :type logger: logging.Logger
    :param solver_name: Solver name.
    :type solver_name: str
    :param solutions_n: Number of solutions found.
    :type solutions_n: int
    :param elapsed: Elapsed seconds.
    :type elapsed: float
    :param explored: Optional number of explored states.
    :type explored: int | None
    :param log_tag: Optional prefix tag.
    :type log_tag: str
    :param suffix: Optional suffix text.
    :type suffix: str
    """
    if explored is None:
        logger.info(
            "%sFinished %s%s: %d solution(s) in %.3f s",
            log_tag,
            solver_name,
            suffix,
            solutions_n,
            elapsed,
        )
    else:
        logger.info(
            "%sFinished %s%s: %d solution(s) in %.3f s after exploring %d state(s)",
            log_tag,
            solver_name,
            suffix,
            solutions_n,
            elapsed,
            explored,
        )

def trace_repr(trace: Any) -> str:
    """
    Return a compact JSON-like representation of a pruning trace.

    :param trace: Trace object, usually PruningTrace.
    :type trace: Any
    :return: Compact serialized trace.
    :rtype: str
    """
    if hasattr(trace, "to_dict") and callable(trace.to_dict):
        payload = trace.to_dict()
    elif isinstance(trace, Mapping):
        payload = dict(trace)
    else:
        return repr(trace)

    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def log_pruning_traces(
    logger: logging.Logger,
    traces: Optional[Sequence[Any]],
    *,
    title: str = "Pruning traces",
    summary_level: int = logging.INFO,
    event_level: int = logging.DEBUG,
    max_events: Optional[int] = None,
) -> None:
    """
    Log pruning / validation trace events.

    The summary is logged at ``summary_level``. Individual trace events are
    logged at ``event_level`` so detailed traces appear when logging is set to
    DEBUG.

    :param logger: Logger instance.
    :type logger: logging.Logger
    :param traces: Trace events to log.
    :type traces: Optional[Sequence[Any]]
    :param title: Header text for the trace block.
    :type title: str
    :param summary_level: Logging level for the trace count.
    :type summary_level: int
    :param event_level: Logging level for individual events.
    :type event_level: int
    :param max_events: Optional maximum number of trace events to print.
    :type max_events: Optional[int]
    """
    trace_list = list(traces or [])

    logger.log(
        summary_level,
        "%s: %d event(s)",
        title,
        len(trace_list),
    )

    if not trace_list:
        return

    shown = trace_list if max_events is None else trace_list[:max_events]

    for idx, trace in enumerate(shown, start=1):
        logger.log(
            event_level,
            "  trace[%d/%d]: %s",
            idx,
            len(trace_list),
            trace_repr(trace),
        )

    if max_events is not None and len(trace_list) > max_events:
        logger.log(
            event_level,
            "  ... %d more trace event(s) omitted",
            len(trace_list) - max_events,
        )