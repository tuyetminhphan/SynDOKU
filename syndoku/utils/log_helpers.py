"""Logging helpers shared by solver and benchmark code."""

from __future__ import annotations

import os
import logging
import json
from typing import Any, Dict, List, Mapping, Sequence, Optional


def setup_logging(
    log_level: str = "INFO", log_filename: str | os.PathLike[str] | None = None
) -> logging.Logger:
    """
    Configure and return a root logger that writes to console or a file.

    This helper resets existing handlers on the root logger and configures
    a simple formatter. If `log_filename` is provided the logger will append
    to that file (creating parent directories if necessary); otherwise it
    logs to the console (stderr) via the default StreamHandler.

    :param log_level: Logging level to set. Case-insensitive. Typical values:
                      ``'DEBUG'``, ``'INFO'``, ``'WARNING'``, ``'ERROR'``, ``'CRITICAL'``.
    :param log_filename: Optional path to a file where logs will be appended.
                         If ``None`` (default) logs are emitted to the console.

    :return: Configured root logger instance.

    :raises ValueError: If `log_level` is not a valid logging level name.

    **Example**

    .. code-block:: python

        logger = setup_logging(log_level="INFO")
    """
    log_format = "%(asctime)s - %(levelname)s - %(message)s"
    numeric_level = getattr(logging, log_level.upper(), None)

    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid log level: {log_level}")

    logger = logging.getLogger()
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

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


def solution_repr(solution: Mapping[str, str]) -> str:
    """
    Return a compact deterministic string for a complete solution.

    :param solution: Final solution mapping.
    :return: Compact representation.

    **Example**

    .. code-block:: python

        text = solution_repr({"A": "H2", "B": "H4"})
    """
    items = ", ".join(f"{k}={v}" for k, v in sorted(solution.items()))
    return "{" + items + "}"


def domains_summary(domains: Dict[str, List[str]]) -> str:
    """
    Return a short summary of domain sizes per entity label.

    :param domains: Domain mapping.
    :return: Summary string.

    **Example**

    .. code-block:: python

        text = domains_summary({"A": ["H2"], "B": ["H2", "H4"]})
    """
    return ", ".join(
        f"{entity_label}:{len(values)}" for entity_label, values in sorted(domains.items())
    )


def log_domains(
    logger: logging.Logger,
    domains: Dict[str, List[str]],
    title: str = "Domains after pruning",
) -> None:
    """
    Log domains for each entity label.

    :param logger: Logger instance.
    :param domains: Domain mapping.
    :param title: Header text for the log block.

    **Example**

    .. code-block:: python

        import logging
        log_domains(logging.getLogger(__name__), {"A": ["H2"]})
    """
    logger.info("%s", title)
    logger.info("Domain sizes: %s", domains_summary(domains))
    for entity_label in sorted(domains):
        logger.info("  %s: %s", entity_label, domains[entity_label])


def log_result_info(
    logger: logging.Logger,
    info: Dict[str, Any],
    solutions: Sequence[Mapping[str, str]],
    traces: Optional[Sequence[Any]] = None,
) -> None:
    """
    Log final solver info, solutions, and optionally pruning traces.

    :param logger: Logger that receives the messages.
    :param info: Structured solver statistics or result metadata.
    :param solutions: Assignments found by the solver.
    :param traces: Trace events to summarize or log.

    **Example**

    .. code-block:: python

        import logging
        log_result_info(logging.getLogger(__name__), result.info, result.solutions)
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
    :param solver_name: Solver name.
    :param solutions_n: Number of solutions found.
    :param elapsed: Elapsed seconds.
    :param explored: Optional number of explored states.
    :param log_tag: Optional prefix tag.
    :param suffix: Optional suffix text.

    **Example**

    .. code-block:: python

        import logging
        log_finish_solver(
            logging.getLogger(__name__),
            solver_name="backtrack",
            solutions_n=1,
            elapsed=0.02,
        )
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
    :return: Compact serialized trace.

    **Example**

    .. code-block:: python

        from syndoku.utils.trace import PruningTrace
        trace = PruningTrace(kind="precheck", event="nonconservative_network", result=False)
        text = trace_repr(trace)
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
    :param traces: Trace events to log.
    :param title: Header text for the trace block.
    :param summary_level: Logging level for the trace count.
    :param event_level: Logging level for individual events.
    :param max_events: Optional maximum number of trace events to print.

    **Example**

    .. code-block:: python

        import logging
        log_pruning_traces(logging.getLogger(__name__), solver.last_traces)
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
