"""Tests for :mod:`syndoku.utils.log_helpers`."""

import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from syndoku.utils.log_helpers import (
    domains_summary,
    log_domains,
    log_finish_solver,
    log_pruning_traces,
    log_result_info,
    setup_logging,
    solution_repr,
    trace_repr,
)
from syndoku.utils.trace import PruningTrace


class TestLogHelpers(unittest.TestCase):
    """Test deterministic representations and emitted logging calls."""

    def test_setup_and_representations(self) -> None:
        """Configure stream/file logging and reject invalid levels."""
        self.assertEqual(solution_repr({"B": "2", "A": "1"}), "{A=1, B=2}")
        self.assertEqual(domains_summary({"B": ["x"], "A": ["x", "y"]}), "A:2, B:1")
        trace = PruningTrace(kind="domain", event="x")
        self.assertIn('"event": "x"', trace_repr(trace))
        self.assertEqual(trace_repr({"b": 2}), '{"b": 2}')
        self.assertEqual(trace_repr(object()).startswith("<object"), True)
        setup_logging("INFO")
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "nested" / "test.log"
            setup_logging("DEBUG", str(target)).debug("written")
            logging.shutdown()
            self.assertTrue(target.is_file())
            setup_logging("INFO")
        with self.assertRaises(ValueError):
            setup_logging("invalid")

    def test_logging_blocks(self) -> None:
        """Emit domain, result, finish, and trace log blocks."""
        logger = Mock()
        log_domains(logger, {"B": ["x"], "A": ["y"]}, title="D")
        self.assertGreaterEqual(logger.info.call_count, 4)
        logger.reset_mock()
        trace = PruningTrace(kind="domain", event="x")
        log_result_info(logger, {"b": 2}, [{"A": "x"}], [trace])
        self.assertTrue(logger.info.called)
        self.assertTrue(logger.log.called)
        log_finish_solver(
            logger,
            solver_name="solver",
            solutions_n=1,
            elapsed=0.1,
        )
        log_finish_solver(
            logger,
            solver_name="solver",
            solutions_n=1,
            elapsed=0.1,
            explored=3,
        )
        logger.reset_mock()
        log_pruning_traces(logger, [], title="empty")
        self.assertEqual(logger.log.call_count, 1)
        logger.reset_mock()
        log_pruning_traces(logger, [trace, trace], max_events=1)
        self.assertGreaterEqual(logger.log.call_count, 3)


if __name__ == "__main__":
    unittest.main()
