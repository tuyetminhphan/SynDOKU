"""Tests for :mod:`syndoku.cli`."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from syndoku import cli


class TestCommandLineInterface(unittest.TestCase):
    """Test CLI parsing, solver construction, and JSON output."""

    def test_solve_problem_enables_template_validation_for_rules(self) -> None:
        problem = SimpleNamespace(rules=["rule"])
        expected = object()
        with (
            patch.object(cli, "AtomBalance", return_value="atom") as atom,
            patch.object(cli, "TemplateValidation", return_value="template") as template,
            patch.object(cli, "BacktrackSolver") as solver_type,
        ):
            solver_type.return_value.solve.return_value = expected
            result = cli.solve_problem(problem, stop_at_first=False)

        self.assertIs(result, expected)
        atom.assert_called_once_with()
        template.assert_called_once_with()
        solver_type.assert_called_once_with(atom="atom", temp="template")
        solver_type.return_value.solve.assert_called_once_with(
            problem,
            stop_at_first=False,
        )

    def test_main_loads_problem_and_prints_json_result(self) -> None:
        problem = object()
        result = SimpleNamespace(
            backend="backtrack",
            elapsed_sec=0.25,
            solutions=[{"A": "C"}],
        )
        output = StringIO()
        with (
            patch.object(cli.ProblemJSON, "load", return_value=(problem, {})) as load,
            patch.object(cli, "solve_problem", return_value=result) as solve,
            redirect_stdout(output),
        ):
            return_code = cli.main(
                ["problem.json", "--example-id", "example-1", "--all-solutions"]
            )

        self.assertEqual(return_code, 0)
        load.assert_called_once_with(
            Path("problem.json"),
            example_id="example-1",
        )
        solve.assert_called_once_with(problem, stop_at_first=False)
        self.assertEqual(
            json.loads(output.getvalue()),
            {
                "backend": "backtrack",
                "elapsed_sec": 0.25,
                "solution_count": 1,
                "solutions": [{"A": "C"}],
            },
        )


if __name__ == "__main__":
    unittest.main()
