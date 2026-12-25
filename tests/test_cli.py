"""Tests for :mod:`syndoku.cli`."""

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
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
            patch.object(
                cli, "TemplateValidation", return_value="template"
            ) as template,
            patch.object(cli, "BacktrackSolver") as solver_type,
        ):
            solver_type.return_value.solve.return_value = expected
            result = cli.solve_problem(problem)

        self.assertIs(result, expected)
        atom.assert_called_once_with()
        template.assert_called_once_with()
        solver_type.assert_called_once_with(atom="atom", temp="template")
        solver_type.return_value.solve.assert_called_once_with(
            problem,
            stop_at_first=False,
            fixed_assignment=None,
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
            patch.object(
                cli.ProblemJSON,
                "load_with_fixed_assignment",
                return_value=(problem, {}, {}),
            ) as load,
            patch.object(cli, "solve_problem", return_value=result) as solve,
            redirect_stdout(output),
        ):
            return_code = cli.main(["problem.json", "--example-id", "example-1"])

        self.assertEqual(return_code, 0)
        load.assert_called_once_with(
            Path("problem.json"),
            example_id="example-1",
        )
        solve.assert_called_once_with(problem, stop_at_first=False, fixed_assignment={})
        self.assertEqual(
            json.loads(output.getvalue()),
            {
                "backend": "backtrack",
                "elapsed_sec": 0.25,
                "solution_count": 1,
                "solutions": [{"A": "C"}],
            },
        )

    def test_main_solution_modes(self) -> None:
        problem = {
            "network": {"reactions": ["A+B>>C"]},
            "molecules": ["H2", "H4", "H6", "H8"],
        }
        expected = {
            ("H2", "H4", "H6"),
            ("H2", "H6", "H8"),
        }
        cases = (([], 2), (["--all-solutions"], 2), (["--first-solution"], 1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "problem.json"
            path.write_text(json.dumps(problem), encoding="utf-8")
            for options, count in cases:
                with self.subTest(options=options):
                    output = StringIO()
                    with redirect_stdout(output):
                        self.assertEqual(cli.main([str(path), *options]), 0)
                    result = json.loads(output.getvalue())
                    solutions = {
                        (solution["A"], solution["B"], solution["C"])
                        for solution in result["solutions"]
                    }
                    self.assertEqual(result["solution_count"], count)
                    self.assertEqual(len(result["solutions"]), count)
                    self.assertEqual(len(solutions), count)
                    self.assertTrue(solutions <= expected)

    def test_main_accepts_fixed_assignments_from_either_source(self) -> None:
        """Complete a pinned assignment supplied on the command line or in JSON."""
        example = {
            "id": "pinned",
            "network": {"reactions": ["A+B>>C"]},
            "molecules": [
                {"id": "m1", "formula": "H2"},
                {"id": "m2", "formula": "H2"},
                {"id": "m3", "formula": "H4"},
            ],
            "ground_truth": {"A": "m1", "B": "m2", "C": "m3"},
        }
        cases = (
            ({}, ["--fixed-assignments", "A=m2", "B=m1"]),
            ({"A": "m2"}, []),
            ({"A": "m2"}, ["--fixed-assignment", "A=m2", "--fixed-assignment", "B=m1"]),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "problems.json"
            for json_fixed, cli_fixed in cases:
                with self.subTest(json_fixed=json_fixed, cli_fixed=cli_fixed):
                    path.write_text(
                        json.dumps(
                            {
                                "examples": [
                                    {**example, "fixed_assignment": json_fixed},
                                    {
                                        **example,
                                        "id": "other",
                                        "fixed_assignment": {"A": "m1"},
                                    },
                                ]
                            }
                        ),
                        encoding="utf-8",
                    )
                    args = [
                        str(path),
                        "--example-id",
                        "pinned",
                        "--all-solutions",
                        *cli_fixed,
                    ]
                    output = StringIO()
                    with redirect_stdout(output):
                        self.assertEqual(cli.main(args), 0)
                    self.assertEqual(
                        json.loads(output.getvalue())["solutions"],
                        [{"A": "m2", "B": "m1", "C": "m3"}],
                    )

    def test_main_reports_invalid_fixed_assignments(self) -> None:
        """Report malformed, unknown, and conflicting values as usage errors."""
        example = {
            "network": {"reactions": ["2A>>B"]},
            "molecules": [{"id": "m1", "formula": "H2"}, {"id": "m2", "formula": "H4"}],
        }
        cases = (
            ({"A": "m1"}, ["A=m2"], "Conflicting fixed candidates"),
            ({}, ["A=m1", "A=m2"], "Conflicting fixed candidates"),
            ({}, ["A"], "Expected ENTITY=CANDIDATE"),
            ({"A": 1}, [], "candidate ID strings"),
            ({"A": "missing"}, [], "Unknown candidate"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "problem.json"
            for json_fixed, cli_fixed, message in cases:
                with self.subTest(json_fixed=json_fixed, cli_fixed=cli_fixed):
                    path.write_text(
                        json.dumps({**example, "fixed_assignment": json_fixed}),
                        encoding="utf-8",
                    )
                    args = [str(path)]
                    for entry in cli_fixed:
                        args.extend(["--fixed-assignment", entry])
                    error = StringIO()
                    with (
                        redirect_stderr(error),
                        self.assertRaises(SystemExit) as caught,
                    ):
                        cli.main(args)
                    self.assertEqual(caught.exception.code, 2)
                    self.assertIn(message, error.getvalue())

    def test_main_accepts_formula_strings_as_candidate_ids(self) -> None:
        """Use formula strings to identify fixed candidates from either input source."""
        example = {
            "network": {"reactions": ["A+B>>C"]},
            "molecules": ["C2H2", "H2", "C2H4"],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "problem.json"
            cases = (
                ({}, ["--fixed-assignment", "A=C2H2"]),
                ({"fixed_assignment": {"A": "C2H2"}}, []),
            )
            for extra, args in cases:
                with self.subTest(extra=extra, args=args):
                    path.write_text(json.dumps({**example, **extra}), encoding="utf-8")
                    output = StringIO()
                    with redirect_stdout(output):
                        self.assertEqual(
                            cli.main([str(path), *args, "--all-solutions"]), 0
                        )
                    self.assertEqual(
                        json.loads(output.getvalue())["solutions"],
                        [{"A": "C2H2", "B": "H2", "C": "C2H4"}],
                    )


if __name__ == "__main__":
    unittest.main()
