#!/usr/bin/env python3
"""Load a SynDOKU problem and solve it with backtracking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from syndoku.models.problem import Problem
from syndoku.models.problem_io import ProblemJSON
from syndoku.models.result import SolveResult
from syndoku.solvers.backtrack import BacktrackSolver
from syndoku.validation.atom_balance import AtomBalance
from syndoku.validation.template_validation import TemplateValidation


def solve_problem(
    problem: Problem,
    *,
    stop_at_first: bool = True,
) -> SolveResult:
    """Solve a fully specified SynDOKU problem.

    Reaction-rule validation is enabled automatically when the problem
    contains a rule library.
    """
    template_validation = TemplateValidation() if problem.rules else None
    solver = BacktrackSolver(
        atom=AtomBalance(),
        temp=template_validation,
    )
    return solver.solve(problem, stop_at_first=stop_at_first)


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Solve a SynDOKU JSON problem with the backtracking solver.",
    )
    parser.add_argument(
        "problem",
        type=Path,
        help="path to a SynDOKU JSON problem",
    )
    parser.add_argument(
        "--example-id",
        help="example ID when the JSON file contains multiple examples",
    )
    parser.add_argument(
        "--all-solutions",
        action="store_true",
        help="continue searching after the first solution",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface."""
    parser = build_parser()
    options = parser.parse_args(argv)

    try:
        problem, _ = ProblemJSON.load(
            options.problem,
            example_id=options.example_id,
        )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    result = solve_problem(
        problem,
        stop_at_first=not options.all_solutions,
    )
    output = {
        "backend": result.backend,
        "elapsed_sec": result.elapsed_sec,
        "solution_count": len(result.solutions),
        "solutions": result.solutions,
    }
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
