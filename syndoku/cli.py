"""Command-line interface for solving SynDOKU JSON problems."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping, Sequence

from syndoku.models.problem import Problem
from syndoku.models.problem_io import ProblemJSON
from syndoku.models.result import SolveResult
from syndoku.solvers.backtrack import BacktrackSolver
from syndoku.validation.atom_balance import AtomBalance
from syndoku.validation.template_validation import TemplateValidation


def solve_problem(
    problem: Problem,
    *,
    stop_at_first: bool = False,
    fixed_assignment: Mapping[str, str] | None = None,
) -> SolveResult:
    """
    Solve a fully specified SynDOKU problem.
    Reaction-rule validation is enabled automatically when the problem
    contains a rule library.

    :param problem: Reaction network and candidate libraries to use.
    :param stop_at_first: Whether to stop after finding the first solution.
    :param fixed_assignment: Entity labels mapped to candidate IDs to hold fixed.
    :return: Solutions and solver metadata.

    **Example**

    .. code-block:: pycon

        >>> from syndoku.cli import solve_problem
        >>> from syndoku.models import ProblemBuilder
        >>> problem = ProblemBuilder.from_strings(
        ...     reactions=["2A>>B"], molecular_formulas={"m1": "H2", "m2": "H4"}
        ... )
        >>> result = solve_problem(problem, fixed_assignment={"A": "m1"})
        >>> result.solutions
        [{'A': 'm1', 'B': 'm2'}]
    """
    template_validation = TemplateValidation() if problem.rules else None
    solver = BacktrackSolver(
        atom=AtomBalance(),
        temp=template_validation,
    )
    return solver.solve(
        problem, stop_at_first=stop_at_first, fixed_assignment=fixed_assignment
    )


def build_parser() -> argparse.ArgumentParser:
    """
    Create the command-line parser.

    :return: Configured argument parser.

    **Example**

    .. code-block:: python

        parser = build_parser()
        parser.print_help()
    """
    parser = argparse.ArgumentParser(
        prog="syndoku",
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
    search_mode = parser.add_mutually_exclusive_group()
    search_mode.add_argument(
        "--first-solution",
        dest="stop_at_first",
        action="store_true",
        help="stop after the first valid assignment",
    )
    search_mode.add_argument(
        "--all-solutions",
        dest="stop_at_first",
        action="store_false",
        help="enumerate all solutions (default)",
    )
    parser.set_defaults(stop_at_first=False)
    parser.add_argument(
        "--fixed-assignment",
        action="append",
        default=[],
        metavar="ENTITY=CANDIDATE",
        help="hold one entity assignment fixed (repeatable, combines with JSON assignments)",
    )
    parser.add_argument(
        "--fixed-assignments",
        dest="fixed_assignment",
        action="extend",
        nargs="+",
        metavar="ENTITY=CANDIDATE",
        help="hold multiple entity assignments fixed (give the problem path first)",
    )
    return parser


def _merge_fixed_assignments(
    from_json: Mapping[str, str], from_cli: Sequence[str]
) -> dict[str, str]:
    """
    Combine fixed assignments from the JSON example and command line.

    :param from_json: Fixed entity assignments in the selected JSON problem.
    :param from_cli: Command-line entries using ``ENTITY=CANDIDATE``.
    :return: Combined fixed assignment.
    :raises ValueError: If an entry lacks an entity or separator, or conflicts
        with a fixed value already supplied for the same entity.

    **Example**

    .. code-block:: pycon

        >>> _merge_fixed_assignments({"A": "m1"}, ["B=C=C"])
        {'A': 'm1', 'B': 'C=C'}
    """
    fixed = dict(from_json)
    for entry in from_cli:
        entity_label, separator, candidate = entry.partition("=")
        if not separator or not entity_label:
            raise ValueError(
                f"Expected ENTITY=CANDIDATE for --fixed-assignment, got {entry!r}."
            )
        previous = fixed.setdefault(entity_label, candidate)
        if previous != candidate:
            raise ValueError(
                f"Conflicting fixed candidates for entity {entity_label!r}: "
                f"{previous!r} and {candidate!r}."
            )
    return fixed


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run the command-line interface.

    :param argv: Command-line arguments without the program name. Use ``None`` for the
        process arguments.
    :return: Process exit status.

    **Example**

    .. code-block:: pycon

        >>> import json
        >>> from contextlib import redirect_stdout
        >>> from io import StringIO
        >>> from pathlib import Path
        >>> from tempfile import TemporaryDirectory
        >>> from syndoku.cli import main
        >>> from syndoku.models import ProblemBuilder
        >>> from syndoku.models.problem_io import ProblemJSON
        >>> problem = ProblemBuilder.from_strings(
        ...     reactions=["2A>>B"], molecular_formulas={"m1": "H2", "m2": "H4"}
        ... )
        >>> with TemporaryDirectory() as directory:
        ...     path = Path(directory) / "problem.json"
        ...     ProblemJSON.dump(problem, path)
        ...     output = StringIO()
        ...     with redirect_stdout(output):
        ...         exit_code = main([str(path), "--fixed-assignment", "A=m1"])
        ...
        >>> exit_code, json.loads(output.getvalue())["solutions"]
        (0, [{'A': 'm1', 'B': 'm2'}])
    """
    parser = build_parser()
    options = parser.parse_args(argv)

    try:
        problem, _, json_fixed_assignment = ProblemJSON.load_with_fixed_assignment(
            options.problem,
            example_id=options.example_id,
        )
        fixed_assignment = _merge_fixed_assignments(
            json_fixed_assignment, options.fixed_assignment
        )
        result = solve_problem(
            problem,
            stop_at_first=options.stop_at_first,
            fixed_assignment=fixed_assignment,
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    output = {
        "backend": result.backend,
        "elapsed_sec": result.elapsed_sec,
        "solution_count": len(result.solutions),
        "solutions": result.solutions,
    }
    print(json.dumps(output, indent=2))
    return 0
