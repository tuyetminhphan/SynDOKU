"""Solver factory."""

from typing import Any


def make_solver(name: str = "exhaustive", **options: Any) -> Any:
    """
    Create a supported solver backend.

    :param name: Name of the solver backend.
    :param options: Keyword arguments forwarded to the selected solver's constructor.
    :return: Solver instance for the requested backend.

    **Example**

    .. code-block:: pycon

        >>> from syndoku.solvers.factory import make_solver
        >>> solver = make_solver("backtrack", mass=True)
        >>> type(solver).__name__
        'BacktrackSolver'
    """
    normalized = name.lower()

    if normalized in {"exhaustive", "enum"}:
        from .exhaustive import ExhaustiveSolver

        return ExhaustiveSolver(**options)

    if normalized in {"backtrack", "bt"}:
        from .backtrack import BacktrackSolver

        return BacktrackSolver(**options)

    if normalized in {"partial", "part"}:
        from .partial import PartialSolver

        return PartialSolver(**options)

    if normalized in {"pulp", "mip", "milp"}:
        from .milp import MILPSolver

        return MILPSolver(**options)

    raise ValueError(f"Unknown solver backend: {name}")


__all__ = ["make_solver"]
