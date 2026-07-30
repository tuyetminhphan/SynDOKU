"""Solver factory."""

from typing import Any


def make_solver(name: str = "exhaustive", **options: Any) -> Any:
    """Create a supported solver backend."""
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
