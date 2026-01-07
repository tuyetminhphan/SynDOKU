from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Mapping


@dataclass
class SolveResult:
    """
    Result container for solver output.
    """

    solutions: List[Dict[str, str]]
    elapsed_sec: float
    backend: str
    info: Optional[Mapping] = None

    def __post_init__(self) -> None:
        # Canonicalize each solution: sort by letter alphabetically
        self.solutions = [
            {k: sol[k] for k in sorted(sol)}
            for sol in self.solutions
        ]

def make_solver(name: str = "exhaustive", **opts):
    """
    Create a solver backend.

    Supported names:
      - "exhaustive" or "enum"
      - "backtrack" or "bt"
      - "pulp" or "mip"
    """
    nm = name.lower()
    if nm in ("exhaustive", "enum"):
        from .solver_enum import ExhaustiveSolver

        return ExhaustiveSolver(**opts)
    if nm in ("backtrack", "bt"):
        from .solver_backtrack import BacktrackSolver

        return BacktrackSolver(**opts)
    if nm in ("pulp", "mip", "milp"):
        from .solver_pulp import PulpSolver

        return PulpSolver(**opts)
    raise ValueError(f"Unknown solver backend: {name}")


__all__ = ["SolveResult", "make_solver"]
