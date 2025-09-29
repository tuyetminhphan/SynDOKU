from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Mapping


# Shared SolveResult used by all backends.
@dataclass
class SolveResult:
    """
    Result container for solver output.
    """

    solutions: List[Dict[str, str]]
    elapsed_sec: float
    backend: str
    info: Optional[Mapping] = None


# Simple factory that returns solver instances by name.  Lazy-import backends.
def make_solver(name: str = "exhaustive", **opts):
    """
    Create a solver backend.

    Supported names:
      - "exhaustive" or "enum"
      - "backtracking" or "bt"
      - "pulp" or "mip"
    """
    nm = name.lower()
    if nm in ("exhaustive", "enum"):
        from .solver_enum import ExhaustiveSolver  # local import

        return ExhaustiveSolver(**opts)
    if nm in ("backtracking", "bt"):
        from .solver_bt import BacktrackingSolver  # local import

        return BacktrackingSolver(**opts)
    if nm in ("pulp", "mip", "milp"):
        from .solver_pulp import PulpSolver  # local import

        return PulpSolver(**opts)
    raise ValueError(f"Unknown solver backend: {name}")


__all__ = ["SolveResult", "make_solver"]
