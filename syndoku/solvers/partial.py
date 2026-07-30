"""Backtracking solver for partial species information."""

from __future__ import annotations

from typing import Optional

from ..validation.base import Constraint
from ..models.problem import Problem
from ..templates.backend import ReactionBackend
from ..models.result import SolveResult
from .backtrack import BacktrackSolver


class PartialSolver(BacktrackSolver):
    """Backtracking solver for assignments that may contain unknown species.

    Closed-domain template propagation remains implemented by
    :class:`BacktrackSolver`. This subclass only owns options that alter the
    search into partial/unknown mode.
    """

    def __init__(
        self,
        *,
        atom: Optional[Constraint] = None,
        temp: Optional[Constraint] = None,
        unknown_token: Optional[str] = None,
        allow_generated: bool = False,
        allow_rule_gaps: bool = False,
        stop_when_frontier_exhausted: bool = True,
        invert_template: bool = True,
        map_backwards: bool = False,
        rule_backend: Optional[ReactionBackend] = None,
        **backtrack_options,
    ) -> None:
        super().__init__(
            atom=atom,
            temp=temp,
            rule_backend=rule_backend,
            **backtrack_options,
        )
        self.allow_unknown = True
        self.unknown_token = unknown_token
        self.allow_generated = bool(allow_generated)
        self.allow_rule_gaps = bool(allow_rule_gaps)
        self.stop_when_frontier_exhausted = bool(stop_when_frontier_exhausted)
        self.invert_template = bool(invert_template)
        self.map_backwards = bool(map_backwards)

    def solve(
        self,
        problem: Problem,
        stop_at_first: bool = False,
        traces: bool = False,
    ) -> SolveResult:
        result = super().solve(
            problem,
            stop_at_first=stop_at_first,
            traces=traces,
        )
        result.backend = "partial"
        return result


__all__ = ["PartialSolver"]
