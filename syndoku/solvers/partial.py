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
        """Initialize the instance.

        :param atom: Value for ``atom``.
        :type atom: Optional[Constraint]
        :param temp: Value for ``temp``.
        :type temp: Optional[Constraint]
        :param unknown_token: Value for ``unknown_token``.
        :type unknown_token: Optional[str]
        :param allow_generated: Value for ``allow_generated``.
        :type allow_generated: bool
        :param allow_rule_gaps: Value for ``allow_rule_gaps``.
        :type allow_rule_gaps: bool
        :param stop_when_frontier_exhausted: Value for ``stop_when_frontier_exhausted``.
        :type stop_when_frontier_exhausted: bool
        :param invert_template: Value for ``invert_template``.
        :type invert_template: bool
        :param map_backwards: Value for ``map_backwards``.
        :type map_backwards: bool
        :param rule_backend: Value for ``rule_backend``.
        :type rule_backend: Optional[ReactionBackend]
        :param backtrack_options: Additional keyword values.
        :type backtrack_options: Any
        :return: Result of the operation.
        :rtype: None
        """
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
        """Perform the solve operation.

        :param problem: Value for ``problem``.
        :type problem: Problem
        :param stop_at_first: Value for ``stop_at_first``.
        :type stop_at_first: bool
        :param traces: Value for ``traces``.
        :type traces: bool
        :return: Result of the operation.
        :rtype: SolveResult
        """
        result = super().solve(
            problem,
            stop_at_first=stop_at_first,
            traces=traces,
        )
        result.backend = "partial"
        return result


__all__ = ["PartialSolver"]
