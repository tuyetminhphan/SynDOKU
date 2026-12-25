"""Backtracking solver for partial entity information."""

from __future__ import annotations

from typing import Any, Optional

from ..validation.base import Constraint
from ..models.problem import Problem
from ..templates.backend import ReactionBackend
from ..models.result import SolveResult
from .backtrack import BacktrackSolver


class PartialSolver(BacktrackSolver):
    """Backtracking solver for assignments that may contain unknown entities.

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
        **backtrack_options: Any,
    ) -> None:
        """
        Configure backtracking for assignments with unknown entities.

        :param atom: Optional atom-balance validator.
        :param temp: Optional reaction-template validator.
        :param unknown_token: Candidate ID reserved for unknown entities.
        :param allow_generated: Whether template outputs can add new candidates.
        :param allow_rule_gaps: Whether search can continue across rule gaps.
        :param stop_when_frontier_exhausted: Whether to accept a partial solution
            once no remaining entity has a concrete candidate to try.
        :param invert_template: Whether to consider reverse template execution.
        :param map_backwards: Whether to consider explicitly mapped inverse templates.
        :param rule_backend: Backend for applying reaction templates.
        :param backtrack_options: Additional options passed to :class:`BacktrackSolver`.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.solvers.partial import PartialSolver
            >>> solver = PartialSolver(unknown_token="?", mass=True)
            >>> solver.unknown_token
            '?'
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
        """
        Search for assignments that can include unknown entities.

        :param problem: Reaction network and candidate libraries to use.
        :param stop_at_first: Whether to stop after finding the first solution.
        :param traces: Whether to record trace events.
        :return: Assignments and metadata from the partial search.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import ProblemBuilder
            >>> from syndoku.solvers.partial import PartialSolver
            >>> from syndoku.validation import AtomBalance
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"], molecular_formulas=["H2", "H4"]
            ... )
            >>> result = PartialSolver(atom=AtomBalance()).solve(problem, traces=True)
            >>> result.solutions
            [{'A': 'H2', 'B': 'H4'}]
        """
        result = super().solve(
            problem,
            stop_at_first=stop_at_first,
            traces=traces,
        )
        result.backend = "partial"
        return result


__all__ = ["PartialSolver"]
