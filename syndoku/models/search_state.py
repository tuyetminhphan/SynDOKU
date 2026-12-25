"""Mutable solver state kept separate from the problem specification."""

from __future__ import annotations

from dataclasses import dataclass, field

from .domain import Domain
from .problem import Problem


@dataclass
class SearchState:
    """Current candidate domains and assignments for one solver run.

    :param domains: Candidate IDs still available for each entity label.
    :param assignment: Candidate IDs already assigned, keyed by entity label.
    """

    domains: Domain
    assignment: dict[str, str] = field(default_factory=dict)

    @classmethod
    def initial(
        cls,
        problem: Problem,
        *,
        include_unknown: bool = False,
        unknown_token: str = "__UNKNOWN__",
    ) -> "SearchState":
        """
        Initialize the search state and candidate domains for a problem.

        :param problem: Reaction network and candidate libraries to use.
        :param include_unknown: Whether to include an unknown value in each initial domain.
        :param unknown_token: Candidate ID reserved for the unknown value.
        :return: Search state with the initial candidate domains.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import ProblemBuilder
            >>> from syndoku.models.search_state import SearchState
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"], molecular_formulas=["H2", "H4"]
            ... )
            >>> state = SearchState.initial(problem)
            >>> state.domains.as_dict()
            {'A': ['H2', 'H4'], 'B': ['H2', 'H4']}
        """
        return cls(
            domains=Domain.initial(
                problem,
                include_unknown=include_unknown,
                unknown_token=unknown_token,
            )
        )


__all__ = ["SearchState"]
