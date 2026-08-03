"""Mutable solver state kept separate from the problem specification."""

from __future__ import annotations

from dataclasses import dataclass, field

from .domain import Domain
from .problem import Problem


@dataclass
class SearchState:
    """Current candidate domains and assignments for one solver run."""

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
        return cls(
            domains=Domain.initial(
                problem,
                include_unknown=include_unknown,
                unknown_token=unknown_token,
            )
        )


__all__ = ["SearchState"]
