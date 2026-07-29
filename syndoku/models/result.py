"""Implementation helpers for :mod:`syndoku.models.result`."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Set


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
        """Validate and normalize the initialized instance.

        :return: Result of the operation.
        :rtype: None
        """
        self.solutions = [{k: sol[k] for k in sorted(sol)} for sol in self.solutions]

    def collapsed(self) -> Dict[str, List[str]]:
        """
        Return the set of observed values per letter across all solutions.

        :return: Letter -> sorted list of supported values.
        :rtype: Dict[str, List[str]]
        """
        if not self.solutions:
            return {}

        letters = sorted(self.solutions[0])
        out: Dict[str, Set[str]] = {L: set() for L in letters}

        for sol in self.solutions:
            for L, v in sol.items():
                out[L].add(str(v))

        return {L: sorted(vals) for L, vals in out.items()}

    def candidate_counts(self) -> Dict[str, int]:
        """
        Return the number of supported values per letter across all solutions.

        :return: Letter -> number of possible values.
        :rtype: Dict[str, int]
        """
        return {L: len(vals) for L, vals in self.collapsed().items()}

    def fixed_letters(self) -> Dict[str, str]:
        """
        Return letters with exactly one supported value.

        :return: Letter -> fixed value.
        :rtype: Dict[str, str]
        """
        out: Dict[str, str] = {}
        for L, vals in self.collapsed().items():
            if len(vals) == 1:
                out[L] = vals[0]
        return out

    def ambiguous_letters(self) -> Dict[str, List[str]]:
        """
        Return letters with more than one supported value.

        :return: Letter -> possible values.
        :rtype: Dict[str, List[str]]
        """
        out: Dict[str, List[str]] = {}
        for L, vals in self.collapsed().items():
            if len(vals) > 1:
                out[L] = vals
        return out


__all__ = ["SolveResult"]
