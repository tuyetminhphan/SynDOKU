"""Solver result and termination records."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Set


@dataclass
class SolveResult:
    """
    Result of a solver run.

    :param solutions: Assignments found, each mapping entity labels to candidate IDs.
    :param elapsed_sec: Elapsed solver time in seconds.
    :param backend: Name of the solver backend.
    :param info: Optional diagnostics such as the termination reason and search counters.
    """

    solutions: List[Dict[str, str]]
    elapsed_sec: float
    backend: str
    info: Optional[Mapping] = None

    def __post_init__(self) -> None:
        # Canonicalize each solution: sort by entity_label alphabetically
        self.solutions = [{k: sol[k] for k in sorted(sol)} for sol in self.solutions]

    def collapsed(self) -> Dict[str, List[str]]:
        """
        Return the set of observed values per entity label across all solutions.

        :return: Entity label to sorted list of supported values.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models.result import SolveResult
            >>> result = SolveResult([{"A": "H2", "B": "H4"}], 0.0, "backtrack")
            >>> result.collapsed()
            {'A': ['H2'], 'B': ['H4']}
        """
        if not self.solutions:
            return {}

        entity_labels = sorted(self.solutions[0])
        out: Dict[str, Set[str]] = {L: set() for L in entity_labels}

        for sol in self.solutions:
            for L, v in sol.items():
                out[L].add(str(v))

        return {L: sorted(vals) for L, vals in out.items()}

    def candidate_counts(self) -> Dict[str, int]:
        """
        Return the number of supported values per entity label across all solutions.

        :return: Entity label to number of possible values.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models.result import SolveResult
            >>> result = SolveResult([{"A": "H2", "B": "H4"}], 0.0, "backtrack")
            >>> result.candidate_counts()
            {'A': 1, 'B': 1}
        """
        return {L: len(vals) for L, vals in self.collapsed().items()}

    def fixed_entity_labels(self) -> Dict[str, str]:
        """
        Return entity labels with exactly one supported value.

        :return: Entity label to fixed value.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models.result import SolveResult
            >>> result = SolveResult([{"A": "H2", "B": "H4"}], 0.0, "backtrack")
            >>> result.fixed_entity_labels()
            {'A': 'H2', 'B': 'H4'}
        """
        out: Dict[str, str] = {}
        for L, vals in self.collapsed().items():
            if len(vals) == 1:
                out[L] = vals[0]
        return out

    def ambiguous_entity_labels(self) -> Dict[str, List[str]]:
        """
        Return entity labels with more than one supported value.

        :return: Entity label to possible values.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models.result import SolveResult
            >>> result = SolveResult([{"A": "H2", "B": "H4"}], 0.0, "backtrack")
            >>> result.ambiguous_entity_labels()
            {}
        """
        out: Dict[str, List[str]] = {}
        for L, vals in self.collapsed().items():
            if len(vals) > 1:
                out[L] = vals
        return out

    fixed_letters = fixed_entity_labels
    ambiguous_letters = ambiguous_entity_labels


__all__ = ["SolveResult"]
