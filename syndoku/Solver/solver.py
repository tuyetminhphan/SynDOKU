from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Set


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

@dataclass
class PartialUnknownSolveResult(SolveResult):
    collapsed_support: Dict[str, List[str]] = field(default_factory=dict)
    candidate_count_map: Dict[str, int] = field(default_factory=dict)
    fixed_letter_map: Dict[str, str] = field(default_factory=dict)
    ambiguous_letter_map: Dict[str, List[str]] = field(default_factory=dict)

    @classmethod
    def from_base(cls, base: SolveResult) -> "PartialUnknownSolveResult":
        res = cls(
            solutions=base.solutions,
            elapsed_sec=base.elapsed_sec,
            backend=base.backend,
            info=base.info,
        )
        res.collapsed_support = res.collapsed()
        res.candidate_count_map = res.candidate_counts()
        res.fixed_letter_map = res.fixed_letters()
        res.ambiguous_letter_map = res.ambiguous_letters()
        return res

@dataclass
class PartialAssignment:
    """
    Assignment state for partial / unknown solving.

    This state stores only:

    - ``known``: letter -> pool candidate ID
    - ``unknown``: letter -> unknown token

    :param known: Known assignments mapped to candidate IDs from the pool.
    :type known: Dict[str, str]
    :param unknown: Letters explicitly assigned to the unknown token.
    :type unknown: Dict[str, str]
    """

    known: Dict[str, str]
    unknown: Dict[str, str]

    def __init__(
        self,
        known: Optional[Dict[str, str]] = None,
        unknown: Optional[Dict[str, str]] = None,
    ) -> None:
        self.known = dict(known or {})
        self.unknown = dict(unknown or {})

    def copy(self) -> "PartialAssignment":
        """
        Return a copy of the assignment state.

        :return: Copied assignment state.
        :rtype: PartialAssignment
        """
        return PartialAssignment(
            known=dict(self.known),
            unknown=dict(self.unknown),
        )

    def is_assigned(self, letter: str) -> bool:
        """
        Return whether a letter is assigned in any form.

        :param letter: Species label.
        :type letter: str
        :return: ``True`` if assigned as known or unknown.
        :rtype: bool
        """
        L = str(letter)
        return L in self.known or L in self.unknown

    def assigned_letters(self) -> Set[str]:
        """
        Return the set of assigned letters.

        :return: Set of assigned letters.
        :rtype: Set[str]
        """
        return set(self.known) | set(self.unknown)

    def assign_known(self, letter: str, candidate_id: str) -> None:
        """
        Assign a known pool candidate to a letter.

        :param letter: Species label.
        :type letter: str
        :param candidate_id: Candidate ID from the pool.
        :type candidate_id: str
        """
        L = str(letter)
        self.known[L] = str(candidate_id)
        self.unknown.pop(L, None)

    def assign_unknown(self, letter: str, unknown_token: str) -> None:
        """
        Assign the unknown token to a letter.

        :param letter: Species label.
        :type letter: str
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        """
        L = str(letter)
        self.unknown[L] = str(unknown_token)
        self.known.pop(L, None)

    def as_dict(self) -> Dict[str, str]:
        """
        Return a merged letter-to-value mapping.

        :return: Mapping from letter to candidate ID or unknown token.
        :rtype: Dict[str, str]
        """
        out: Dict[str, str] = {}
        out.update(self.known)
        out.update(self.unknown)
        return out

    def finalize(self, letters: Sequence[str], unknown_token: str) -> Dict[str, str]:
        """
        Return a complete assignment by filling any missing letters with the
        unknown token.

        :param letters: Full ordered letter list.
        :type letters: Sequence[str]
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        :return: Completed mapping from letter to assigned value.
        :rtype: Dict[str, str]
        """
        out = self.as_dict()
        for L in letters:
            if L not in out:
                out[str(L)] = str(unknown_token)
        return out


def make_solver(name: str = "exhaustive", **opts):
    """
    Create a solver backend.

    Supported names:
      - "exhaustive" or "enum"
      - "backtrack" or "bt"
      - "pulp", "mip", or "milp"
    """
    nm = name.lower()
    if nm in ("exhaustive", "enum"):
        from .solver_enum import ExhaustiveSolver

        return ExhaustiveSolver(**opts)
    if nm in ("backtrack", "bt"):
        from .solver_backtrack_disjoint_edited import BacktrackSolver

        return BacktrackSolver(**opts)
    if nm in ("pulp", "mip", "milp"):
        from .solver_milp import MILPSolver

        return MILPSolver(**opts)
    raise ValueError(f"Unknown solver backend: {name}")


__all__ = ["SolveResult", "make_solver"]
