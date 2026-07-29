"""Implementation helpers for :mod:`syndoku.solvers.exhaustive`."""

from __future__ import annotations
from itertools import permutations
from time import perf_counter
from typing import Dict, List, Mapping, Optional, Tuple

from ..models.result import SolveResult
from ..models.problem import Problem
from ..chem.formula import HillFormula
from ..chem.reaction import Reaction
from ..validation.base import Constraint


class ExhaustiveSolver:
    """
    Exhaustive enumerator that attempts all assignments of pool entries to
    letter labels and returns all assignments that satisfy the provided
    validators (or a minimal built-in C/H balance check if no validators
    are supplied).

    The solver iterates over permutations of the pool keys and builds a
    mapping from each letter to a pool entry (HillFormula). For each
    mapping it checks every reaction with `_passes_constraints`. Matching
    assignments are collected and returned in a SolveResult.

    Complexity
    ----------
    The algorithm is factorial in the number of pool entries considered
    (O(n!)) and therefore suitable only for small pools / letter sets.

    :param atom: Optional atom-balance validator.
    :type atom: Optional[Constraint]
    :param temp: Optional reaction-template validator.
    :type temp: Optional[Constraint]
    """

    def __init__(
        self,
        *,
        atom: Optional[Constraint] = None,
        temp: Optional[Constraint] = None,
    ) -> None:
        """Initialize the instance.

        :param atom: Value for ``atom``.
        :type atom: Optional[Constraint]
        :param temp: Value for ``temp``.
        :type temp: Optional[Constraint]
        :return: Result of the operation.
        :rtype: None
        """
        self.atom = atom
        self.temp = temp
        self.validations: Tuple[Constraint, ...] = tuple(
            validation for validation in (atom, temp) if validation is not None
        )

    def _passes_constraints(
        self,
        reaction: Reaction,
        mapping: Mapping[str, HillFormula],
    ) -> bool:
        """Perform the internal passes constraints operation.

        :param reaction: Value for ``reaction``.
        :type reaction: Reaction
        :param mapping: Value for ``mapping``.
        :type mapping: Mapping[str, HillFormula]
        :return: Result of the operation.
        :rtype: bool
        """
        if not self.validations:
            # legacy minimal C/H balance check
            lC = sum(t.coeff * mapping[t.letter].count("C") for t in reaction.lhs)
            rC = sum(t.coeff * mapping[t.letter].count("C") for t in reaction.rhs)
            lH = sum(t.coeff * mapping[t.letter].count("H") for t in reaction.lhs)
            rH = sum(t.coeff * mapping[t.letter].count("H") for t in reaction.rhs)
            return (lC == rC) and (lH == rH)

        for cons in self.validations:
            try:
                if not cons.check(reaction, mapping):
                    return False
            except Exception:
                return False
        return True

    def solve(self, problem: Problem, stop_at_first: bool = False) -> SolveResult:
        """
        Exhaustively search for assignments of pool entries to letters that
        satisfy all reactions.

        The solver considers permutations of the pool keys and assigns the
        i-th element of each permutation to the i-th letter in
        `problem.entities`. For each complete assignment a mapping of letters
        to HillFormula objects is built and tested against every reaction in
        `problem.network`. Matching assignments are collected into the
        returned SolveResult.

        Notes / assumptions:
        - It is assumed that the problem pool contains at least as many
          entries as there are letters (i.e., `len(problem.pool) >= len(problem.entities)`).
          If this is not the case, the function may raise an IndexError.
        - The ordering of `problem.entities` determines which elements of a
          permutation are used (the solver uses the first `len(letters)`
          items of each permutation).

        :param problem: Problem instance containing letters, pool and reactions.
        :type problem: Problem
        :param stop_at_first: If True, the solver returns after finding the
            first valid assignment. If False, the solver collects all valid
            assignments.
        :type stop_at_first: bool
        :return: A SolveResult containing:
            - solutions: list of dicts mapping letters to pool key names (str)
            - elapsed_sec: elapsed time in seconds for the search
            - backend: string identifier ("exhaustive")
            - info: additional metadata (dict), includes "count": number of
              solutions found.
        :rtype: SolveResult
        """
        start = perf_counter()
        pool_names = tuple(problem.molecules.formulas.keys())
        letters = tuple(problem.entities)
        solutions: List[Dict[str, str]] = []

        for perm in permutations(pool_names, len(letters)):
            assign = {L: perm[i] for i, L in enumerate(letters)}
            mapping = {L: problem.molecules.formulas[assign[L]] for L in letters}
            ok = True
            for rxn in problem.network:
                if not self._passes_constraints(rxn, mapping):
                    ok = False
                    break
            if ok:
                solutions.append(assign)
                if stop_at_first:
                    break

        elapsed = perf_counter() - start
        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="exhaustive",
            info={"count": len(solutions)},
        )
