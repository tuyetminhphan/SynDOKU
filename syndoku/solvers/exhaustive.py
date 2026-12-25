"""Exhaustive reference solver for small problems."""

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
    entity labels and returns all assignments that satisfy the provided
    validators (or a minimal built-in C/H balance check if no validators
    are supplied).

    The solver iterates over permutations of the pool keys and builds a
    mapping from each entity label to a pool entry (HillFormula). For each
    mapping it checks every reaction with `_passes_constraints`. Matching
    assignments are collected and returned in a SolveResult.

    The algorithm is factorial in the number of pool entries considered
    (O(n!)) and therefore suitable only for small pools / entity label sets.

    :param atom: Optional atom-balance validator.
    :param temp: Optional reaction-template validator.
    """

    def __init__(
        self,
        *,
        atom: Optional[Constraint] = None,
        temp: Optional[Constraint] = None,
    ) -> None:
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
        if not self.validations:
            # legacy minimal C/H balance check
            lC = sum(t.coeff * mapping[t.entity_label].count("C") for t in reaction.lhs)
            rC = sum(t.coeff * mapping[t.entity_label].count("C") for t in reaction.rhs)
            lH = sum(t.coeff * mapping[t.entity_label].count("H") for t in reaction.lhs)
            rH = sum(t.coeff * mapping[t.entity_label].count("H") for t in reaction.rhs)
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
        Exhaustively search for assignments of pool entries to entity labels that
        satisfy all reactions.

        The solver considers permutations of the pool keys and assigns the
        i-th element of each permutation to the i-th entity label in
        `problem.entities`. For each complete assignment a mapping of entity labels
        to HillFormula objects is built and tested against every reaction in
        `problem.network`. Matching assignments are collected into the
        returned SolveResult.

        The order of ``problem.entities`` determines which entity label receives each
        candidate in a permutation. If the pool has fewer entries than the
        network has entities, there are no complete permutations.

        :param problem: Problem instance containing entity labels, pool and reactions.
        :param stop_at_first: If True, the solver returns after finding the
            first valid assignment. If False, the solver collects all valid
            assignments.
        :return: Solutions, elapsed search time, backend name, and solver metadata.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import ProblemBuilder
            >>> from syndoku.solvers.exhaustive import ExhaustiveSolver
            >>> from syndoku.validation import AtomBalance
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"], molecular_formulas=["H2", "H4"]
            ... )
            >>> result = ExhaustiveSolver(atom=AtomBalance()).solve(problem, stop_at_first=True)
            >>> result.solutions
            [{'A': 'H2', 'B': 'H4'}]
        """
        start = perf_counter()
        pool_names = tuple(problem.molecules.formulas.keys())
        entity_labels = tuple(problem.entities)
        solutions: List[Dict[str, str]] = []

        for perm in permutations(pool_names, len(entity_labels)):
            assign = {L: perm[i] for i, L in enumerate(entity_labels)}
            mapping = {L: problem.molecules.formulas[assign[L]] for L in entity_labels}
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
