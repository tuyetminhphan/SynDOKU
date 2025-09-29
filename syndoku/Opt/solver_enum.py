from __future__ import annotations
from itertools import permutations
from time import perf_counter
from typing import Dict, List, Mapping, Optional, Sequence

from ..Chem.formula import HillFormula
from ..Chem.reaction import Reaction
from .problem import Problem
from .solver import SolveResult
from ..Constraint.base import Constraint


class ExhaustiveSolver:
    """
    Exhaustive enumerator. Accepts optional constraints sequence.
    """

    def __init__(self, constraints: Optional[Sequence[Constraint]] = None) -> None:
        self.constraints = tuple(constraints) if constraints else tuple()

    def _passes_constraints(
        self,
        mapping: Mapping[str, HillFormula],
        rxn: Reaction,
    ) -> bool:
        if not self.constraints:
            # legacy minimal C/H balance check
            lC = sum(t.coeff * mapping[t.letter].count("C") for t in rxn.lhs)
            rC = sum(t.coeff * mapping[t.letter].count("C") for t in rxn.rhs)
            lH = sum(t.coeff * mapping[t.letter].count("H") for t in rxn.lhs)
            rH = sum(t.coeff * mapping[t.letter].count("H") for t in rxn.rhs)
            return (lC == rC) and (lH == rH)

        for cons in self.constraints:
            try:
                if not cons.check(rxn, mapping):
                    return False
            except Exception:
                return False
        return True

    def solve(self, problem: Problem, stop_at_first: bool = False) -> SolveResult:
        start = perf_counter()
        pool_names = tuple(problem.pool.keys())
        letters = tuple(problem.letters)
        solutions: List[Dict[str, str]] = []

        for perm in permutations(pool_names):
            assign = {L: perm[i] for i, L in enumerate(letters)}
            mapping = {L: problem.pool[assign[L]] for L in letters}
            ok = True
            for rxn in problem.reactions:
                if not self._passes_constraints(mapping, rxn):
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
