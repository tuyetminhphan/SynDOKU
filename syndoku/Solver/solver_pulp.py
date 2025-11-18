from __future__ import annotations
from time import perf_counter
from typing import Sequence, Optional, List, Dict, Tuple

from ..Opt.problem import Problem
from .solver import SolveResult

import pulp as pl


class PulpSolver:
    """
    PuLP MILP backend.

    time_limit: seconds or None
    require_one_to_one: if True enforce a pool item used at most once
    element_list: optional list of elements to include in balances
    objective: optional mapping pool_name -> cost
    """

    def __init__(self, time_limit: Optional[int] = None):
        self.time_limit = time_limit

    def _make_variables(
        self, letters: Sequence[str], pool_names: Sequence[str]
    ) -> Dict[Tuple[str, str], pl.LpVariable]:
        """Create binary decision variables x[(L,f)] for letter L assigned to pool f."""
        x = {}
        for L in letters:
            for j, f in enumerate(pool_names):
                # use index j to avoid invalid characters in variable name
                name = f"x_{L}_{j}"
                x[(L, f)] = pl.LpVariable(name, cat="Binary")
        return x

    def _add_assignment_constraints(
        self,
        model: pl.LpProblem,
        x: Dict[Tuple[str, str], pl.LpVariable],
        letters: Sequence[str],
        pool_names: Sequence[str],
    ) -> None:
        """Each letter must be assigned exactly one pool item."""
        for L in letters:
            model += pl.lpSum(x[(L, f)] for f in pool_names) == 1, f"assign_{L}"

    def _collect_elements(self, problem: Problem) -> List[str]:
        """Collect sorted set of elements present in any pool entry."""
        els = set()
        for pool_entry in problem.fpool.values():
            els.update(k for k, v in pool_entry.elements.items() if v > 0)
        return sorted(els)

    def _add_element_balance_constraints(
        self,
        model: pl.LpProblem,
        x: Dict[Tuple[str, str], pl.LpVariable],
        problem: Problem,
        letters: Sequence[str],
        pool_names: Sequence[str],
    ) -> None:
        """Add element-balance constraints per reaction and element."""
        els = self._collect_elements(problem)
        for ridx, rxn in enumerate(problem.reactions):
            # compute per-letter coefficients on each side
            coeff_L = {L: 0 for L in letters}
            coeff_R = {L: 0 for L in letters}
            for t in rxn.lhs:
                coeff_L[t.letter] += t.coeff
            for t in rxn.rhs:
                coeff_R[t.letter] += t.coeff

            for el in els:
                lhs = pl.lpSum(
                    coeff_L[L] * problem.fpool[f].elements.get(el, 0) * x[(L, f)]
                    for L in letters
                    for f in pool_names
                )
                rhs = pl.lpSum(
                    coeff_R[L] * problem.fpool[f].elements.get(el, 0) * x[(L, f)]
                    for L in letters
                    for f in pool_names
                )
                model += lhs == rhs, f"elem_bal_r{ridx}_{el}"

    def _extract_assignment(
        self,
        x: Dict[Tuple[str, str], pl.LpVariable],
        letters: Sequence[str],
        pool_names: Sequence[str],
    ) -> Optional[Dict[str, str]]:
        """Read decision variable values and return mapping letter -> pool_name if complete."""
        assign: Dict[str, str] = {}
        for L in letters:
            chosen = None
            for f in pool_names:
                val = pl.value(x[(L, f)])
                if val is not None and round(val) == 1:
                    if chosen is not None:
                        # multiple picks for same letter -- invalid
                        return None
                    chosen = f
            if chosen is None:
                # incomplete assignment
                return None
            assign[L] = chosen
        return assign

    def solve(self, problem: Problem, stop_at_first: bool = False) -> SolveResult:
        t0 = perf_counter()
        pool_names = list(problem.fpool.keys())
        letters = list(problem.letters)

        model = pl.LpProblem("chem_assign_mip", pl.LpMinimize)

        # Variables
        x = self._make_variables(letters, pool_names)

        # Constraints: each letter assigned exactly one pool item
        self._add_assignment_constraints(model, x, letters, pool_names)

        # Element balances per reaction
        self._add_element_balance_constraints(model, x, problem, letters, pool_names)

        # Choose CBC solver if available and respect time_limit
        solver = None
        try:
            solver = pl.PULP_CBC_CMD(timeLimit=self.time_limit, msg=False)
        except Exception:
            solver = None

        solutions: List[Dict[str, str]] = []

        # Solve once or loop to enumerate distinct solutions
        while True:
            model.solve(solver)
            pulp_status = pl.LpStatus.get(model.status, str(model.status))

            if pulp_status not in ("Optimal", "Feasible"):
                # no more feasible solutions
                break

            assignment = self._extract_assignment(x, letters, pool_names)
            if assignment is None:
                # Unexpected: solver returned feasible but extraction failed;
                # stop to avoid infinite loop.
                break

            solutions.append(assignment)
            status = pl.LpStatus.get(model.status, str(model.status))

            if stop_at_first:
                break

            # Add no-good cut to forbid this exact assignment in further solves:
            # sum_{(L,f) assigned} x[L,f] <= |letters| - 1
            ng_expr = pl.lpSum(x[(L, f)] for L, f in assignment.items())
            ng_name = f"nogood_{len(solutions)}"
            model += ng_expr <= len(letters) - 1, ng_name

        elapsed = perf_counter() - t0
        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="pulp",
            info={"count": len(solutions), "status": status},
        )
