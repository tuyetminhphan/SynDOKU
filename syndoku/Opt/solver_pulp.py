from __future__ import annotations
from time import perf_counter
from typing import Sequence, Optional, Mapping

from .problem import Problem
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

    def __init__(
        self,
        time_limit: Optional[int] = None,
        require_one_to_one: bool = True,
        element_list: Optional[Sequence[str]] = None,
        objective: Optional[Mapping[str, float]] = None,
    ):
        self.time_limit = time_limit
        self.require_one_to_one = require_one_to_one
        self.element_list = list(element_list) if element_list else None
        self.objective = dict(objective) if objective else None

    def solve(self, problem: Problem, stop_at_first: bool = False) -> SolveResult:
        t0 = perf_counter()

        pool_names = list(problem.pool.keys())
        letters = list(problem.letters)

        model = pl.LpProblem("chem_assign_mip", pl.LpMinimize)
        x = {}
        for L in letters:
            for f in pool_names:
                x[(L, f)] = pl.LpVariable(f"x_{L}_{f}", cat="Binary")

        # Each letter assigned exactly one pool item
        for L in letters:
            model += pl.lpSum(x[(L, f)] for f in pool_names) == 1

        # Each pool item used at most once
        if self.require_one_to_one:
            for f in pool_names:
                model += pl.lpSum(x[(L, f)] for L in letters) <= 1

        # collect elements
        if self.element_list:
            els = self.element_list
        else:
            els = set()
            for f in problem.pool.values():
                els.update(k for k, v in f.elements.items() if v > 0)
            els = sorted(els)

        # reaction element balances
        for ridx, rxn in enumerate(problem.reactions):
            coeff_L = {L: 0 for L in letters}
            coeff_R = {L: 0 for L in letters}
            for t in rxn.lhs:
                coeff_L[t.letter] += t.coeff
            for t in rxn.rhs:
                coeff_R[t.letter] += t.coeff

            for el in els:
                lhs = pl.lpSum(
                    coeff_L[L] * problem.pool[f].elements.get(el, 0) * x[(L, f)]
                    for L in letters
                    for f in pool_names
                )
                rhs = pl.lpSum(
                    coeff_R[L] * problem.pool[f].elements.get(el, 0) * x[(L, f)]
                    for L in letters
                    for f in pool_names
                )
                model += lhs == rhs

        # objective
        if self.objective:
            model += pl.lpSum(
                self.objective.get(f, 0.0) * x[(L, f)]
                for L in letters
                for f in pool_names
            )
        else:
            model += 0.0

        # Solver selection: use CBC if available
        solver = None
        try:
            solver = pl.PULP_CBC_CMD(timeLimit=self.time_limit)
        except Exception:
            solver = None

        status = model.solve(solver)
        pulp_status = getattr(pl, "LpStatus", {}).get(model.status, str(model.status))

        solutions = []
        if pulp_status in ("Optimal", "Feasible"):
            assign = {}
            for L in letters:
                for f in pool_names:
                    val = pl.value(x[(L, f)])
                    if val is not None and round(val) == 1:
                        assign[L] = f
            if len(assign) == len(letters):
                solutions.append(assign)

        elapsed = perf_counter() - t0
        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="pulp",
            info={
                "count": len(solutions),
                "status": pulp_status
            },
        )
