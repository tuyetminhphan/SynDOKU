from __future__ import annotations
from dataclasses import dataclass
from typing import List, Sequence, Dict

from .problem import Problem
from .solver import SolveResult, make_solver


@dataclass
class BenchmarkCase:
    """
    Defines a single benchmark case.
    solver_backend: name used with make_solver()
    solver_opts: kwargs passed to make_solver(...)
    """

    name: str
    solver_backend: str
    solver_opts: Dict


@dataclass
class BenchmarkResult:
    name: str
    runs: int
    times: List[float]
    sol_counts: List[int]

    @property
    def avg(self) -> float:
        return sum(self.times) / len(self.times) if self.times else 0.0

    @property
    def tmin(self) -> float:
        return min(self.times) if self.times else 0.0

    @property
    def tmax(self) -> float:
        return max(self.times) if self.times else 0.0


class Benchmarker:
    """
    Run repeated solves for each benchmark case.
    """

    def __init__(self, problem: Problem, cases: Sequence[BenchmarkCase]) -> None:
        self.problem = problem
        self.cases = list(cases)

    def run(self, runs: int = 5, stop_at_first: bool = False) -> List[BenchmarkResult]:
        out: List[BenchmarkResult] = []
        for case in self.cases:
            times: List[float] = []
            counts: List[int] = []
            for _ in range(runs):
                solver = make_solver(case.solver_backend, **case.solver_opts)
                res: SolveResult = solver.solve(
                    self.problem, stop_at_first=stop_at_first
                )
                times.append(res.elapsed_sec)
                counts.append(len(res.solutions))
            out.append(BenchmarkResult(case.name, runs, times, counts))
        return out
