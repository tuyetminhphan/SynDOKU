"""
syndoku.Opt package.

Exports Problem, solver factory and benchmark helpers.
"""

from .problem import Problem
from .solver import make_solver, SolveResult
from .benchmark import Benchmarker, BenchmarkCase, BenchmarkResult

__all__ = [
    "Problem",
    "make_solver",
    "SolveResult",
    "Benchmarker",
    "BenchmarkCase",
    "BenchmarkResult",
]
