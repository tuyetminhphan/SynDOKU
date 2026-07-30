"""Minimal interface consumed by solver and analysis components."""

from __future__ import annotations

from typing import Protocol

from ..chem.reaction import ReactionNetwork
from .molecule import MoleculeLibrary
from .rule import RuleLibrary


class ProblemView(Protocol):
    """Read-only scientific data required by a solver."""

    network: ReactionNetwork
    molecules: MoleculeLibrary
    rules: RuleLibrary

    @property
    def entities(self) -> tuple[str, ...]: ...


__all__ = ["ProblemView"]
