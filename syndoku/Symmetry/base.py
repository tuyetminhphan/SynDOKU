from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

Letter = str
Candidate = str
Assignment = Mapping[Letter, Candidate]
Domains = Dict[Letter, List[Candidate]]


def _default_value_key(v: Candidate) -> Tuple:
    """
    Default stable ordering for candidates.

    If you want chemistry-aware ordering, pass a different value_key, e.g.
    (mass, smiles) or (formula_vector, smiles).
    """
    return (v,)


@dataclass(frozen=True)
class Orbit:
    """A symmetry orbit over letters (stored in canonical sorted order)."""

    letters: Tuple[Letter, ...]

    @staticmethod
    def from_any(letters: Iterable[Letter]) -> "Orbit":
        ls = tuple(sorted(set(str(x) for x in letters)))
        if len(ls) < 2:
            raise ValueError("Orbit must contain at least 2 letters.")
        return Orbit(ls)

    def as_frozenset(self) -> FrozenSet[Letter]:
        return frozenset(self.letters)
