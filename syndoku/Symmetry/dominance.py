from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Mapping, Set, Tuple

from .base import Assignment, Candidate, Letter, Orbit, _default_value_key


@dataclass
class SBDDDominance:
    """
    SBDD (Symmetry Breaking by Dominance Detection) via visited canonical states.

    If the current partial assignment is symmetric to a previously fully-explored
    (done) partial assignment, we can prune it.

    Canonicalization used here (good for one-to-one):
      - within each orbit, collect assigned values
      - sort values by value_key
      - re-assign them to orbit letters in sorted letter order
    """

    orbits: Tuple[Orbit, ...]
    value_key: Callable[[Candidate], Tuple] = _default_value_key
    enabled: bool = True
    visited: Set[Tuple[Tuple[Letter, Candidate], ...]] = field(default_factory=set)

    def canonical_key(
        self, assigned: Assignment
    ) -> Tuple[Tuple[Letter, Candidate], ...]:
        items: Dict[Letter, Candidate] = dict(assigned)

        for orb in self.orbits:
            present = [L for L in orb.letters if L in items]
            if len(present) < 2:
                continue

            letters = sorted(present)
            vals = sorted([items[L] for L in letters], key=self.value_key)
            for i, L in enumerate(letters):
                items[L] = vals[i]

        return tuple(sorted(items.items(), key=lambda kv: kv[0]))

    def should_prune(self, assigned: Assignment) -> bool:
        if not self.enabled:
            return False
        return self.canonical_key(assigned) in self.visited

    def mark_done(self, assigned: Assignment) -> None:
        if not self.enabled:
            return
        self.visited.add(self.canonical_key(assigned))
