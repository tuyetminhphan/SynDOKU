from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from typing import FrozenSet, List, Mapping, Optional, Tuple

from .base import Assignment, Candidate, Letter, Orbit


@dataclass(frozen=True)
class NoGood:
    """
    Forbid a specific partial assignment pattern, e.g.
      {('A','C=C'), ('B','O')}
    """

    items: FrozenSet[Tuple[Letter, Candidate]]

    @staticmethod
    def from_mapping(m: Mapping[Letter, Candidate]) -> "NoGood":
        return NoGood(frozenset((str(k), v) for k, v in m.items()))

    def violated_by(self, assigned: Assignment) -> bool:
        return all(assigned.get(L) == v for (L, v) in self.items)


@dataclass
class SBDSNoGoodStore:
    """
    SBDS (Symmetry Breaking During Search) via learned no-goods.

    When a branch fails at some partial assignment, SBDS adds constraints that
    forbid symmetric variants of that partial assignment in the future.

    Practical notes
    ---------------
    - For 2-letter orbit {A,B}, we add the swapped no-good immediately.
    - For larger orbits, permutations can explode, so we cap with max_permutations.
    """

    orbits: Tuple[Orbit, ...]
    enabled: bool = True
    max_permutations: int = 24  # e.g. 4! = 24
    nogoods: List[NoGood] = field(default_factory=list)

    def violated(self, assigned: Assignment) -> bool:
        if not self.enabled or not self.nogoods:
            return False
        return any(ng.violated_by(assigned) for ng in self.nogoods)

    def on_failure(
        self, assigned: Assignment, *, focus_letter: Optional[Letter] = None
    ) -> None:
        """
        Learn symmetric no-goods from a failed branch.

        If focus_letter is provided, only update orbits containing that letter
        (keeps growth smaller).
        """
        if not self.enabled:
            return

        for orb in self.orbits:
            if focus_letter is not None and focus_letter not in orb.letters:
                continue

            present = [L for L in orb.letters if L in assigned]
            if len(present) < 2:
                continue

            letters = tuple(sorted(present))
            values = [assigned[L] for L in letters]

            # Common cheap case: 2-letter swap
            if len(letters) == 2:
                a, b = letters
                va, vb = values
                if va != vb:
                    self.nogoods.append(NoGood.from_mapping({a: vb, b: va}))
                continue

            # Larger orbit: permute values across the same letter set (capped)
            perms = set(permutations(values))
            if len(perms) > self.max_permutations:
                perms = set(sorted(perms)[: self.max_permutations])

            for perm in perms:
                if list(perm) == values:
                    continue
                ng_map = {letters[i]: perm[i] for i in range(len(letters))}
                self.nogoods.append(NoGood.from_mapping(ng_map))
