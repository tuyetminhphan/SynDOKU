from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Tuple

from .base import Candidate, Assignment, Letter, Orbit, _default_value_key


@dataclass
class OrbitBucketModel:
    """
    Orbit-invariant representation ("set approach") utilities.

    Example:
      orbit {A,B}, assigned {A:'C#C', B:'[H][H]'} ->
        {frozenset({'A','B'}): ('[H][H]', 'C#C')}  (sorted by value_key)

    This is mostly used for:
      - orbit-invariant logging
      - canonical state signatures / hashing
      - debugging symmetry breaking
    """

    orbits: Tuple[Orbit, ...]
    value_key: Callable[[Candidate], Tuple] = _default_value_key

    def bucket_assignment(
        self, assigned: Assignment
    ) -> Dict[FrozenSet[Letter], Tuple[Candidate, ...]]:
        out: Dict[FrozenSet[Letter], Tuple[Candidate, ...]] = {}
        for orb in self.orbits:
            vals = [assigned[L] for L in orb.letters if L in assigned]
            if vals:
                out[orb.as_frozenset()] = tuple(sorted(vals, key=self.value_key))
        return out

    def bucket_key(
        self, assigned: Assignment
    ) -> Tuple[Tuple[Tuple[Letter, ...], Tuple[Candidate, ...]], ...]:
        """
        Hashable orbit-invariant key.

        Returns a tuple of ((orbit_letters...), (sorted_values...)) sorted by orbit letters.
        """
        buckets = self.bucket_assignment(assigned)
        items = [((tuple(sorted(k))), v) for k, v in buckets.items()]
        return tuple(sorted(items, key=lambda kv: kv[0]))
