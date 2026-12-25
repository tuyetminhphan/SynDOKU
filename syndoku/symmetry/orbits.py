"""Detect and manipulate symmetry orbits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Tuple

from .base import Candidate, Assignment, EntityLabel, Orbit, _default_value_key


@dataclass
class OrbitBucketModel:
    """
    Group assigned candidates by symmetry orbit.

    Sorting the candidates within each orbit gives equivalent assignments
    the same representation for logging and state signatures.

    Example
    -------
    If the orbit is ``{A, B}`` and the current assignment contains
    ``{A: "C#C", B: "[H][H]"}``, then::

        {frozenset({"A", "B"}): ("[H][H]", "C#C")}

    (values are sorted using ``value_key``).

    :param orbits: Symmetry orbits that define which entity labels are equivalent.
    :param value_key: Key function used to sort candidate values within a bucket.
    """

    orbits: Tuple[Orbit, ...]
    value_key: Callable[[Candidate], Tuple] = _default_value_key

    def bucket_assignment(
        self, assigned: Assignment
    ) -> Dict[FrozenSet[EntityLabel], Tuple[Candidate, ...]]:
        """
        Bucket assigned values by orbit in an orbit-invariant way.

        For each orbit in :attr:`~OrbitBucketModel.orbits`, collect the candidate
        values present in the (possibly partial) ``assigned`` mapping and sort
        them using :attr:`~OrbitBucketModel.value_key`. Orbits with no currently
        assigned entity labels are omitted.

        :param assigned: Partial or complete assignment mapping.
        :return: Mapping from orbit (as a frozenset of entity labels) to a sorted tuple
                 of candidate values observed in that orbit.

        **Example**

        .. code-block:: python

            buckets.bucket_assignment({"A": "H2"})
        """
        out: Dict[FrozenSet[EntityLabel], Tuple[Candidate, ...]] = {}
        for orb in self.orbits:
            vals = [assigned[L] for L in orb.entity_labels if L in assigned]
            if vals:
                out[orb.as_frozenset()] = tuple(sorted(vals, key=self.value_key))
        return out

    def bucket_key(
        self, assigned: Assignment
    ) -> Tuple[Tuple[Tuple[EntityLabel, ...], Tuple[Candidate, ...]], ...]:
        """
        Compute a hashable orbit-invariant key for an assignment.

        The key is a canonical tuple of items of the form::

            ((orbit_entity_labels...), (sorted_values...))

        The outer tuple is sorted by ``orbit_entity_labels`` so the result is stable
        across runs and independent of dictionary insertion order.

        Notes
        -----
        - Only orbits that have at least one assigned entity label contribute.
        - Values inside each orbit are sorted using :attr:`value_key`.

        :param assigned: Partial or complete assignment mapping.
        :return: Hashable orbit-invariant signature.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.symmetry.base import Orbit
            >>> from syndoku.symmetry.orbits import OrbitBucketModel
            >>> orbit = Orbit.from_any(["A", "B"])
            >>> buckets = OrbitBucketModel((orbit,))
            >>> buckets.bucket_key({"A": "H2"})
            ((('A', 'B'), ('H2',)),)
        """
        buckets = self.bucket_assignment(assigned)
        items = [((tuple(sorted(k))), v) for k, v in buckets.items()]
        return tuple(sorted(items, key=lambda kv: kv[0]))
