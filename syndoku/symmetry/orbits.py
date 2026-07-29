"""Implementation helpers for :mod:`syndoku.symmetry.orbits`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Tuple

from .base import Candidate, Assignment, Letter, Orbit, _default_value_key


@dataclass
class OrbitBucketModel:
    """
    Orbit-invariant representation ("set approach") utilities.

    The main idea is to turn an (optionally partial) letter assignment into an
    orbit-invariant "bucketed" view: for each orbit, collect currently assigned
    candidate values and sort them with a deterministic key.

    This is mostly used for:

    - orbit-invariant logging
    - canonical state signatures / hashing
    - debugging symmetry breaking

    Example
    -------
    If the orbit is ``{A, B}`` and the current assignment contains
    ``{A: "C#C", B: "[H][H]"}``, then::

        {frozenset({"A", "B"}): ("[H][H]", "C#C")}

    (values are sorted using ``value_key``).

    :param orbits: Symmetry orbits that define which letters are equivalent.
    :type orbits: Tuple[Orbit, ...]
    :param value_key: Key function used to sort candidate values within a bucket.
    :type value_key: Callable[[Candidate], Tuple]
    """

    orbits: Tuple[Orbit, ...]
    value_key: Callable[[Candidate], Tuple] = _default_value_key

    def bucket_assignment(
        self, assigned: Assignment
    ) -> Dict[FrozenSet[Letter], Tuple[Candidate, ...]]:
        """
        Bucket assigned values by orbit in an orbit-invariant way.

        For each orbit in :attr:`~OrbitBucketModel.orbits`, collect the candidate
        values present in the (possibly partial) ``assigned`` mapping and sort
        them using :attr:`~OrbitBucketModel.value_key`. Orbits with no currently
        assigned letters are omitted.

        :param assigned: Partial or complete assignment mapping.
        :type assigned: Assignment
        :return: Mapping from orbit (as a frozenset of letters) to a sorted tuple
                 of candidate values observed in that orbit.
        :rtype: Dict[FrozenSet[Letter], Tuple[Candidate, ...]]
        """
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
        Compute a hashable orbit-invariant key for an assignment.

        The key is a canonical tuple of items of the form::

            ((orbit_letters...), (sorted_values...))

        The outer tuple is sorted by ``orbit_letters`` so the result is stable
        across runs and independent of dictionary insertion order.

        Notes
        -----
        - Only orbits that have at least one assigned letter contribute.
        - Values inside each orbit are sorted using :attr:`value_key`.

        :param assigned: Partial or complete assignment mapping.
        :type assigned: Assignment
        :return: Hashable orbit-invariant signature.
        :rtype: Tuple[Tuple[Tuple[Letter, ...], Tuple[Candidate, ...]], ...]
        """
        buckets = self.bucket_assignment(assigned)
        items = [((tuple(sorted(k))), v) for k, v in buckets.items()]
        return tuple(sorted(items, key=lambda kv: kv[0]))
