"""Dominance pruning for symmetric partial assignments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Set, Tuple

from .base import Assignment, Candidate, EntityLabel, Orbit, _default_value_key


@dataclass
class SBDDDominance:
    """
    SBDD (Symmetry Breaking by Dominance Detection) using visited canonical states.

    This utility supports pruning during search by remembering canonicalized
    partial assignments that have already been fully explored ("done"). If a
    newly encountered partial assignment is symmetric to a previously explored
    one (i.e., has the same canonical form), the branch can be pruned.

    **Canonicalization for one-to-one assignments**

    For each orbit:

    1. Collect entity labels from the orbit that are currently assigned.
    2. Sort the entity labels (canonical entity label order).
    3. Collect their assigned values and sort those values using ``value_key``.
    4. Re-assign the sorted values back onto the sorted entity labels.

    After processing all orbits, the full assignment is serialized as a sorted
    tuple of ``(entity label, candidate)`` pairs. This tuple is hashable and can be
    stored in :attr:`visited`.

    Notes
    -----
    - Orbits with fewer than two assigned entity labels do not affect canonicalization.
    - Canonicalization only permutes values *within* the same orbit.

    :param orbits: Symmetry orbits over entity labels.
    :param value_key: Key function used to sort candidate values within each
                      orbit during canonicalization.
    :param enabled: Whether dominance pruning is active.
    :param visited: Set of canonical keys corresponding to already-explored
                    (done) partial assignments.
    """

    orbits: Tuple[Orbit, ...]
    value_key: Callable[[Candidate], Tuple] = _default_value_key
    enabled: bool = True
    visited: Set[Tuple[Tuple[EntityLabel, Candidate], ...]] = field(default_factory=set)

    def canonical_key(
        self, assigned: Assignment
    ) -> Tuple[Tuple[EntityLabel, Candidate], ...]:
        """
        Compute a canonical, hashable key for the given partial assignment.

        The returned key is invariant under permutations of values within each
        orbit (according to the canonicalization strategy described in the class
        docstring).

        :param assigned: Partial or complete assignment mapping.
        :return: Canonicalized assignment as a sorted tuple of ``(entity label, candidate)``
                 pairs.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.symmetry.base import Orbit
            >>> from syndoku.symmetry.dominance import SBDDDominance
            >>> orbit = Orbit.from_any(["A", "B"])
            >>> dominance = SBDDDominance((orbit,))
            >>> dominance.canonical_key({"A": "H4", "B": "H2"})
            (('A', 'H2'), ('B', 'H4'))
        """
        items: Dict[EntityLabel, Candidate] = dict(assigned)

        for orb in self.orbits:
            values = [items[L] for L in orb.entity_labels if L in items]
            if not values:
                continue

            # Canonicalize both the values and the subset of orbit entity_labels that
            # is currently assigned.  Mapping values only over the *present*
            # entity_labels left {A: x} and {B: x} as different keys even when A and
            # B are symmetric, delaying dominance detection until both were
            # assigned.
            for entity_label in orb.entity_labels:
                items.pop(entity_label, None)

            for entity_label, value in zip(
                orb.entity_labels,
                sorted(values, key=self.value_key),
            ):
                items[entity_label] = value

        return tuple(sorted(items.items(), key=lambda kv: kv[0]))

    def should_prune(self, assigned: Assignment) -> bool:
        """
        Determine whether the current assignment should be pruned.

        The assignment should be pruned if dominance detection is enabled and
        its canonical key has already been marked as explored in :attr:`visited`.

        :param assigned: Partial or complete assignment mapping.
        :return: ``True`` if the branch is dominated by a previously explored
                 symmetric state; otherwise ``False``.

        **Example**

        .. code-block:: python

            dominance.should_prune({"A": "H2"})
        """
        if not self.enabled:
            return False
        return self.canonical_key(assigned) in self.visited

    def mark_done(self, assigned: Assignment) -> None:
        """
        Mark a (partial) assignment as fully explored by storing its canonical key.

        This is typically called when the search finishes exploring all branches
        under the given partial assignment (i.e., the subtree is "done").

        :param assigned: Partial or complete assignment mapping to record.
        :return: ``None``.

        **Example**

        .. code-block:: python

            dominance.mark_done({"A": "H2"})
        """
        if not self.enabled:
            return
        self.visited.add(self.canonical_key(assigned))
