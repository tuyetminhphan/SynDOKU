"""Core symmetry-orbit representations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Mapping, Tuple

EntityLabel = str
Letter = EntityLabel
Candidate = str
Assignment = Mapping[EntityLabel, Candidate]
Domains = Dict[EntityLabel, List[Candidate]]


def _default_value_key(v: Candidate) -> tuple[Candidate]:
    """Order candidate IDs lexicographically."""
    return (v,)


@dataclass(frozen=True)
class Orbit:
    """
    Independently permutable symmetry block, stored in canonical sorted order.

    Every permutation within a block must preserve the problem while fixing all
    entity labels outside that block. This is stronger than membership in the same
    mathematical automorphism-group orbit, where mapping two entity labels may require
    simultaneous changes elsewhere. Storing the block as a sorted tuple ensures
    a canonical, deterministic form.

    :param entity_labels: Entity labels belonging to the orbit in canonical sorted order.
    """

    entity_labels: Tuple[EntityLabel, ...]

    @property
    def letters(self) -> Tuple[EntityLabel, ...]:
        """Compatibility alias for :attr:`entity_labels`."""
        return self.entity_labels

    @staticmethod
    def from_any(entity_labels: Iterable[EntityLabel]) -> "Orbit":
        """
        Construct an :class:`~Orbit` from any iterable of entity labels.

        The input is normalized by:
        - converting items to ``str``,
        - de-duplicating,
        - sorting.

        The resulting orbit must contain at least two distinct entity labels.

        :param entity_labels: Labels or values that can be converted to labels with ``str``.
        :raises ValueError: If fewer than two distinct entity labels are provided.
        :return: A normalized orbit instance.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.symmetry.base import Orbit
            >>> orbit = Orbit.from_any(["A", "B"])
            >>> orbit.entity_labels
            ('A', 'B')
        """

        ls = tuple(sorted(set(str(x) for x in entity_labels)))
        if len(ls) < 2:
            raise ValueError("Orbit must contain at least 2 entity_labels.")
        return Orbit(ls)

    def as_frozenset(self) -> FrozenSet[EntityLabel]:
        """
        Return the orbit entity labels as a :class:`frozenset`.

        This is convenient for using orbits as dictionary keys while maintaining
        orbit-invariant behavior.

        :return: Frozen set of orbit entity labels.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.symmetry.base import Orbit
            >>> sorted(Orbit.from_any(["A", "B"]).as_frozenset())
            ['A', 'B']
        """
        return frozenset(self.entity_labels)
