"""Symmetry-aware no-good recording and lookup."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from typing import Dict, FrozenSet, List, Mapping, Optional, Set, Tuple

from .base import Assignment, Candidate, EntityLabel, Orbit


@dataclass(frozen=True)
class NoGood:
    """
    Immutable "no-good" constraint for forbidding a partial assignment pattern.

    A no-good is represented as a set of (entity label, candidate) pairs. It is
    considered *violated* by an assignment if **all** stored pairs match the
    current assignment.

    Example
    -------
    A no-good with items::

        {("A", "C=C"), ("B", "O")}

    is violated by any assignment where ``A == "C=C"`` and ``B == "O"``,
    regardless of what other entity labels are assigned.

    :param items: Frozen set of (entity label, candidate) pairs defining the forbidden
                  pattern.
    """

    items: FrozenSet[Tuple[EntityLabel, Candidate]]

    @staticmethod
    def from_mapping(m: Mapping[EntityLabel, Candidate]) -> "NoGood":
        """
        Construct a :class:`~NoGood` from a mapping.

        Keys are normalized to ``str`` to avoid surprises if callers pass
        labels supplied as values other than strings.

        :param m: Mapping from entity labels to candidate values.
        :return: A no-good constraint encoding the same entity labels and candidate IDs.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.symmetry.nogood import NoGood
            >>> nogood = NoGood.from_mapping({"A": "H2", "B": "H4"})
            >>> sorted(nogood.items)
            [('A', 'H2'), ('B', 'H4')]
        """
        return NoGood(frozenset((str(k), v) for k, v in m.items()))

    def violated_by(self, assigned: Assignment) -> bool:
        """
        Check whether this no-good is violated by the current assignment.

        The no-good is violated if, for every ``(L, v)`` in :attr:`items`,
        the assignment contains ``L`` and ``assigned[L] == v``.

        :param assigned: Partial or complete assignment mapping.
        :return: ``True`` if the forbidden pattern is fully matched; otherwise
                 ``False``.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.symmetry.nogood import NoGood
            >>> nogood = NoGood.from_mapping({"A": "H2"})
            >>> nogood.violated_by({"A": "H2", "B": "H4"})
            True
        """
        return all(assigned.get(L) == v for (L, v) in self.items)


@dataclass
class SBDSNoGoodStore:
    """
    SBDS (Symmetry Breaking During Search) via learned no-goods.

    This store accumulates :class:`~NoGood` constraints learned from failing
    branches. When a partial assignment leads to dead-end, SBDS adds constraints
    that forbid symmetric variants of that partial assignment in future search,
    reducing redundant exploration under entity label symmetry orbits.

    Practical notes
    ---------------
    - For a 2-entity label orbit ``{A, B}``, the swapped no-good is added immediately.
    - For larger orbits, value permutations can grow factorially, so learning is
      capped by :attr:`max_permutations`.

    :param orbits: Symmetry orbits over entity labels.
    :param enabled: Whether SBDS learning and checking is active.
    :param max_permutations: Maximum number of value permutations to consider for
                             large orbits.
    :param nogoods: Learned no-good constraints.
    """

    orbits: Tuple[Orbit, ...]
    enabled: bool = True
    max_permutations: int = 24  # e.g. 4! = 24
    nogoods: List[NoGood] = field(default_factory=list)
    _nogood_index: Set[NoGood] = field(default_factory=set, init=False, repr=False)
    _by_entity_label: Dict[EntityLabel, List[NoGood]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        """Build de-duplication and focus-entity label indexes for initial no-goods."""
        initial = list(self.nogoods)
        self.nogoods = []
        for nogood in initial:
            self._add_nogood(nogood)

    def _add_nogood(self, nogood: NoGood) -> None:
        """Add one no-good once and index it by every participating entity label."""
        if nogood in self._nogood_index:
            return
        self._nogood_index.add(nogood)
        self.nogoods.append(nogood)
        for entity_label, _ in nogood.items:
            self._by_entity_label.setdefault(entity_label, []).append(nogood)

    def violated(
        self,
        assigned: Assignment,
        *,
        focus_entity_label: Optional[EntityLabel] = None,
    ) -> bool:
        """
        Test whether any learned no-good is violated by the current assignment.

        If :attr:`enabled` is ``False`` or there are no learned no-goods, this
        always returns ``False``.

        :param assigned: Partial or complete assignment mapping.
        :return: ``True`` if at least one learned no-good is violated.
        :param focus_entity_label: Entity label assigned at the current branch.

        **Example**

        .. code-block:: python

            store.violated({"A": "H2"})
        """
        if not self.enabled or not self.nogoods:
            return False
        candidates = (
            self._by_entity_label.get(focus_entity_label, ())
            if focus_entity_label is not None
            else self.nogoods
        )
        return any(ng.violated_by(assigned) for ng in candidates)

    def on_failure(
        self, assigned: Assignment, *, focus_entity_label: Optional[EntityLabel] = None
    ) -> None:
        """
        Learn symmetric no-goods from a failed search branch.

        This method inspects each orbit and, if at least two entity labels from that
        orbit are currently assigned, it generates additional no-goods that
        forbid symmetric variants obtained by permuting the assigned values over
        the same set of entity labels.

        If ``focus_entity_label`` is provided, only orbits containing that entity label are
        updated, which helps control the growth of learned constraints.

        Learning strategy
        -----------------
        - **2-entity label orbit**: add only the swapped assignment (if values differ).
        - **Larger orbit**: generate permutations of the assigned values and add a
          no-good for each distinct permutation, excluding the identity mapping.
          The number of permutations considered is capped by
          :attr:`max_permutations`.

        :param assigned: Partial assignment at the point of failure.
        :param focus_entity_label: If provided, only update orbits that contain this
                             entity label.
        :return: ``None``. Learned constraints are appended to :attr:`nogoods`.

        **Example**

        .. code-block:: python

            store.on_failure({"A": "H2"})
        """
        if not self.enabled:
            return

        for orb in self.orbits:
            if focus_entity_label is not None and focus_entity_label not in orb.entity_labels:
                continue

            present = [L for L in orb.entity_labels if L in assigned]
            if len(present) < 2:
                continue

            entity_labels = tuple(sorted(present))
            values = [assigned[L] for L in entity_labels]
            context = dict(assigned)

            # Common cheap case: 2-entity_label swap
            if len(entity_labels) == 2:
                a, b = entity_labels
                va, vb = values
                if va != vb:
                    symmetric = dict(context)
                    symmetric[a] = vb
                    symmetric[b] = va
                    self._add_nogood(NoGood.from_mapping(symmetric))
                continue

            # Larger orbit: permute values across the same entity_label set (capped)
            perms = set(permutations(values))
            if len(perms) > self.max_permutations:
                perms = set(sorted(perms)[: self.max_permutations])

            for perm in perms:
                if list(perm) == values:
                    continue
                ng_map = dict(context)
                for index, entity_label in enumerate(entity_labels):
                    ng_map[entity_label] = perm[index]
                self._add_nogood(NoGood.from_mapping(ng_map))
