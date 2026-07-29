"""Implementation helpers for :mod:`syndoku.symmetry.nogood`."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from typing import Dict, FrozenSet, List, Mapping, Optional, Set, Tuple

from .base import Assignment, Candidate, Letter, Orbit


@dataclass(frozen=True)
class NoGood:
    """
    Immutable "no-good" constraint for forbidding a partial assignment pattern.

    A no-good is represented as a set of (letter, candidate) pairs. It is
    considered *violated* by an assignment if **all** stored pairs match the
    current assignment.

    Example
    -------
    A no-good with items::

        {("A", "C=C"), ("B", "O")}

    is violated by any assignment where ``A == "C=C"`` and ``B == "O"``,
    regardless of what other letters are assigned.

    :param items: Frozen set of (letter, candidate) pairs defining the forbidden
                  pattern.
    :type items: FrozenSet[Tuple[Letter, Candidate]]
    """

    items: FrozenSet[Tuple[Letter, Candidate]]

    @staticmethod
    def from_mapping(m: Mapping[Letter, Candidate]) -> "NoGood":
        """
        Construct a :class:`~NoGood` from a mapping.

        Keys are normalized to ``str`` to avoid surprises if callers pass
        non-string letter-like objects.

        :param m: Mapping from letters to candidate values.
        :type m: Mapping[Letter, Candidate]
        :return: A no-good constraint encoding the same letter-value pairs.
        :rtype: NoGood
        """
        return NoGood(frozenset((str(k), v) for k, v in m.items()))

    def violated_by(self, assigned: Assignment) -> bool:
        """
        Check whether this no-good is violated by the current assignment.

        The no-good is violated if, for every ``(L, v)`` in :attr:`items`,
        the assignment contains ``L`` and ``assigned[L] == v``.

        :param assigned: Partial or complete assignment mapping.
        :type assigned: Assignment
        :return: ``True`` if the forbidden pattern is fully matched; otherwise
                 ``False``.
        :rtype: bool
        """
        return all(assigned.get(L) == v for (L, v) in self.items)


@dataclass
class SBDSNoGoodStore:
    """
    SBDS (Symmetry Breaking During Search) via learned no-goods.

    This store accumulates :class:`~NoGood` constraints learned from failing
    branches. When a partial assignment leads to dead-end, SBDS adds constraints
    that forbid symmetric variants of that partial assignment in future search,
    reducing redundant exploration under letter symmetry orbits.

    Practical notes
    ---------------
    - For a 2-letter orbit ``{A, B}``, the swapped no-good is added immediately.
    - For larger orbits, value permutations can grow factorially, so learning is
      capped by :attr:`max_permutations`.

    :param orbits: Symmetry orbits over letters.
    :type orbits: Tuple[Orbit, ...]
    :param enabled: Whether SBDS learning and checking is active.
    :type enabled: bool
    :param max_permutations: Maximum number of value permutations to consider for
                             large orbits.
    :type max_permutations: int
    :param nogoods: Learned no-good constraints.
    :type nogoods: List[NoGood]
    """

    orbits: Tuple[Orbit, ...]
    enabled: bool = True
    max_permutations: int = 24  # e.g. 4! = 24
    nogoods: List[NoGood] = field(default_factory=list)
    _nogood_index: Set[NoGood] = field(default_factory=set, init=False, repr=False)
    _by_letter: Dict[Letter, List[NoGood]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        """Build de-duplication and focus-letter indexes for initial no-goods."""
        initial = list(self.nogoods)
        self.nogoods = []
        for nogood in initial:
            self._add_nogood(nogood)

    def _add_nogood(self, nogood: NoGood) -> None:
        """Add one no-good once and index it by every participating letter."""
        if nogood in self._nogood_index:
            return
        self._nogood_index.add(nogood)
        self.nogoods.append(nogood)
        for letter, _ in nogood.items:
            self._by_letter.setdefault(letter, []).append(nogood)

    def violated(
        self,
        assigned: Assignment,
        *,
        focus_letter: Optional[Letter] = None,
    ) -> bool:
        """
        Test whether any learned no-good is violated by the current assignment.

        If :attr:`enabled` is ``False`` or there are no learned no-goods, this
        always returns ``False``.

        :param assigned: Partial or complete assignment mapping.
        :type assigned: Assignment
        :return: ``True`` if at least one learned no-good is violated.
        :rtype: bool
        """
        if not self.enabled or not self.nogoods:
            return False
        candidates = (
            self._by_letter.get(focus_letter, ())
            if focus_letter is not None
            else self.nogoods
        )
        return any(ng.violated_by(assigned) for ng in candidates)

    def on_failure(
        self, assigned: Assignment, *, focus_letter: Optional[Letter] = None
    ) -> None:
        """
        Learn symmetric no-goods from a failed search branch.

        This method inspects each orbit and, if at least two letters from that
        orbit are currently assigned, it generates additional no-goods that
        forbid symmetric variants obtained by permuting the assigned values over
        the same set of letters.

        If ``focus_letter`` is provided, only orbits containing that letter are
        updated, which helps control the growth of learned constraints.

        Learning strategy
        -----------------
        - **2-letter orbit**: add only the swapped assignment (if values differ).
        - **Larger orbit**: generate permutations of the assigned values and add a
          no-good for each distinct permutation, excluding the identity mapping.
          The number of permutations considered is capped by
          :attr:`max_permutations`.

        :param assigned: Partial assignment at the point of failure.
        :type assigned: Assignment
        :param focus_letter: If provided, only update orbits that contain this
                             letter.
        :type focus_letter: Optional[Letter]
        :return: ``None``. Learned constraints are appended to :attr:`nogoods`.
        :rtype: None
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
            context = dict(assigned)

            # Common cheap case: 2-letter swap
            if len(letters) == 2:
                a, b = letters
                va, vb = values
                if va != vb:
                    symmetric = dict(context)
                    symmetric[a] = vb
                    symmetric[b] = va
                    self._add_nogood(NoGood.from_mapping(symmetric))
                continue

            # Larger orbit: permute values across the same letter set (capped)
            perms = set(permutations(values))
            if len(perms) > self.max_permutations:
                perms = set(sorted(perms)[: self.max_permutations])

            for perm in perms:
                if list(perm) == values:
                    continue
                ng_map = dict(context)
                for index, letter in enumerate(letters):
                    ng_map[letter] = perm[index]
                self._add_nogood(NoGood.from_mapping(ng_map))
