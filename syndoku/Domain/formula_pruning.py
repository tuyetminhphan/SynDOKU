from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping as MappingABC
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from ..Chem.conservation_law import IOGroup
from ..Chem.pattern import SplitMergePattern
from ..Chem.utils import counts_to_key


Formula = Tuple[Tuple[str, int], ...]


class IOGroupPruner:
    """
    Prune domains using a compressed formula-scale group.

    A :class:`~syndoku.Chem.conservation_law.IOGroup` enforces:

    .. math::

        F(L) = k_L F_0

    for all letters ``L`` in the group.

    For each candidate, this pruner computes its possible base formula:

    .. math::

        F_0 = F(L) / k_L

    A candidate is kept if its base formula is supported by all required
    levels/members in the group.

    Same-level members are pruned as isomers automatically. Cross-level members
    are pruned as formula multiples automatically.
    """

    @staticmethod
    def _base_key(
        counts: Mapping[str, int],
        level: int,
        element_order: List[str],
    ) -> Optional[Tuple[int, ...]]:
        """
        Divide a formula by ``level`` and return a fixed-order base key.

        If any element count is not divisible by ``level``, the formula cannot
        represent an integer base formula and ``None`` is returned.

        :param counts: Element-count mapping.
        :type counts: Mapping[str, int]
        :param level: Formula-scale level.
        :type level: int
        :param element_order: Fixed element order used for formula keys.
        :type element_order: List[str]
        :return: Base formula key or ``None``.
        :rtype: Optional[Tuple[int, ...]]
        """
        level = int(level)

        if level <= 0:
            return None

        base_counts: Dict[str, int] = {}

        for element in element_order:
            value = int(counts.get(element, 0))

            if value % level != 0:
                return None

            base = value // level

            if base:
                base_counts[str(element)] = base

        return counts_to_key(base_counts, element_order)

    def prune(
        self,
        group: IOGroup,
        working: Mapping[str, List[str]],
        formula_counts: Mapping[str, Dict[str, int]],
        element_order: List[str],
        *,
        unknown_token: str = "__UNKNOWN__",
    ) -> Dict[str, List[str]]:
        """
        Prune all domains participating in a formula-scale group.

        Unknown candidates are retained conservatively. If any participating
        domain contains the unknown token, exact group pruning is weakened so
        that valid partial-unknown branches are not removed prematurely.

        :param group: Compressed formula-scale group.
        :type group: IOGroup
        :param working: Current working domains.
        :type working: Mapping[str, List[str]]
        :param formula_counts: Formula counts by candidate ID.
        :type formula_counts: Mapping[str, Dict[str, int]]
        :param element_order: Fixed element order used for formula keys.
        :type element_order: List[str]
        :param unknown_token: Special token representing an unknown candidate.
        :type unknown_token: str
        :return: Mapping from affected letter to pruned candidate list.
        :rtype: Dict[str, List[str]]
        """
        unknown = str(unknown_token)

        letter_level: Dict[str, int] = {
            str(letter): int(level)
            for level, members in group.levels
            for letter in members
        }

        affected = tuple(letter_level)

        current: Dict[str, List[str]] = {
            letter: [str(cid) for cid in working.get(letter, [])]
            for letter in affected
        }

        # Empty domain stays empty.
        if any(len(values) == 0 for values in current.values()):
            return {
                letter: values
                for letter, values in current.items()
            }

        # Conservative partial-unknown handling.
        # If a participating domain contains UNKNOWN, do not force exact support
        # from that letter. Keep unknown and allow other letters to remain
        # supported by an unknown base formula.
        unknown_letters = {
            letter
            for letter, values in current.items()
            if unknown in values
        }

        candidate_base: Dict[str, Dict[str, Optional[Tuple[int, ...]]]] = {}
        supported_by_letter: Dict[str, Set[Tuple[int, ...]]] = {}

        for letter, values in current.items():
            level = letter_level[letter]
            by_candidate: Dict[str, Optional[Tuple[int, ...]]] = {}
            supported: Set[Tuple[int, ...]] = set()

            for cid in values:
                if cid == unknown:
                    by_candidate[cid] = None
                    continue

                counts = formula_counts.get(cid)

                if counts is None:
                    by_candidate[cid] = None
                    continue

                base = self._base_key(counts, level, element_order)
                by_candidate[cid] = base

                if base is not None:
                    supported.add(base)

            candidate_base[letter] = by_candidate
            supported_by_letter[letter] = supported

        known_letters = [
            letter
            for letter in affected
            if letter not in unknown_letters
        ]

        if known_letters:
            common_bases = set(supported_by_letter[known_letters[0]])

            for letter in known_letters[1:]:
                common_bases &= supported_by_letter[letter]
        else:
            common_bases: Set[Tuple[int, ...]] = set()

        has_unknown_support = bool(unknown_letters)

        updates: Dict[str, List[str]] = {}

        for letter, values in current.items():
            new_values: List[str] = []

            for cid in values:
                if cid == unknown:
                    new_values.append(cid)
                    continue

                base = candidate_base[letter].get(cid)

                if base is None:
                    if has_unknown_support:
                        new_values.append(cid)
                    continue

                if base in common_bases or has_unknown_support:
                    new_values.append(cid)

            updates[letter] = new_values

        return updates