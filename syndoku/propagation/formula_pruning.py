"""Implementation helpers for :mod:`syndoku.propagation.formula_pruning`."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Mapping, Optional, Set, Tuple, MutableMapping

from ..chem.conservation_law import IOGroup
from ..chem.utils import counts_to_key, scale_counts


class IOGroupPruner:
    """
    Prune domains using compressed isomer/oligomer groups.

    This version uses the old formula-key / letter-index logic directly.

    Order:

    1. same-level isomer pruning
    2. cross-level integer oligomer pruning

    Same-level members are treated as isomers:

    .. code-block:: text

        level 1: A, B  =>  F(A) = F(B)

    Cross-level integer ratios are treated as oligomers:

    .. code-block:: text

        level 1: A
        level 2: C     =>  F(C) = 2F(A)

    Non-integer ratios are skipped:

    .. code-block:: text

        level 2: C
        level 3: E     =>  E = 3/2 C  # skipped
    """

    @staticmethod
    def _level_members(
        group: IOGroup,
    ) -> Dict[int, Tuple[str, ...]]:
        """
        Build ``level -> members`` for an IOGroup.

        :param group: IOGroup.
        :type group: IOGroup
        :return: Mapping from level to member letters.
        :rtype: Dict[int, Tuple[str, ...]]
        """
        return {
            int(level): tuple(str(letter) for letter in members)
            for level, members in group.levels
        }

    @staticmethod
    def _refresh_letter_index(
        letter: str,
        current: Mapping[str, List[str]],
        formula_key: Mapping[str, Tuple[int, ...]],
        letter_index: MutableMapping[str, Dict[Tuple[int, ...], Set[str]]],
        *,
        unknown_token: str = "__UNKNOWN__",
    ) -> None:
        """
        Refresh one entry of the passed ``letter_index`` in-place.

        This is necessary because same-level isomer pruning may shrink a domain
        before cross-level oligomer pruning runs.

        :param letter: Letter whose index should be refreshed.
        :type letter: str
        :param current: Current local IOGroup domains.
        :type current: Mapping[str, List[str]]
        :param formula_key: Formula key by candidate ID.
        :type formula_key: Mapping[str, Tuple[int, ...]]
        :param letter_index: Mutable formula-key index by letter.
        :type letter_index: MutableMapping[str, Dict[Tuple[int, ...], Set[str]]]
        :param unknown_token: Unknown candidate token.
        :type unknown_token: str
        :return: None.
        :rtype: None
        """
        unknown = str(unknown_token)
        mapping: Dict[Tuple[int, ...], Set[str]] = defaultdict(set)

        for cid in current.get(str(letter), []):
            scid = str(cid)

            if scid == unknown:
                continue

            key = formula_key.get(scid)

            if key is not None:
                mapping[key].add(scid)

        letter_index[str(letter)] = mapping

    @classmethod
    def _refresh_changed_indexes(
        cls,
        changed_letters: Set[str],
        current: Mapping[str, List[str]],
        formula_key: Mapping[str, Tuple[int, ...]],
        letter_index: MutableMapping[str, Dict[Tuple[int, ...], Set[str]]],
        *,
        unknown_token: str = "__UNKNOWN__",
    ) -> None:
        """
        Refresh all changed letters in the passed ``letter_index``.

        :param changed_letters: Letters whose domains changed.
        :type changed_letters: Set[str]
        :param current: Current local IOGroup domains.
        :type current: Mapping[str, List[str]]
        :param formula_key: Formula key by candidate ID.
        :type formula_key: Mapping[str, Tuple[int, ...]]
        :param letter_index: Mutable formula-key index by letter.
        :type letter_index: MutableMapping[str, Dict[Tuple[int, ...], Set[str]]]
        :param unknown_token: Unknown candidate token.
        :type unknown_token: str
        :return: None.
        :rtype: None
        """
        for letter in changed_letters:
            cls._refresh_letter_index(
                letter,
                current,
                formula_key,
                letter_index,
                unknown_token=unknown_token,
            )

    @staticmethod
    def _prune_isomer_level(
        members: Tuple[str, ...],
        current: Mapping[str, List[str]],
        letter_index: Mapping[str, Mapping[Tuple[int, ...], Set[str]]],
        formula_key: Mapping[str, Tuple[int, ...]],
        *,
        unknown_token: str = "__UNKNOWN__",
    ) -> Dict[str, List[str]]:
        """
        Prune same-level members as an isomer group.

        All members at the same level must share a common formula key.

        :param members: Letters at the same IOGroup level.
        :type members: Tuple[str, ...]
        :param current: Current local IOGroup domains.
        :type current: Mapping[str, List[str]]
        :param letter_index: Formula-key index by letter.
        :type letter_index: Mapping[str, Mapping[Tuple[int, ...], Set[str]]]
        :param formula_key: Formula key by candidate ID.
        :type formula_key: Mapping[str, Tuple[int, ...]]
        :param unknown_token: Unknown candidate token.
        :type unknown_token: str
        :return: Updates for pruned letters.
        :rtype: Dict[str, List[str]]
        """
        unknown = str(unknown_token)
        valid_members = tuple(
            str(letter) for letter in members if str(letter) in current
        )

        if len(valid_members) < 2:
            return {}

        common_keys: Optional[Set[Tuple[int, ...]]] = None

        for letter in valid_members:
            keys = set(letter_index.get(letter, {}).keys())

            if common_keys is None:
                common_keys = keys
            else:
                common_keys &= keys

        common_keys = common_keys or set()

        updates: Dict[str, List[str]] = {}

        for letter in valid_members:
            old_values = [str(cid) for cid in current.get(letter, [])]
            new_values: List[str] = []

            for cid in old_values:
                if cid == unknown:
                    new_values.append(cid)
                    continue

                if formula_key.get(cid) in common_keys:
                    new_values.append(cid)

            if len(new_values) < len(old_values):
                updates[letter] = new_values

        return updates

    @staticmethod
    def _prune_oligomer_pair(  # noqa: C901
        monomer: str,
        product: str,
        multiplicity: int,
        current: Mapping[str, List[str]],
        formula_counts: Mapping[str, Dict[str, int]],
        formula_key: Mapping[str, Tuple[int, ...]],
        letter_index: Mapping[str, Mapping[Tuple[int, ...], Set[str]]],
        element_order: List[str],
        *,
        unknown_token: str = "__UNKNOWN__",
    ) -> Dict[str, List[str]]:
        """
        Prune one integer oligomer relation.

        The relation is:

        .. math::

            F(product) = n F(monomer)

        This follows the old ``OligomerPatternPruner`` logic directly.

        :param monomer: Monomer letter.
        :type monomer: str
        :param product: Product letter.
        :type product: str
        :param multiplicity: Integer multiplicity.
        :type multiplicity: int
        :param current: Current local IOGroup domains.
        :type current: Mapping[str, List[str]]
        :param formula_counts: Formula counts by candidate ID.
        :type formula_counts: Mapping[str, Dict[str, int]]
        :param formula_key: Formula key by candidate ID.
        :type formula_key: Mapping[str, Tuple[int, ...]]
        :param letter_index: Formula-key index by letter.
        :type letter_index: Mapping[str, Mapping[Tuple[int, ...], Set[str]]]
        :param element_order: Fixed element order.
        :type element_order: List[str]
        :param unknown_token: Unknown candidate token.
        :type unknown_token: str
        :return: Updates for monomer/product.
        :rtype: Dict[str, List[str]]
        """
        mono = str(monomer)
        prod = str(product)
        n = int(multiplicity)
        unknown = str(unknown_token)

        if n <= 1:
            return {}

        if mono not in current or prod not in current:
            return {}

        mono_cands = [str(cid) for cid in current.get(mono, [])]
        prod_cands = [str(cid) for cid in current.get(prod, [])]
        prod_index = letter_index.get(prod, {})

        kept_mono: List[str] = []
        kept_prod_keys: Set[Tuple[int, ...]] = set()
        keep_prod_unknown = False

        for mid in mono_cands:
            if mid == unknown:
                kept_mono.append(mid)
                keep_prod_unknown = True
                continue

            m_counts = formula_counts.get(mid)

            if m_counts is None:
                continue

            total = scale_counts(m_counts, n)
            key = counts_to_key(total, element_order)

            if key in prod_index:
                kept_mono.append(mid)
                kept_prod_keys.add(key)

        kept_prod: List[str] = []

        for pid in prod_cands:
            if pid == unknown:
                if keep_prod_unknown:
                    kept_prod.append(pid)
                continue

            if formula_key.get(pid) in kept_prod_keys:
                kept_prod.append(pid)

        updates: Dict[str, List[str]] = {}

        if len(kept_mono) < len(mono_cands):
            updates[mono] = kept_mono

        if len(kept_prod) < len(prod_cands):
            updates[prod] = kept_prod

        return updates

    @staticmethod
    def _integer_oligomer_pairs(
        by_level: Mapping[int, Tuple[str, ...]],
    ) -> Tuple[Tuple[str, str, int], ...]:
        """
        Generate integer cross-level oligomer pairs.

        A relation is generated only when ``high`` is an integer multiple of
        ``low``:

        .. code-block:: python

            high % low == 0

        with:

        .. code-block:: python

            multiplicity = high // low

        :param by_level: Mapping from level to members.
        :type by_level: Mapping[int, Tuple[str, ...]]
        :return: Tuple of ``(monomer, product, multiplicity)``.
        :rtype: Tuple[Tuple[str, str, int], ...]
        """
        levels = sorted(int(level) for level in by_level)
        pairs: List[Tuple[str, str, int]] = []

        for i, low in enumerate(levels):
            if low <= 0:
                continue

            low_members = by_level.get(low, ())

            for high in levels[i + 1 :]:
                if high <= low:
                    continue

                if high % low != 0:
                    continue

                multiplicity = high // low

                if multiplicity <= 1:
                    continue

                high_members = by_level.get(high, ())

                for monomer in low_members:
                    for product in high_members:
                        pairs.append(
                            (
                                str(monomer),
                                str(product),
                                int(multiplicity),
                            )
                        )

        return tuple(pairs)

    def prune(
        self,
        group: IOGroup,
        working: Mapping[str, List[str]],
        formula_counts: Mapping[str, Dict[str, int]],
        formula_key: Mapping[str, Tuple[int, ...]],
        letter_index: MutableMapping[str, Dict[Tuple[int, ...], Set[str]]],
        element_order: List[str],
        *,
        unknown_token: str = "__UNKNOWN__",
    ) -> Dict[str, List[str]]:
        """
        Prune all domains participating in an IOGroup.

        This uses the passed ``letter_index`` directly.

        The order is:

        1. same-level isomer pruning
        2. cross-level integer oligomer pruning

        :param group: IOGroup.
        :type group: IOGroup
        :param working: Current working domains.
        :type working: Mapping[str, List[str]]
        :param formula_counts: Formula counts by candidate ID.
        :type formula_counts: Mapping[str, Dict[str, int]]
        :param formula_key: Formula key by candidate ID.
        :type formula_key: Mapping[str, Tuple[int, ...]]
        :param letter_index: Mutable formula-key index by letter. This is used
            directly and refreshed in-place for changed IOGroup letters.
        :type letter_index: MutableMapping[str, Dict[Tuple[int, ...], Set[str]]]
        :param element_order: Fixed element order.
        :type element_order: List[str]
        :param unknown_token: Unknown candidate token.
        :type unknown_token: str
        :return: Updates for pruned IOGroup letters.
        :rtype: Dict[str, List[str]]
        """
        unknown = str(unknown_token)
        by_level = self._level_members(group)

        group_letters = tuple(
            str(letter) for members in by_level.values() for letter in members
        )

        current: Dict[str, List[str]] = {
            letter: [str(candidate_id) for candidate_id in working.get(letter, [])]
            for letter in group_letters
            if letter in working
        }

        if any(len(values) == 0 for values in current.values()):
            return {letter: values for letter, values in current.items()}

        all_updates: Dict[str, List[str]] = {}

        def apply_local_updates(
            updates: Mapping[str, List[str]],
        ) -> Set[str]:
            """Perform the apply local updates operation.

            :param updates: Value for ``updates``.
            :type updates: Mapping[str, List[str]]
            :return: Result of the operation.
            :rtype: Set[str]
            """
            changed: Set[str] = set()

            for letter, new_values in updates.items():
                sletter = str(letter)
                old_values = current.get(sletter, [])

                if len(new_values) < len(old_values):
                    current[sletter] = [str(cid) for cid in new_values]
                    all_updates[sletter] = current[sletter]
                    changed.add(sletter)

            return changed

        # ------------------------------------------------------------
        # 1. Same-level isomer pruning first
        # ------------------------------------------------------------
        changed_letters: Set[str] = set()

        for _, members in sorted(by_level.items()):
            updates = self._prune_isomer_level(
                members,
                current,
                letter_index,
                formula_key,
                unknown_token=unknown,
            )

            changed_letters.update(apply_local_updates(updates))

        if changed_letters:
            self._refresh_changed_indexes(
                changed_letters,
                current,
                formula_key,
                letter_index,
                unknown_token=unknown,
            )

        # ------------------------------------------------------------
        # 2. Cross-level integer oligomer pruning second
        # ------------------------------------------------------------
        for monomer, product, multiplicity in self._integer_oligomer_pairs(by_level):
            updates = self._prune_oligomer_pair(
                monomer,
                product,
                multiplicity,
                current,
                formula_counts,
                formula_key,
                letter_index,
                element_order,
                unknown_token=unknown,
            )

            changed = apply_local_updates(updates)

            if changed:
                self._refresh_changed_indexes(
                    changed,
                    current,
                    formula_key,
                    letter_index,
                    unknown_token=unknown,
                )

        return all_updates
