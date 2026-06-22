from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping as MappingABC
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple, MutableMapping

from ..Chem.conservation_law import IOGroup
from ..Chem.pattern import SplitMergePattern
from ..Chem.utils import counts_to_key, scale_counts


Formula = Tuple[Tuple[str, int], ...]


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
            str(letter)
            for letter in members
            if str(letter) in current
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
    def _prune_oligomer_pair(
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

            for high in levels[i + 1:]:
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
            str(letter)
            for members in by_level.values()
            for letter in members
        )

        current: Dict[str, List[str]] = {
            letter: [
                str(candidate_id)
                for candidate_id in working.get(letter, [])
            ]
            for letter in group_letters
            if letter in working
        }

        if any(len(values) == 0 for values in current.values()):
            return {
                letter: values
                for letter, values in current.items()
            }

        all_updates: Dict[str, List[str]] = {}

        def apply_local_updates(
            updates: Mapping[str, List[str]],
        ) -> Set[str]:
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


class SplitMergePruner:
    """
    Prune domains for a split/merge pattern.

    For a normalized pattern:

    .. math::

        a A \\rightleftharpoons \\sum_i b_i P_i

    this pruner keeps only candidates that participate in at least one exact
    formula-compatible combination:

    .. math::

        a F(A) = \\sum_i b_i F(P_i)

    This is more specific than general formula-balance pruning because it
    performs molecule-level support tracking for whole and part candidates.
    """

    def prune(
        self,
        pattern: SplitMergePattern,
        working: Mapping[str, List[str]],
        candidate_formula: Mapping[str, Any],
        *,
        unknown_token: str = "__UNKNOWN__",
    ) -> Tuple[List[str], Dict[str, List[str]]]:
        """
        Prune a split/merge pattern.

        :param pattern: Detected split/merge pattern.
        :type pattern: SplitMergePattern
        :param working: Current working domains.
        :type working: Mapping[str, List[str]]
        :param candidate_formula: Formula-like object by candidate ID.
        :type candidate_formula: Mapping[str, Any]
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        :return: Tuple ``(new_whole, new_parts)``.
        :rtype: Tuple[List[str], Dict[str, List[str]]]
        """
        from ..Chem.utils import add_formula, dominates, equal, scale_formula

        whole = str(pattern.whole)
        whole_coeff = int(pattern.whole_coeff)
        parts = tuple((str(letter), int(coeff)) for letter, coeff in pattern.parts)

        whole_cands = [str(cid) for cid in working.get(whole, [])]
        part_domains: Dict[str, List[str]] = {
            letter: [str(cid) for cid in working.get(letter, [])]
            for letter, _ in parts
        }

        keep_whole: Set[str] = set()
        keep_parts: Dict[str, Set[str]] = {
            letter: set()
            for letter, _ in parts
        }

        ordered_parts = sorted(
            parts,
            key=lambda item: (len(part_domains.get(item[0], [])), item[0]),
        )

        scaled_part_cache: Dict[Tuple[str, str], Optional[Dict[str, int]]] = {}

        for letter, coeff in parts:
            for cid in part_domains[letter]:
                if cid == str(unknown_token):
                    scaled_part_cache[(letter, cid)] = None
                    continue

                formula = candidate_formula.get(cid)
                if formula is None:
                    scaled_part_cache[(letter, cid)] = None
                else:
                    scaled_part_cache[(letter, cid)] = scale_formula(formula, coeff)

        def search_parts(
            idx: int,
            scaled_whole: Dict[str, int],
            current_sum: Dict[str, int],
            chosen: Dict[str, str],
        ) -> bool:
            """
            Search part candidates for a fixed whole candidate.

            :param idx: Current recursion depth.
            :type idx: int
            :param scaled_whole: Scaled formula of the whole candidate.
            :type scaled_whole: Dict[str, int]
            :param current_sum: Current accumulated part formula.
            :type current_sum: Dict[str, int]
            :param chosen: Chosen candidate by part letter.
            :type chosen: Dict[str, str]
            :return: Whether a valid completion exists.
            :rtype: bool
            """
            if idx == len(ordered_parts):
                if equal(scaled_whole, current_sum):
                    for part_letter, part_cid in chosen.items():
                        keep_parts[part_letter].add(part_cid)
                    return True
                return False

            letter, _ = ordered_parts[idx]
            matched_here = False

            for cid in part_domains[letter]:
                if cid == str(unknown_token):
                    keep_parts[letter].add(cid)
                    matched_here = True
                    continue

                scaled_part = scaled_part_cache.get((letter, cid))
                if scaled_part is None:
                    continue

                trial_sum = add_formula(current_sum, scaled_part)

                if not dominates(scaled_whole, trial_sum):
                    continue

                chosen[letter] = cid

                if search_parts(idx + 1, scaled_whole, trial_sum, chosen):
                    matched_here = True

                chosen.pop(letter, None)

            return matched_here

        for cid in whole_cands:
            if cid == str(unknown_token):
                keep_whole.add(cid)
                continue

            formula = candidate_formula.get(cid)
            if formula is None:
                continue

            scaled_whole = scale_formula(formula, whole_coeff)

            if search_parts(0, scaled_whole, {}, {}):
                keep_whole.add(cid)

        new_whole = [
            cid
            for cid in whole_cands
            if cid in keep_whole
        ]

        new_parts = {
            letter: [
                cid
                for cid in part_domains[letter]
                if cid in keep_parts[letter]
            ]
            for letter, _ in parts
        }

        return new_whole, new_parts


class ExhaustiveFormulaPruner:
    """
    Exhaustive formula-balance pruning for one reaction.

    This pruner does not require a detected pattern. It checks the necessary
    atom-balance condition:

    .. math::

        \\sum_i c_i F(L_i) = \\sum_j c_j F(R_j)

    The implementation enumerates possible formula sums on each reaction side
    up to ``max_side_formula_sums``. If the number of sums becomes too large,
    pruning is skipped conservatively.

    It is intended to run after cheaper isomer/oligomer pruning and before
    optional split/merge pruning.
    """

    def __init__(self, max_side_formula_sums: int = 200_000) -> None:
        """
        Initialize the pruner.

        :param max_side_formula_sums: Maximum number of possible side sums
            before skipping conservatively.
        :type max_side_formula_sums: int
        """
        self.max_side_formula_sums = int(max_side_formula_sums)

    @staticmethod
    def _clean(counter: Mapping[str, int]) -> Formula:
        """
        Convert element counts into a hashable formula key.

        :param counter: Element-count mapping.
        :type counter: Mapping[str, int]
        :return: Sorted formula tuple.
        :rtype: Formula
        """
        return tuple(
            sorted(
                (str(element), int(count))
                for element, count in counter.items()
                if int(count) != 0
            )
        )

    @staticmethod
    def _parse_string_term(text: str) -> Tuple[str, int]:
        """
        Parse a simple string term such as ``"2A"`` or ``"A"``.

        :param text: Reaction term text.
        :type text: str
        :return: Tuple ``(letter, coeff)``.
        :rtype: Tuple[str, int]
        """
        s = str(text).strip()

        if not s:
            return s, 1

        i = 0
        while i < len(s) and s[i].isdigit():
            i += 1

        if 0 < i < len(s):
            return s[i:], int(s[:i])

        return s, 1

    @classmethod
    def _iter_side(cls, side: Any) -> Tuple[Any, ...]:
        """
        Convert a reaction side into iterable terms.

        :param side: Reaction side.
        :type side: Any
        :return: Tuple of side terms.
        :rtype: Tuple[Any, ...]
        """
        if side is None:
            return ()

        if isinstance(side, str):
            return tuple(
                part.strip()
                for part in side.split("+")
                if part.strip()
            )

        if isinstance(side, MappingABC):
            return tuple(side.items())

        try:
            return tuple(side)
        except TypeError:
            return (side,)

    @classmethod
    def _term_letter_coeff(cls, term: Any) -> Tuple[str, int]:
        """
        Extract ``(letter, coeff)`` from a reaction term.

        Supports:

        - ``ReactionTerm(coeff=2, letter="A")``
        - ``("A", 2)``
        - ``(2, "A")``
        - ``"2A"``
        - ``"A"``

        :param term: Reaction term.
        :type term: Any
        :return: Tuple ``(letter, coeff)``.
        :rtype: Tuple[str, int]
        """
        if hasattr(term, "letter"):
            letter = str(getattr(term, "letter"))
            coeff = int(getattr(term, "coeff", 1))
            return letter, coeff

        if isinstance(term, str):
            return cls._parse_string_term(term)

        if isinstance(term, tuple) and len(term) == 2:
            first, second = term

            if isinstance(first, int):
                return str(second), int(first)

            try:
                return str(first), int(second)
            except (TypeError, ValueError):
                return str(term), 1

        return str(term), 1

    @classmethod
    def _side_terms(cls, side: Any) -> Tuple[Tuple[str, int], ...]:
        """
        Normalize a side into coefficient-combined terms.

        Repeated letters are combined, so ``("A", "A")`` becomes
        ``(("A", 2),)``.

        :param side: Reaction side.
        :type side: Any
        :return: Tuple of ``(letter, coeff)`` terms.
        :rtype: Tuple[Tuple[str, int], ...]
        """
        coeffs: Dict[str, int] = defaultdict(int)
        order: List[str] = []

        for term in cls._iter_side(side):
            letter, coeff = cls._term_letter_coeff(term)

            if not letter or coeff <= 0:
                continue

            if letter not in coeffs:
                order.append(letter)

            coeffs[letter] += int(coeff)

        return tuple((letter, coeffs[letter]) for letter in order)

    def prune(
        self,
        rx: Any,
        working: Mapping[str, List[str]],
        formula_counts: Mapping[str, Dict[str, int]],
        *,
        unknown_token: str = "__UNKNOWN__",
    ) -> Tuple[Dict[str, List[str]], bool]:
        """
        Prune one reaction by general formula balance.

        :param rx: Reaction-like object exposing ``lhs`` and ``rhs``.
        :type rx: Any
        :param working: Current working domains.
        :type working: Mapping[str, List[str]]
        :param formula_counts: Candidate formula counts by candidate ID.
        :type formula_counts: Mapping[str, Dict[str, int]]
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        :return: Tuple ``(updates, contradiction)``.
        :rtype: Tuple[Dict[str, List[str]], bool]
        """
        add_cache: Dict[Tuple[Formula, Formula], Formula] = {}
        scale_cache: Dict[Tuple[Formula, int], Formula] = {}
        candidate_formula_cache: Dict[str, Formula] = {}

        def add_formula(a: Formula, b: Formula) -> Formula:
            key = (a, b)

            if key in add_cache:
                return add_cache[key]

            out: Dict[str, int] = dict(a)

            for element, count in b:
                out[element] = out.get(element, 0) + int(count)

            result = self._clean(out)
            add_cache[key] = result
            return result

        def scale_formula(formula: Formula, coeff: int) -> Formula:
            coeff = int(coeff)

            if coeff == 1:
                return formula

            key = (formula, coeff)

            if key in scale_cache:
                return scale_cache[key]

            result = self._clean({
                element: count * coeff
                for element, count in formula
            })
            scale_cache[key] = result
            return result

        def formula_for_candidate(cid: str) -> Optional[Formula]:
            scid = str(cid)

            if scid in candidate_formula_cache:
                return candidate_formula_cache[scid]

            counts = formula_counts.get(scid)
            if counts is None:
                return None

            formula = self._clean(counts)
            candidate_formula_cache[scid] = formula
            return formula

        lhs_terms = self._side_terms(getattr(rx, "lhs", None))
        rhs_terms = self._side_terms(getattr(rx, "rhs", None))

        involved_letters = {
            letter
            for letter, _ in lhs_terms + rhs_terms
        }

        if not involved_letters:
            return {}, False

        current_domains: Dict[str, List[str]] = {
            letter: [str(cid) for cid in working.get(letter, [])]
            for letter in involved_letters
        }

        for letter, values in current_domains.items():
            if not values:
                return {}, True

            if str(unknown_token) in values:
                return {}, False

            if any(cid not in formula_counts for cid in values):
                return {}, False

        def term_formula_domain(letter: str, coeff: int) -> Set[Formula]:
            out: Set[Formula] = set()

            for cid in current_domains.get(letter, []):
                formula = formula_for_candidate(cid)

                if formula is None:
                    continue

                out.add(scale_formula(formula, coeff))

            return out

        def side_sum_formulas(
            terms: Tuple[Tuple[str, int], ...],
        ) -> Optional[Set[Formula]]:
            sums: Set[Formula] = {()}

            for letter, coeff in terms:
                domain = term_formula_domain(letter, coeff)

                if not domain:
                    return set()

                new: Set[Formula] = set()

                for base in sums:
                    for formula in domain:
                        new.add(add_formula(base, formula))

                        if len(new) >= self.max_side_formula_sums:
                            return None

                sums = new

            return sums

        lhs_sums = side_sum_formulas(lhs_terms)
        rhs_sums = side_sum_formulas(rhs_terms)

        if lhs_sums is None or rhs_sums is None:
            return {}, False

        allowed_sums = lhs_sums & rhs_sums

        if not allowed_sums:
            return {}, True

        def filter_term_values(
            letter: str,
            coeff: int,
            side_terms: Tuple[Tuple[str, int], ...],
        ) -> Optional[List[str]]:
            old_values = current_domains.get(letter, [])

            other_terms = tuple(
                (other_letter, other_coeff)
                for other_letter, other_coeff in side_terms
                if other_letter != letter
            )

            if not other_terms:
                kept: List[str] = []

                for cid in old_values:
                    formula = formula_for_candidate(cid)

                    if formula is None:
                        kept.append(cid)
                        continue

                    if scale_formula(formula, coeff) in allowed_sums:
                        kept.append(cid)

                return kept

            other_sums = side_sum_formulas(other_terms)

            if other_sums is None:
                return None

            if not other_sums:
                return []

            kept = []

            for cid in old_values:
                formula = formula_for_candidate(cid)

                if formula is None:
                    kept.append(cid)
                    continue

                scaled = scale_formula(formula, coeff)

                if any(add_formula(scaled, rest) in allowed_sums for rest in other_sums):
                    kept.append(cid)

            return kept

        for terms in (lhs_terms, rhs_terms):
            for letter, coeff in terms:
                new_values = filter_term_values(letter, coeff, terms)

                if new_values is None:
                    continue

                if not new_values:
                    return {}, True

                current_domains[letter] = new_values

        updates: Dict[str, List[str]] = {}

        for letter in involved_letters:
            old_values = [str(cid) for cid in working.get(letter, [])]
            new_values = current_domains.get(letter, old_values)

            if new_values != old_values:
                updates[letter] = new_values

        return updates, False