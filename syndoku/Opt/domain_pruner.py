from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple
from collections import Counter, defaultdict
from bisect import bisect_left, bisect_right

from .domain import Domain


logger = logging.getLogger("syndoku.domain_pruner")

# --------------------------- Formula utilities ----------------------------


class FormulaAdapter:
    """
    Small adapter for HillFormula-like objects.

    Assumptions
    -----------
    The formula objects stored in ``problem.fpool`` implement:

    - ``to_dict() -> Mapping[str, int]``: element counts
    - ``monoisotopic_mass() -> float``: monoisotopic mass

    These assumptions match your existing HillFormula API.

    Notes
    -----
    This adapter exists only to normalize access and handle a mapping-based
    fallback for element counts.
    """

    @staticmethod
    def to_counts(obj: Any) -> Dict[str, int]:
        """
        Convert a HillFormula-like object to element counts.

        Accepted inputs
        ---------------
        - HillFormula-like objects with ``.to_dict()``
        - Plain mappings ``Mapping[str, int]``

        :param obj: Formula object or mapping.
        :type obj: Any
        :returns: Element counts with zeros removed.
        :rtype: Dict[str, int]
        :raises TypeError: If the input type is unsupported.
        """
        if obj is None:
            return {}
        if hasattr(obj, "to_dict"):
            raw = obj.to_dict()
            return {str(k): int(v) for k, v in raw.items() if int(v) != 0}
        if isinstance(obj, Mapping):
            return {str(k): int(v) for k, v in obj.items() if int(v) != 0}
        raise TypeError("Unsupported formula object: expected HillFormula or mapping")

    @staticmethod
    def monoisotopic_mass(obj: Any) -> float:
        """
        Return monoisotopic mass via ``HillFormula.monoisotopic_mass()``.

        :param obj: HillFormula-like object.
        :type obj: Any
        :returns: Monoisotopic mass.
        :rtype: float
        :raises TypeError: If ``obj`` does not implement ``.monoisotopic_mass()``.
        """
        if obj is None:
            return 0.0
        if hasattr(obj, "monoisotopic_mass") and callable(getattr(obj, "monoisotopic_mass")):
            return float(obj.monoisotopic_mass())
        raise TypeError("Formula object does not implement .monoisotopic_mass()")


def counts_to_key(
    counts: Mapping[str, int], element_order: List[str]
) -> Tuple[int, ...]:
    """
    Convert ``element->count`` into a fixed-length tuple key.

    :param counts: Element counts.
    :type counts: Mapping[str, int]
    :param element_order: Global element ordering (defines vector positions).
    :type element_order: List[str]
    :returns: Vector key aligned to ``element_order``.
    :rtype: Tuple[int, ...]
    """
    return tuple(int(counts.get(el, 0)) for el in element_order)


def scale_counts(counts: Mapping[str, int], n: int) -> Dict[str, int]:
    """
    Multiply counts by an integer coefficient.

    :param counts: Element counts.
    :type counts: Mapping[str, int]
    :param n: Scale factor.
    :type n: int
    :returns: Scaled element counts.
    :rtype: Dict[str, int]
    """
    return {el: int(cnt) * n for el, cnt in counts.items()}


# ---------------------------- Pattern detector -----------------------------

@dataclass(frozen=True)
class IsomerPattern:
    """Single-to-single with equal coefficients: ``a*A -> a*B``."""
    a: str
    b: str
    coeff: int = 1


@dataclass(frozen=True)
class OligomerPattern:
    """Oligomerization: ``n*X -> Y`` (or reverse), where ``n>1`` and ``X!=Y``."""
    monomer: str
    product: str
    multiplicity: int


@dataclass(frozen=True)
class SingleSidePattern:
    """
    One side collapses to exactly one letter term (letter, coeff),
    and the other side has >= 1 terms.

    Examples:
      - 2A -> B + C        => single_is_lhs=True,  single=('A',2), other=(('B',1),('C',1))
      - D + E -> F         => single_is_lhs=False, single=('F',1), other=(('D',1),('E',1))
      - G -> 2H + I        => single_is_lhs=True,  single=('G',1), other=(('H',2),('I',1))
      - 2A -> 3B           => single_is_lhs=True,  single=('A',2), other=(('B',3),)
    """
    single_is_lhs: bool
    single: Tuple[str, int]
    other: Tuple[Tuple[str, int], ...]


@dataclass(frozen=True)
class OtherPattern:
    """Fallback marker."""
    pass


class PatternDetector:
    """
    Detect simple reaction patterns from a Reaction instance.

    Expected Reaction API
    ---------------------
    - ``reaction.lhs`` and ``reaction.rhs`` are iterables of terms, each term provides:
      - ``term.letter``: variable name (e.g. "A")
      - ``term.coeff``: integer stoichiometric coefficient

    Returned patterns
    -----------------
    - :class:`IsomerPattern`
    - :class:`OligomerPattern`
    - :class:`SingleSidePattern`
    - :class:`OtherPattern`
    """

    @staticmethod
    def detect(reaction: Any) -> Any:
        """
        Detect a pruning pattern from a reaction.

        :param reaction: Reaction-like object (see class docstring).
        :type reaction: Any
        :returns: A pattern instance.
        :rtype: Any
        """
        lhs = [(t.letter, int(t.coeff)) for t in reaction.lhs]
        rhs = [(t.letter, int(t.coeff)) for t in reaction.rhs]

        def collapse(terms: Iterable[Tuple[str, int]]) -> List[Tuple[str, int]]:
            counts: Dict[str, int] = Counter()
            for letter, coeff in terms:
                counts[letter] += int(coeff)
            return list(counts.items())

        lhs = collapse(lhs)
        rhs = collapse(rhs)

        # isomer-like: single letter each side, equal coefficients
        if len(lhs) == 1 and len(rhs) == 1:
            la, ca = lhs[0]
            lb, cb = rhs[0]
            if ca == cb:
                p = IsomerPattern(a=la, b=lb, coeff=ca)
                # logger.debug("Detected IsomerPattern: %s", p)
                return p

        # oligomer detection: two distinct letters overall
        letters = set([l for l, _ in lhs] + [l for l, _ in rhs])
        if len(letters) == 2:

            def match(side_from, side_to):
                if len(side_from) == 1 and len(side_to) == 1:
                    lf, cf = side_from[0]
                    lt, ct = side_to[0]
                    if cf > 1 and ct == 1 and lf != lt:
                        return OligomerPattern(
                            monomer=lf,
                            product=lt,
                            multiplicity=cf,
                        )
                return None

            p = match(lhs, rhs) or match(rhs, lhs)
            if p:
                # logger.debug("Detected OligomerPattern: %s", p)
                return p

        # single side pattern detection: either side has exactly one collapsed term
        if len(lhs) == 1:
            p = SingleSidePattern(
                single_is_lhs=True,
                single=(lhs[0][0], int(lhs[0][1])),
                other=tuple((l, int(c)) for l, c in rhs),
            )
            # logger.debug("Detected SingleSidePattern: %s", p)
            return p

        if len(rhs) == 1:
            p = SingleSidePattern(
                single_is_lhs=False,
                single=(rhs[0][0], int(rhs[0][1])),
                other=tuple((l, int(c)) for l, c in lhs),
            )
            # logger.debug("Detected SingleSidePattern: %s", p)
            return p

        return OtherPattern()

# ---------------------------- Domain pruner -----------------------------


class DomainPruner:
    """
    Domain pruning engine for formula-assignment CSPs.

    Implements:
      - element-vector pruning (isomer + oligomer)
      - fast mass pruning for :class:`SingleSidePattern`

    Mass pruning acceleration
    -------------------------
    - Precompute candidate masses once.
    - Quantize masses to ``mass_decimals`` digits and store as integers ``mass * scale``.
    - Per-letter sorted mass lists + ``bisect`` for fast bound cuts.
    """

    def __init__(self, mass_pruning: bool = True, mass_decimals: int = 1) -> None:
        """
        :param mass_pruning: Enable mass pruning.
        :type mass_pruning: bool
        :param mass_decimals: Number of decimal digits kept for mass pruning.
        :type mass_decimals: int
        """
        self.mass_pruning = bool(mass_pruning)
        self.mass_scale = int(10 ** int(mass_decimals))

        logger.debug(
            "Initialized DomainPruner(mass_pruning=%s, mass_decimals=%d)",
            self.mass_pruning,
            mass_decimals,
        )

    @staticmethod
    def _build_indexes(
        working: Mapping[str, List[str]],
        candidate_formula: Mapping[str, Any],
        element_order: List[str],
    ) -> Tuple[
        Dict[str, Dict[Tuple[int, ...], Set[str]]],
        Dict[str, Tuple[int, ...]],
    ]:
        """
        Build element-vector indexes for the current working domain.

        :param working: Current domain mapping letter -> candidate id list.
        :type working: Mapping[str, List[str]]
        :param candidate_formula: Candidate id -> HillFormula-like object.
        :type candidate_formula: Mapping[str, Any]
        :param element_order: Fixed element order used for keys.
        :type element_order: List[str]
        :returns: (letter_index, candidate_key)
        :rtype: Tuple[Dict[str, Dict[Tuple[int, ...], Set[str]]], Dict[str, Tuple[int, ...]]]
        """
        letter_index: Dict[str, Dict[Tuple[int, ...], Set[str]]] = {}
        candidate_key: Dict[str, Tuple[int, ...]] = {}

        for letter, cids in working.items():
            mapping: Dict[Tuple[int, ...], Set[str]] = defaultdict(set)
            for cid in cids:
                if cid not in candidate_formula:
                    continue
                counts = FormulaAdapter.to_counts(candidate_formula[cid])
                key = counts_to_key(counts, element_order)
                mapping[key].add(cid)
                candidate_key[cid] = key
            letter_index[letter] = mapping

        return letter_index, candidate_key

    def _compute_candidate_masses(self, candidate_formula: Mapping[str, Any]) -> Dict[str, Optional[int]]:
        """
        Precompute quantized monoisotopic masses for all candidates.

        :param candidate_formula: Candidate id -> HillFormula-like object.
        :type candidate_formula: Mapping[str, Any]
        :returns: Candidate id -> mass integer (or None if unknown).
        :rtype: Dict[str, Optional[int]]
        """
        out: Dict[str, Optional[int]] = {}
        scale = float(self.mass_scale)
        for cid, form in candidate_formula.items():
            try:
                m = float(FormulaAdapter.monoisotopic_mass(form))
                out[cid] = int(round(m * scale))
            except Exception:
                out[cid] = None
        return out

    @staticmethod
    def _build_mass_index_for_letter(
        cids: List[str],
        candidate_mass: Mapping[str, Optional[int]],
    ) -> Tuple[List[int], List[str], List[str]]:
        """
        Build per-letter sorted mass index.

        :param cids: Candidate ids.
        :type cids: List[str]
        :param candidate_mass: Candidate id -> mass integer (or None).
        :type candidate_mass: Mapping[str, Optional[int]]
        :returns: (sorted_masses, sorted_ids, unknown_ids)
        :rtype: Tuple[List[int], List[str], List[str]]
        """
        pairs: List[Tuple[int, str]] = []
        unknown: List[str] = []
        for cid in cids:
            m = candidate_mass.get(cid)
            if m is None:
                unknown.append(cid)
            else:
                pairs.append((int(m), cid))
        pairs.sort(key=lambda x: x[0])
        masses = [p[0] for p in pairs]
        ids = [p[1] for p in pairs]
        return masses, ids, unknown

    def _build_mass_index(
        self,
        working: Mapping[str, List[str]],
        candidate_mass: Mapping[str, Optional[int]],
    ) -> Dict[str, Tuple[List[int], List[str], List[str]]]:
        """
        Build mass indices for all letters.

        :param working: Current domain mapping.
        :type working: Mapping[str, List[str]]
        :param candidate_mass: Candidate id -> mass integer (or None).
        :type candidate_mass: Mapping[str, Optional[int]]
        :returns: Mass index dict.
        :rtype: Dict[str, Tuple[List[int], List[str], List[str]]]
        """
        return {
            letter: self._build_mass_index_for_letter(cids, candidate_mass)
            for letter, cids in working.items()
        }

    @staticmethod
    def _mass_min_max(masses: List[int]) -> Tuple[Optional[int], Optional[int]]:
        """
        :param masses: Sorted masses.
        :type masses: List[int]
        :returns: (min_mass, max_mass) or (None, None).
        :rtype: Tuple[Optional[int], Optional[int]]
        """
        if not masses:
            return None, None
        return masses[0], masses[-1]

    @staticmethod
    def _keep_leq(masses: List[int], ids: List[str], unknown: List[str], ub: int) -> List[str]:
        """
        Keep candidates with mass <= ub.

        :param masses: Sorted known masses.
        :type masses: List[int]
        :param ids: Candidate ids aligned with masses.
        :type ids: List[str]
        :param unknown: Candidate ids with unknown mass (always kept).
        :type unknown: List[str]
        :param ub: Upper bound mass.
        :type ub: int
        :returns: Kept candidate ids.
        :rtype: List[str]
        """
        j = bisect_right(masses, ub)
        return ids[:j] + unknown

    @staticmethod
    def _keep_geq(masses: List[int], ids: List[str], unknown: List[str], lb: int) -> List[str]:
        """
        Keep candidates with mass >= lb.

        :param masses: Sorted known masses.
        :type masses: List[int]
        :param ids: Candidate ids aligned with masses.
        :type ids: List[str]
        :param unknown: Candidate ids with unknown mass (always kept).
        :type unknown: List[str]
        :param lb: Lower bound mass.
        :type lb: int
        :returns: Kept candidate ids.
        :rtype: List[str]
        """
        j = bisect_left(masses, lb)
        return ids[j:] + unknown

    @staticmethod
    def _keep_between(
        masses: List[int],
        ids: List[str],
        unknown: List[str],
        lo: int,
        hi: int,
    ) -> List[str]:
        """
        Keep candidates with lo <= mass <= hi.

        :param masses: Sorted known masses.
        :type masses: List[int]
        :param ids: Candidate ids aligned with masses.
        :type ids: List[str]
        :param unknown: Candidate ids with unknown mass (always kept).
        :type unknown: List[str]
        :param lo: Lower bound.
        :type lo: int
        :param hi: Upper bound.
        :type hi: int
        :returns: Kept candidate ids.
        :rtype: List[str]
        """
        if lo > hi:
            return unknown[:]
        left = bisect_left(masses, lo)
        right = bisect_right(masses, hi)
        return ids[left:right] + unknown

    def _prune_isomer(
        self,
        pattern: IsomerPattern,
        working: Dict[str, List[str]],
        letter_index: Mapping[str, Mapping[Tuple[int, ...], Set[str]]],
        candidate_key: Mapping[str, Tuple[int, ...]],
    ) -> Tuple[List[str], List[str]]:
        """
        Apply isomer pruning.

        :param pattern: Isomer pattern.
        :type pattern: IsomerPattern
        :param working: Working domain mapping.
        :type working: Dict[str, List[str]]
        :param letter_index: Per-letter element-vector index.
        :type letter_index: Mapping[str, Mapping[Tuple[int, ...], Set[str]]]
        :param candidate_key: Candidate id -> element-vector key.
        :type candidate_key: Mapping[str, Tuple[int, ...]]
        :returns: (new_a_candidates, new_b_candidates)
        :rtype: Tuple[List[str], List[str]]
        """
        a, b = pattern.a, pattern.b
        a_cands = working.get(a, [])
        b_cands = working.get(b, [])

        common_keys = set(letter_index.get(a, {}).keys()) & set(letter_index.get(b, {}).keys())
        new_a = [cid for cid in a_cands if candidate_key.get(cid) in common_keys]
        new_b = [cid for cid in b_cands if candidate_key.get(cid) in common_keys]
        return new_a, new_b

    def _prune_oligomer(
        self,
        pattern: OligomerPattern,
        working: Dict[str, List[str]],
        candidate_formula: Mapping[str, Any],
        letter_index: Mapping[str, Mapping[Tuple[int, ...], Set[str]]],
        element_order: List[str],
    ) -> Tuple[List[str], List[str]]:
        """
        Apply oligomer pruning (exact element-wise multiplicity).

        :param pattern: Oligomer pattern.
        :type pattern: OligomerPattern
        :param working: Working domain mapping.
        :type working: Dict[str, List[str]]
        :param candidate_formula: Candidate id -> HillFormula-like object.
        :type candidate_formula: Mapping[str, Any]
        :param letter_index: Per-letter element-vector index.
        :type letter_index: Mapping[str, Mapping[Tuple[int, ...], Set[str]]]
        :param element_order: Fixed element order.
        :type element_order: List[str]
        :returns: (new_monomer_candidates, new_product_candidates)
        :rtype: Tuple[List[str], List[str]]
        """
        mono = pattern.monomer
        prod = pattern.product
        n = int(pattern.multiplicity)

        mono_cands = working.get(mono, [])
        prod_index = letter_index.get(prod, {})

        kept_mono: List[str] = []
        kept_prod_keys: Set[Tuple[int, ...]] = set()

        for mid in mono_cands:
            if mid not in candidate_formula:
                continue
            m_counts = FormulaAdapter.to_counts(candidate_formula[mid])
            total = scale_counts(m_counts, n)
            key = counts_to_key(total, element_order)
            if key in prod_index:
                kept_mono.append(mid)
                kept_prod_keys.add(key)

        kept_prod_ids: List[str] = []
        for key in kept_prod_keys:
            kept_prod_ids.extend(list(prod_index[key]))

        kept_prod_ids = list(dict.fromkeys(kept_prod_ids))
        return kept_mono, kept_prod_ids

    def _prune_mass_single_side(
        self,
        pattern: SingleSidePattern,
        working: Dict[str, List[str]],
        mass_index: Dict[str, Tuple[List[int], List[str], List[str]]],
    ) -> Dict[str, List[str]]:
        """
        Apply fast mass pruning for a :class:`SingleSidePattern`.

        :param pattern: Single-side pattern.
        :type pattern: SingleSidePattern
        :param working: Working domain mapping.
        :type working: Dict[str, List[str]]
        :param mass_index: Per-letter sorted mass index.
        :type mass_index: Dict[str, Tuple[List[int], List[str], List[str]]]
        :returns: Letter -> pruned candidate id list (only for affected letters).
        :rtype: Dict[str, List[str]]
        """
        (S, a) = pattern.single
        a = int(a)
        if a <= 0:
            return {}

        s_masses, s_ids, s_unknown = mass_index.get(S, ([], [], []))
        _, s_max = self._mass_min_max(s_masses)
        if s_max is None:
            return {}

        out: Dict[str, List[str]] = {}

        # (1) prune each other letter by upper bound from max(S)
        a_smax = a * int(s_max)
        for (X, b) in pattern.other:
            b = int(b)
            if b <= 0:
                continue
            x_masses, x_ids, x_unknown = mass_index.get(X, ([], [], []))
            ub = a_smax // b  # floor
            new_x = self._keep_leq(x_masses, x_ids, x_unknown, ub)
            if len(new_x) < len(working.get(X, [])):
                out[X] = new_x

        # (2) prune S by lower bound from mins on other side
        lbs: List[int] = []
        min_total: Optional[int] = 0
        max_total: Optional[int] = 0

        for (X, b) in pattern.other:
            b = int(b)
            if b <= 0:
                continue
            x_masses, _, _ = mass_index.get(X, ([], [], []))
            x_min, x_max = self._mass_min_max(x_masses)

            if x_min is not None:
                lbs.append((b * int(x_min) + a - 1) // a)  # ceil
                min_total = None if min_total is None else (min_total + b * int(x_min))
            else:
                min_total = None

            if x_max is not None:
                max_total = None if max_total is None else (max_total + b * int(x_max))
            else:
                max_total = None

        new_s = working.get(S, [])

        if lbs:
            lb = max(lbs)
            new_s = self._keep_geq(s_masses, s_ids, s_unknown, lb)

        # (3) range overlap for S if possible
        if min_total is not None and max_total is not None:
            lo = (min_total + a - 1) // a  # ceil
            hi = max_total // a            # floor
            new_s = self._keep_between(s_masses, s_ids, s_unknown, lo, hi)

        if len(new_s) < len(working.get(S, [])):
            out[S] = new_s

        return out

    def iterative_prune(self, problem: Any, max_iters: int = 10) -> Domain:
        """
        Iteratively prune the domain until convergence or ``max_iters``.

        :param problem: Problem-like object with ``.reactions``, ``.fpool``, ``.domain()``.
        :type problem: Any
        :param max_iters: Maximum number of pruning iterations.
        :type max_iters: int
        :returns: Pruned domain.
        :rtype: Domain
        """
        working: Dict[str, List[str]] = problem.domain().as_dict()
        candidate_formula: Mapping[str, Any] = problem.fpool

        logger.info(
            "Starting iterative domain pruning (max_iters=%d)",
            max_iters,
        )


        elem_set: Set[str] = set()
        for form in candidate_formula.values():
            elem_set |= set(FormulaAdapter.to_counts(form).keys())
        element_order: List[str] = sorted(elem_set)

        candidate_mass = self._compute_candidate_masses(candidate_formula)

        changed = True
        it = 0

        while changed and it < max_iters:
            it += 1
            changed = False
            logger.debug("Pruning iteration %d", it)

            letter_index, candidate_key = self._build_indexes(
                working, candidate_formula, element_order
            )

            mass_index: Dict[str, Tuple[List[int], List[str], List[str]]]
            mass_index = self._build_mass_index(working, candidate_mass) if self.mass_pruning else {}

            def _refresh_mass_letter(letter: str) -> None:
                if not self.mass_pruning:
                    return
                mass_index[letter] = self._build_mass_index_for_letter(
                    working.get(letter, []),
                    candidate_mass,
                )

            for rx in problem.reactions:
                pat = PatternDetector.detect(rx)

                if isinstance(pat, IsomerPattern):
                    before_a = len(working.get(pat.a, []))
                    before_b = len(working.get(pat.b, []))
                    new_a, new_b = self._prune_isomer(pat, working, letter_index, candidate_key)

                    if len(new_a) < before_a:
                        logger.debug("Isomer prune %s: %d → %d",
                                     pat.a, len(working[pat.a]), len(new_a))

                        working[pat.a] = new_a
                        _refresh_mass_letter(pat.a)
                        changed = True

                    if len(new_b) < before_b:
                        logger.debug("Isomer prune %s: %d → %d",
                                     pat.b, len(working[pat.b]), len(new_b))

                        working[pat.b] = new_b
                        _refresh_mass_letter(pat.b)
                        changed = True

                elif isinstance(pat, OligomerPattern):
                    before_m = len(working.get(pat.monomer, []))
                    before_p = len(working.get(pat.product, []))
                    new_m, new_p = self._prune_oligomer(
                        pat, working, candidate_formula, letter_index, element_order
                    )

                    if len(new_m) < before_m:
                        logger.debug("Oligomer prune %s: %d → %d",
                                     pat.monomer, len(working[pat.monomer]), len(new_m))
                        working[pat.monomer] = new_m
                        _refresh_mass_letter(pat.monomer)
                        changed = True

                    if len(new_p) < before_p:
                        logger.debug("Oligomer prune %s: %d → %d",
                                     pat.product, len(working[pat.product]), len(new_p))
                        working[pat.product] = new_p
                        _refresh_mass_letter(pat.product)
                        changed = True

                elif self.mass_pruning and isinstance(pat, SingleSidePattern):
                    updates = self._prune_mass_single_side(pat, working, mass_index)
                    for letter, new_list in updates.items():
                        if len(new_list) < len(working.get(letter, [])):
                            logger.debug(
                                "Mass prune %s: %d → %d",
                                letter,
                                len(working[letter]),
                                len(new_list),
                            )
                            working[letter] = new_list
                            _refresh_mass_letter(letter)
                            changed = True
        logger.info(
            "Finished iterative pruning in %d iteration(s)", it
        )

        return Domain.from_mapping(working)

    def prune_mass_locally(
        self,
        problem: Any,
        working: Dict[str, List[str]],
        assigned: Dict[str, str],
        changed_letter: str,
    ) -> set[str]:
        if not self.mass_pruning:
            return set()

        logger.debug(
            "Local mass pruning triggered by assignment %s",
            changed_letter,
        )
        candidate_formula = problem.fpool
        candidate_mass = self._compute_candidate_masses(candidate_formula)

        # build mass index only for unassigned letters
        mass_index = {
            L: self._build_mass_index_for_letter(
                working[L], candidate_mass
            )
            for L in working
            if L not in assigned
        }

        changed_letters: set[str] = set()

        for rx in problem.reactions:
            letters = {t.letter for t in rx.lhs} | {t.letter for t in rx.rhs}
            if changed_letter not in letters:
                continue

            pat = PatternDetector.detect(rx)
            if not isinstance(pat, SingleSidePattern):
                continue

            updates = self._prune_mass_single_side(
                pat, working, mass_index
            )

            for L, new_list in updates.items():
                if L in assigned:
                    continue  # freeze assigned letters

                if len(new_list) < len(working.get(L, [])):
                    logger.debug(
                        "Local mass prune %s: %d → %d",
                        L,
                        len(working[L]),
                        len(new_list),
                    )
                    working[L] = new_list
                    mass_index[L] = self._build_mass_index_for_letter(
                        new_list, candidate_mass
                    )
                    changed_letters.add(L)

        return changed_letters
