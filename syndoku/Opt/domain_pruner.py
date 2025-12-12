from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Mapping, Any, Set, Optional, Iterable
from collections import defaultdict, Counter

# from .isomer_oligomer import IsomerPattern, OligomerPattern, PatternDetector
from .domain import Domain 


# --------------------------- Formula utilities ----------------------------


class FormulaAdapter:
    """
    Helpers to work with HillFormula-like objects.

    The adapter converts an input formula object into a mapping
    ``element -> count``.

    Accepted formula inputs
    -----------------------
    - Objects exposing ``.to_dict()`` returning ``Mapping[element, count]``
    - Plain ``Mapping[str, int]``

    Notes
    -----
    Zeros are removed.
    """

    @staticmethod
    def to_counts(obj: Any) -> Dict[str, int]:
        """
        Convert a formula object into ``Dict[str, int]`` of element counts.

        :param obj: Formula-like object.
        :type obj: Any
        :returns: Element counts (zeros removed).
        :rtype: Dict[str, int]
        :raises TypeError: If the object cannot be interpreted as a formula.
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
        Return monoisotopic mass for obj via HillFormula.monoisotopic_mass().

        :param obj: HillFormula-like object
        :type obj: Any
        :return: Monoisotopic mass
        :rtype: float
        :raises TypeError: If obj does not provide monoisotopic_mass()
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
    Detect simple reaction patterns from Reaction instances.

    Expected Reaction API:
      - reaction.lhs, reaction.rhs: iterable of ReactionTerm with .letter, .coeff

    Detection rules:
      - Isomer: single-letter left and single-letter right with equal coeff
      - Oligomer: n*X -> Y (or reverse) where letters differ and n > 1 (and Y coeff == 1)
      - SingleSidePattern: either side has exactly one collapsed term
    """

    @staticmethod
    def detect(reaction: Any) -> Any:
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
                return IsomerPattern(a=la, b=lb, coeff=ca)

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
                return p

        # single side pattern detection: either side has exactly one collapsed term
        if len(lhs) == 1 and len(rhs) >= 1:
            return SingleSidePattern(
                single_is_lhs=True,
                single=(lhs[0][0], int(lhs[0][1])),
                other=tuple((l, int(c)) for l, c in rhs),
            )

        if len(rhs) == 1 and len(lhs) >= 1:
            return SingleSidePattern(
                single_is_lhs=False,
                single=(rhs[0][0], int(rhs[0][1])),
                other=tuple((l, int(c)) for l, c in lhs),
            )

        return OtherPattern()

# ---------------------------- Domain pruner -----------------------------


class DomainPruner:
    """
    Domain pruner that detects simple patterns (isomer, oligomer, single-side)
    and shrinks domains accordingly.

    - Isomer: keep only formulas that appear on both sides (by element-count key).
    - Oligomer: require exact element-wise multiplicity.
    - SingleSidePattern: mass-based necessary constraints.
    """

    def __init__(self, enumeration_threshold: int = 10000, mass_pruning: bool = True) -> None:
        self.enumeration_threshold = int(enumeration_threshold)
        self.mass_pruning = bool(mass_pruning)

    # --- internal index builder -------------------

    @staticmethod
    def _build_indexes(
        working: Mapping[str, List[str]],
        candidate_formula: Mapping[str, Any],
        element_order: List[str],
    ) -> Tuple[
        Dict[str, Dict[Tuple[int, ...], Set[str]]],  # letter_index
        Dict[str, Tuple[int, ...]],  # candidate_key
    ]:
        """
        Build:
          - letter_index[letter][key] -> set(candidate_ids)
          - candidate_key[cid] -> key
        where key is the element-vector tuple in `element_order`.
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


    # --- mass pruning -----------------------------------------------

    @staticmethod
    def _compute_candidate_masses(candidate_formula: Mapping[str, Any]) -> Dict[str, Optional[float]]:
        """
        Precompute monoisotopic masses for candidates using HillFormula.monoisotopic_mass().

        If mass cannot be computed, store None and keep candidate during mass pruning.
        """
        out: Dict[str, Optional[float]] = {}
        for cid, form in candidate_formula.items():
            try:
                out[cid] = float(FormulaAdapter.monoisotopic_mass(form))
            except Exception:
                out[cid] = None
        return out

    @staticmethod
    def _mass_stats_for_letter(
        cids: List[str],
        candidate_mass: Mapping[str, Optional[float]],
    ) -> Tuple[Optional[float], Optional[float]]:
        vals = [candidate_mass.get(cid) for cid in cids]
        vals = [v for v in vals if v is not None]
        if not vals:
            return None, None
        return float(min(vals)), float(max(vals))

    @staticmethod
    def _filter_by_mass_upper_bound(
        cids: List[str],
        candidate_mass: Mapping[str, Optional[float]],
        ub: float,
    ) -> List[str]:
        kept: List[str] = []
        for cid in cids:
            m = candidate_mass.get(cid)
            if m is None or m <= ub:
                kept.append(cid)
        return kept

    @staticmethod
    def _filter_by_mass_lower_bound(
        cids: List[str],
        candidate_mass: Mapping[str, Optional[float]],
        lb: float,
    ) -> List[str]:
        kept: List[str] = []
        for cid in cids:
            m = candidate_mass.get(cid)
            if m is None or m >= lb:
                kept.append(cid)
        return kept

    # --- pruning primitives ---------------------------------------

    def _prune_isomer(
        self,
        pattern: IsomerPattern,
        working: Dict[str, List[str]],
        letter_index: Mapping[str, Mapping[Tuple[int, ...], Set[str]]],
        candidate_key: Mapping[str, Tuple[int, ...]],
    ) -> Tuple[List[str], List[str]]:
        """
        Filter candidates for an isomer pattern A >> B (or A << B).

        Keeps only candidates whose element-count key exists on BOTH sides.
        """
        a, b = pattern.a, pattern.b
        a_cands = working.get(a, [])
        b_cands = working.get(b, [])

        a_keys = set(letter_index.get(a, {}).keys())
        b_keys = set(letter_index.get(b, {}).keys())
        common_keys = a_keys & b_keys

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
        Filter candidates for an oligomer pattern n*B >> C (or reverse).

        Assumes exact element-wise multiplicity, i.e.
            counts(C) == n * counts(B)
        with NO mass loss.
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

        # deduplicate product ids
        kept_prod_ids = list(dict.fromkeys(kept_prod_ids))
        return kept_mono, kept_prod_ids

    # --- mass pruning primitives ---------------------------------------

    def _prune_mass_single_side(
        self,
        pattern: SingleSidePattern,
        working: Dict[str, List[str]],
        candidate_mass: Mapping[str, Optional[float]],
    ) -> Dict[str, List[str]]:
        """
        Mass pruning for any reaction where one side is a single term.

        Let the single term be a*S and the other side be sum_i b_i*X_i.
        We apply necessary constraints:

        1) For each X_i:
             mass(X_i) <= (a * max_mass(S)) / b_i

        2) For S:
             mass(S) >= max_i (b_i * min_mass(X_i)) / a

        3) Range overlap:
             mass(S) in [ (sum_i b_i*min_mass(X_i))/a , (sum_i b_i*max_mass(X_i))/a ]
           if all those minima/maxima exist.

        NOTE: We treat the "single side" species S as the *anchor*.
        This works for both directions (1->k and k->1) because the mass
        inequalities are direction-independent for the purpose of pruning:
        all other terms must fit under the single-side maximum, and the
        single-side must be heavy enough to cover the other-side minima
        given stoichiometry.
        """
        (S, a) = pattern.single
        a = int(a)
        if a <= 0:
            return {}

        out: Dict[str, List[str]] = {}

        s_cids = working.get(S, [])
        _, s_max = self._mass_stats_for_letter(s_cids, candidate_mass)
        if s_max is None:
            return {}

        # (1) Upper-bound each other letter using max mass of the single side
        for (X, b) in pattern.other:
            b = int(b)
            if b <= 0:
                continue
            x_cids = working.get(X, [])
            ub = (a * float(s_max)) / float(b)
            new_x = self._filter_by_mass_upper_bound(x_cids, candidate_mass, ub)
            if len(new_x) < len(x_cids):
                out[X] = new_x

        # (2) Lower-bound the single side using minima of other side
        lbs: List[float] = []
        min_total: Optional[float] = 0.0
        max_total: Optional[float] = 0.0

        for (X, b) in pattern.other:
            b = int(b)
            if b <= 0:
                continue
            x_cids = working.get(X, [])
            x_min, x_max = self._mass_stats_for_letter(x_cids, candidate_mass)

            if x_min is not None:
                lbs.append((b * float(x_min)) / float(a))
                min_total = None if min_total is None else (min_total + b * float(x_min))
            else:
                min_total = None

            if x_max is not None:
                max_total = None if max_total is None else (max_total + b * float(x_max))
            else:
                max_total = None

        new_s = s_cids
        if lbs:
            lb = max(lbs)
            new_s = self._filter_by_mass_lower_bound(new_s, candidate_mass, lb)

        # (3) Range overlap if possible
        if min_total is not None and max_total is not None:
            lo = float(min_total) / float(a)
            hi = float(max_total) / float(a)
            kept: List[str] = []
            for cid in new_s:
                m = candidate_mass.get(cid)
                if m is None or (lo <= m <= hi):
                    kept.append(cid)
            new_s = kept

        if len(new_s) < len(s_cids):
            out[S] = new_s

        return out

    # --- public API --------------------------------------------------

    def iterative_prune(self, problem: Any, max_iters: int = 10) -> Domain:
        """
        Run iterative pruning over all reactions in `problem`
        until no change or `max_iters` is reached.

        Expected Problem API:
          - problem.reactions : iterable of reactions
          - problem.fpool     : mapping candidate_id -> HillFormula-like object
          - problem.domain()  : returns Domain (letter -> list[candidate_id])
        """
        working: Dict[str, List[str]] = problem.domain().as_dict()
        candidate_formula: Mapping[str, Any] = problem.fpool

        # fix element order once (union of all elements in fpool)
        elem_set: Set[str] = set()
        for form in candidate_formula.values():
            elem_set |= set(FormulaAdapter.to_counts(form).keys())
        element_order: List[str] = sorted(elem_set)

        # precompute masses once
        candidate_mass = self._compute_candidate_masses(candidate_formula)

        changed = True
        it = 0

        while changed and it < max_iters:
            it += 1
            changed = False

            # rebuild indexes for this iteration (for element-wise pruning)
            letter_index, candidate_key = self._build_indexes(
                working, candidate_formula, element_order
            )

            for rx in problem.reactions:
                pat = PatternDetector.detect(rx)

                if isinstance(pat, IsomerPattern):
                    before_a = len(working.get(pat.a, []))
                    before_b = len(working.get(pat.b, []))
                    new_a, new_b = self._prune_isomer(pat, working, letter_index, candidate_key)
                    if len(new_a) < before_a:
                        working[pat.a] = new_a
                        changed = True
                    if len(new_b) < before_b:
                        working[pat.b] = new_b
                        changed = True

                elif isinstance(pat, OligomerPattern):
                    before_m = len(working.get(pat.monomer, []))
                    before_p = len(working.get(pat.product, []))
                    new_m, new_p = self._prune_oligomer(
                        pat, working, candidate_formula, letter_index, element_order
                    )
                    if len(new_m) < before_m:
                        working[pat.monomer] = new_m
                        changed = True
                    if len(new_p) < before_p:
                        working[pat.product] = new_p
                        changed = True

                elif self.mass_pruning and isinstance(pat, SingleSidePattern):
                    updates = self._prune_mass_single_side(pat, working, candidate_mass)
                    for letter, new_list in updates.items():
                        if len(new_list) < len(working.get(letter, [])):
                            working[letter] = new_list
                            changed = True

                # OtherPattern: no aggressive pruning for now

        return Domain.from_mapping(working)
