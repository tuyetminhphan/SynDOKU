from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple, Mapping, Optional, Any, Set
from collections import Counter, defaultdict

# from .problem import Problem
from .domain import Domain   # your Domain class


# --------------------------- Formula utilities ----------------------------

class FormulaAdapter:
    """
    Helpers to work with HillFormula-like objects.

    Assumes HillFormula has a method `.element_counts()` returning
    mapping element -> int.
    """

    @staticmethod
    def to_counts(obj: Any) -> Dict[str, int]:
        """
        Return a dict element -> count for obj.

        Accepts:
        - objects with `.element_counts()`
        - plain Mapping[str, int]
        """
        if obj is None:
            return {}
        if hasattr(obj, "to_dict"):
            raw = obj.to_dict()
            return {str(k): int(v) for k, v in raw.items() if int(v) != 0}
        if isinstance(obj, Mapping):
            return {str(k): int(v) for k, v in obj.items() if int(v) != 0}
        raise TypeError("Unsupported formula object: expected HillFormula or mapping")


def counts_to_key(counts: Mapping[str, int], element_order: List[str]) -> Tuple[int, ...]:
    """Return a tuple key for hashing according to element_order."""
    return tuple(int(counts.get(el, 0)) for el in element_order)


def scale_counts(counts: Mapping[str, int], n: int) -> Dict[str, int]:
    return {el: int(cnt) * n for el, cnt in counts.items()}


# ---------------------------- Pattern detector ---------------------------

@dataclass(frozen=True)
class IsomerPattern:
    a: str
    b: str
    coeff: int = 1


@dataclass(frozen=True)
class OligomerPattern:
    monomer: str
    product: str
    multiplicity: int


@dataclass(frozen=True)
class OtherPattern:
    pass


class PatternDetector:
    """
    Detect simple reaction patterns from Reaction instances.

    Expected Reaction API:
      - reaction.lhs, reaction.rhs: iterable of ReactionTerm with .letter, .coeff

    Detection rules:
      - Isomer: single-letter left and single-letter right with equal coeff
      - Oligomer: n*X -> Y (or reverse) where letters differ and n > 1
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

        return OtherPattern()


# ---------------------------- Domain pruner -----------------------------


class DomainPruner:
    """
    Domain pruner that detects simple patterns (isomer, oligomer)
    and shrinks domains accordingly.

    Mass loss is *ignored*: for an oligomer pattern n*B -> C we require
    formula(C) == n * formula(B) (element-wise).
    """

    def __init__(self, enumeration_threshold: int = 10000) -> None:
        """
        :param enumeration_threshold:
            Reserved for future small-enumeration on 'other' reactions.
        :type enumeration_threshold: int
        """
        self.enumeration_threshold = int(enumeration_threshold)

    # --- internal index builder (no separate class) -------------------

    @staticmethod
    def _build_indexes(
        working: Mapping[str, List[str]],
        candidate_formula: Mapping[str, Any],
        element_order: List[str],
    ) -> Tuple[
        Dict[str, Dict[Tuple[int, ...], Set[str]]],  # letter_index
        Dict[str, Tuple[int, ...]],                  # candidate_key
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

    # --- core prune primitives ---------------------------------------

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

    # --- public API --------------------------------------------------

    def iterative_prune(
        self,
        problem: Any,   # Problem
        # domain: Domain,
        max_iters: int = 10,
    ) -> Domain:
        """
        Run iterative pruning over all reactions in `problem`
        until no change or `max_iters` is reached.

        :param problem: Problem instance (must provide .reactions and .fpool).
        :type problem: Problem
        :param domain: Current Domain (per-letter set of fpool keys).
        :type domain: Domain
        :param max_iters: Maximum number of pruning passes.
        :type max_iters: int
        :return: New pruned Domain.
        :rtype: Domain
        """
        # Domain -> plain dict letter -> list[str]
        working: Dict[str, List[str]] = problem.domain().as_dict()

        candidate_formula: Mapping[str, Any] = problem.fpool

        # fix element order once (union of all elements in fpool)
        elem_set: Set[str] = set()
        for form in candidate_formula.values():
            elem_set |= set(FormulaAdapter.to_counts(form).keys())
        element_order: List[str] = sorted(elem_set)

        changed = True
        it = 0

        while changed and it < max_iters:
            it += 1
            changed = False

            # rebuild indexes for this iteration
            letter_index, candidate_key = self._build_indexes(
                working, candidate_formula, element_order
            )

            for rx in problem.reactions:
                pat = PatternDetector.detect(rx)

                if isinstance(pat, IsomerPattern):
                    before_a = len(working.get(pat.a, []))
                    before_b = len(working.get(pat.b, []))
                    new_a, new_b = self._prune_isomer(
                        pat, working, letter_index, candidate_key
                    )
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

                # OtherPattern: no aggressive pruning for now

        return Domain.from_mapping(working)
