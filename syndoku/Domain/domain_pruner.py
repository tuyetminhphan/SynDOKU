from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple
from collections import Counter, defaultdict
from fractions import Fraction

from ..Chem.pattern import IsomerPattern, OligomerPattern, OtherPattern, PatternDetector
from .mass_pruning import MassConstraintPropagator
from .mass_index import (
    MassIndex,
    build_mass_index,
    compute_candidate_masses,
    keep_between,
    mass_min_max,
    range_sum_min_max,
    build_mass_index_for_letter
)

logger = logging.getLogger("syndoku.domain_pruner")


# --------------------------- Formula utilities ----------------------------


class FormulaAdapter:
    """
    Adapter for HillFormula-like objects, for element-vector pruning.

    Requires:
      - to_dict() -> Mapping[str,int]
    """

    @staticmethod
    def to_counts(obj: Any) -> Dict[str, int]:
        if obj is None:
            return {}
        if hasattr(obj, "to_dict"):
            raw = obj.to_dict()
            return {str(k): int(v) for k, v in raw.items() if int(v) != 0}
        if isinstance(obj, Mapping):
            return {str(k): int(v) for k, v in obj.items() if int(v) != 0}
        raise TypeError("Unsupported formula object: expected HillFormula or mapping")


def counts_to_key(counts: Mapping[str, int], element_order: List[str]) -> Tuple[int, ...]:
    return tuple(int(counts.get(el, 0)) for el in element_order)


def scale_counts(counts: Mapping[str, int], n: int) -> Dict[str, int]:
    return {el: int(cnt) * int(n) for el, cnt in counts.items()}

# ---------------------------- Domain pruner -----------------------------

class DomainPruner:
    """
    Domain pruning engine:
      - element-vector pruning (isomer + oligomer)
      - general mass propagation for all other reactions
    """

    def __init__(self, mass_pruning: bool = True, mass_decimals: int = 2) -> None:
        self.mass_pruning = bool(mass_pruning)
        self.mass_scale = int(10 ** int(mass_decimals))

    @staticmethod
    def _build_indexes(
        working: Mapping[str, List[str]],
        candidate_formula: Mapping[str, Any],
        element_order: List[str],
    ) -> Tuple[Dict[str, Dict[Tuple[int, ...], Set[str]]], Dict[str, Tuple[int, ...]]]:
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

    def _prune_isomer(
        self,
        pattern: IsomerPattern,
        working: Dict[str, List[str]],
        letter_index: Mapping[str, Mapping[Tuple[int, ...], Set[str]]],
        candidate_key: Mapping[str, Tuple[int, ...]],
    ) -> Tuple[List[str], List[str]]:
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

    def iterative_prune(
        self,
        problem: Any,
        domains: Optional[Dict[str, List[str]]] = None,
        assigned: Optional[Mapping[str, str]] = None,
        max_iters: int = 5,
    ) -> Dict[str, List[str]]:
        # seed working domains
        if domains is None:
            working: Dict[str, List[str]] = {k: list(v) for k, v in problem.domain().as_dict().items()}
        else:
            working = {k: list(v) for k, v in domains.items()}

        assigned = dict(assigned or {})
        for L, v in assigned.items():
            working[L] = [v]

        candidate_formula = problem.fpool

        # element order (stable)
        elem_set: Set[str] = set()
        for form in candidate_formula.values():
            elem_set |= set(FormulaAdapter.to_counts(form).keys())
        element_order = sorted(elem_set)

        # Mass cache
        candidate_mass = compute_candidate_masses(candidate_formula, mass_scale=self.mass_scale)
        propagator = MassConstraintPropagator(mass_scale=self.mass_scale)

        changed = True
        it = 0
        while changed and it < max_iters:
            it += 1
            changed = False

            # indexes based on current working
            letter_index, candidate_key = self._build_indexes(working, candidate_formula, element_order)
            
            # mass index (optional)
            mass_index = build_mass_index(working, candidate_mass) if self.mass_pruning else {}

            def _refresh_mass_letter(letter: str) -> None:
                if not self.mass_pruning:
                    return
                mass_index[letter] = build_mass_index_for_letter(
                    working.get(letter, []), candidate_mass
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
                        _refresh_mass_letter(pat.a)
                        changed = True

                    if len(new_b) < before_b:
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
                        working[pat.monomer] = new_m
                        _refresh_mass_letter(pat.monomer)
                        changed = True

                    if len(new_p) < before_p:
                        working[pat.product] = new_p
                        _refresh_mass_letter(pat.product)
                        changed = True

                else:
                    if not self.mass_pruning:
                        continue

                    updates, contradiction = propagator.prune(
                        rx,
                        domains=working,
                        assigned=assigned,
                        candidate_mass=candidate_mass,
                        mass_index=mass_index,
                    )
                    if contradiction:
                        # force wipe-out to signal unsat branch quickly
                        for L in updates:
                            working[L] = []
                        changed = True
                        break

                    for L, new_list in updates.items():
                        if len(new_list) < len(working.get(L, [])):
                            working[L] = new_list
                            _refresh_mass_letter(L)
                            changed = True

            # keep assigned singleton invariant
            for L, v in assigned.items():
                working[L] = [v]

        return working
