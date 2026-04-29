from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple
from collections import defaultdict

from ..Chem.pattern import (
    IsomerPattern,
    OligomerPattern,
    SplitMergePattern,
    PatternDetector,
)
from .mass_pruning import MassConstraintPropagator
from .mass_index import (
    build_mass_index,
    compute_candidate_masses,
    build_mass_index_for_letter
)
from ..Chem.utils import element_counts, counts_to_key, scale_counts
from .domain import Domain


logger = logging.getLogger("syndoku.domain_pruner")


class DomainPruner:
    """
    Domain pruning engine.

    Supports:

    - element-vector pruning for isomer / oligomer / split-merge patterns
    - conservative handling of unknown candidates
    - general mass propagation for other reactions

    Unknown handling
    ----------------
    The unknown token is treated conservatively:

    - it is never interpreted as a real formula
    - it is never used in exact formula-key matching
    - it is retained unless a contradiction proves the branch impossible

    In partial-unknown mode, pruning must remain conservative. In particular,
    reactions that are still unknown-capable are not subjected to exact support
    pruning, because doing so can incorrectly remove valid known assignments
    that depend on unresolved unknown species.
    """

def __init__(
    self,
    mass_pruning: bool = True,
    mass_decimals: int = 2,
    formula_balance_pruning: bool = False,
    split_merge_pruning: bool = True,
    max_formula_sums: int = 200_000,
) -> None:
    """
    Initialize the pruner.

    :param mass_pruning: Whether to enable mass-based propagation.
    :type mass_pruning: bool
    :param mass_decimals: Decimal precision used for quantized mass pruning.
    :type mass_decimals: int
    :param formula_balance_pruning: Whether to enable general atom-balance
        formula pruning after isomer/oligomer pruning.
    :type formula_balance_pruning: bool
    :param split_merge_pruning: Whether to enable explicit split/merge pattern
        pruning.
    :type split_merge_pruning: bool
    :param max_formula_sums: Maximum number of possible formula sums to build
        for one reaction side before skipping conservatively.
    :type max_formula_sums: int
    """
    self.mass_pruning = bool(mass_pruning)
    self.mass_scale = int(10 ** int(mass_decimals))
    self.formula_balance_pruning = bool(formula_balance_pruning)
    self.split_merge_pruning = bool(split_merge_pruning)
    self.max_formula_sums = int(max_formula_sums)
    

    @staticmethod
    def _build_indexes(
        working: Mapping[str, List[str]],
        candidate_formula: Mapping[str, Any],
        element_order: List[str],
        unknown_token: str = "__UNKNOWN__",
    ) -> Tuple[Dict[str, Dict[Tuple[int, ...], Set[str]]], Dict[str, Tuple[int, ...]]]:
        """
        Build formula-key indexes for current working domains.

        Unknown candidates are skipped from exact indexing, since they do not
        correspond to concrete formulas.

        :param working: Current working domains.
        :type working: Mapping[str, List[str]]
        :param candidate_formula: Mapping from candidate ID to formula-like object.
        :type candidate_formula: Mapping[str, Any]
        :param element_order: Fixed element order used for tuple keys.
        :type element_order: List[str]
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        :return: ``(letter_index, candidate_key)`` where ``letter_index`` maps
            letters to formula-key buckets and ``candidate_key`` maps candidate
            IDs to their exact formula keys.
        :rtype: Tuple[Dict[str, Dict[Tuple[int, ...], Set[str]]], Dict[str, Tuple[int, ...]]]
        """
        letter_index: Dict[str, Dict[Tuple[int, ...], Set[str]]] = {}
        candidate_key: Dict[str, Tuple[int, ...]] = {}

        for letter, cids in working.items():
            mapping: Dict[Tuple[int, ...], Set[str]] = defaultdict(set)
            for cid in cids:
                scid = str(cid)
                if scid == str(unknown_token):
                    continue
                if scid not in candidate_formula:
                    continue
                counts = element_counts(candidate_formula[scid])
                key = counts_to_key(counts, element_order)
                mapping[key].add(scid)
                candidate_key[scid] = key
            letter_index[str(letter)] = mapping

        return letter_index, candidate_key

    @staticmethod
    def _build_formula_cache(
        working: Mapping[str, List[str]],
        candidate_formula: Mapping[str, Any],
        element_order: List[str],
        unknown_token: str = "__UNKNOWN__",
    ) -> Tuple[Dict[str, Dict[str, int]], Dict[str, Tuple[int, ...]]]:
        """
        Build reusable per-candidate formula caches for the current working domains.

        Unknown candidates are skipped because they do not correspond to concrete
        formulas.

        :param working: Current working domains.
        :type working: Mapping[str, List[str]]
        :param candidate_formula: Mapping from candidate ID to formula-like object.
        :type candidate_formula: Mapping[str, Any]
        :param element_order: Fixed element order used for tuple keys.
        :type element_order: List[str]
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        :return: Tuple ``(formula_counts, formula_key)`` where
            ``formula_counts[cid]`` is the element-count dictionary and
            ``formula_key[cid]`` is the tuple key.
        :rtype: Tuple[Dict[str, Dict[str, int]], Dict[str, Tuple[int, ...]]]
        """
        seen: Set[str] = set()
        formula_counts: Dict[str, Dict[str, int]] = {}
        formula_key: Dict[str, Tuple[int, ...]] = {}

        for cids in working.values():
            for cid in cids:
                scid = str(cid)
                if scid in seen or scid == str(unknown_token):
                    continue
                seen.add(scid)

                form = candidate_formula.get(scid)
                if form is None:
                    continue

                counts = element_counts(form)
                formula_counts[scid] = counts
                formula_key[scid] = counts_to_key(counts, element_order)

        return formula_counts, formula_key

    @staticmethod
    def _build_letter_index(
        working: Mapping[str, List[str]],
        formula_key: Mapping[str, Tuple[int, ...]],
        unknown_token: str = "__UNKNOWN__",
    ) -> Dict[str, Dict[Tuple[int, ...], Set[str]]]:
        """
        Build per-letter exact formula-key buckets from precomputed candidate keys.

        :param working: Current working domains.
        :type working: Mapping[str, List[str]]
        :param formula_key: Precomputed formula key by candidate ID.
        :type formula_key: Mapping[str, Tuple[int, ...]]
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        :return: Mapping from letter to key-bucket index.
        :rtype: Dict[str, Dict[Tuple[int, ...], Set[str]]]
        """
        letter_index: Dict[str, Dict[Tuple[int, ...], Set[str]]] = {}

        for letter, cids in working.items():
            mapping: Dict[Tuple[int, ...], Set[str]] = defaultdict(set)
            for cid in cids:
                scid = str(cid)
                if scid == str(unknown_token):
                    continue
                key = formula_key.get(scid)
                if key is None:
                    continue
                mapping[key].add(scid)
            letter_index[str(letter)] = mapping

        return letter_index
        
    def _prune_isomer(
        self,
        pattern: IsomerPattern,
        working: Dict[str, List[str]],
        letter_index: Mapping[str, Mapping[Tuple[int, ...], Set[str]]],
        formula_key: Mapping[str, Tuple[int, ...]],
        unknown_token: str = "__UNKNOWN__",
    ) -> Tuple[List[str], List[str]]:
        """
        Prune an isomer pattern.

        Exact formula matching is applied to known candidates. The unknown token
        is retained conservatively.

        :param pattern: Detected isomer pattern.
        :type pattern: IsomerPattern
        :param working: Current working domains.
        :type working: Dict[str, List[str]]
        :param letter_index: Formula-key index by letter.
        :type letter_index: Mapping[str, Mapping[Tuple[int, ...], Set[str]]]
        :param formula_key: Formula key by candidate ID.
        :type formula_key: Mapping[str, Tuple[int, ...]]
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        :return: Pruned candidate lists for the two letters.
        :rtype: Tuple[List[str], List[str]]
        """
        a, b = pattern.a, pattern.b
        a_cands = working.get(a, [])
        b_cands = working.get(b, [])

        common_keys = set(letter_index.get(a, {}).keys()) & set(letter_index.get(b, {}).keys())

        new_a: List[str] = []
        for cid in a_cands:
            scid = str(cid)
            if scid == str(unknown_token):
                new_a.append(scid)
            elif formula_key.get(scid) in common_keys:
                new_a.append(scid)

        new_b: List[str] = []
        for cid in b_cands:
            scid = str(cid)
            if scid == str(unknown_token):
                new_b.append(scid)
            elif formula_key.get(scid) in common_keys:
                new_b.append(scid)

        return new_a, new_b

    def _prune_oligomer(
        self,
        pattern: OligomerPattern,
        working: Dict[str, List[str]],
        formula_counts: Mapping[str, Dict[str, int]],
        formula_key: Mapping[str, Tuple[int, ...]],
        letter_index: Mapping[str, Mapping[Tuple[int, ...], Set[str]]],
        element_order: List[str],
        unknown_token: str = "__UNKNOWN__",
    ) -> Tuple[List[str], List[str]]:
        """
        Prune an oligomer pattern.

        Exact formula multiplication is applied to known candidates. The unknown
        token is retained conservatively.

        :param pattern: Detected oligomer pattern.
        :type pattern: OligomerPattern
        :param working: Current working domains.
        :type working: Dict[str, List[str]]
        :param formula_counts: Precomputed element counts by candidate ID.
        :type formula_counts: Mapping[str, Dict[str, int]]
        :param formula_key: Precomputed formula key by candidate ID.
        :type formula_key: Mapping[str, Tuple[int, ...]]
        :param letter_index: Formula-key index by letter.
        :type letter_index: Mapping[str, Mapping[Tuple[int, ...], Set[str]]]
        :param element_order: Fixed element order used for tuple keys.
        :type element_order: List[str]
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        :return: Pruned candidate lists for monomer and product.
        :rtype: Tuple[List[str], List[str]]
        """
        mono = pattern.monomer
        prod = pattern.product
        n = int(pattern.multiplicity)

        mono_cands = working.get(mono, [])
        prod_cands = working.get(prod, [])
        prod_index = letter_index.get(prod, {})

        kept_mono: List[str] = []
        kept_prod_keys: Set[Tuple[int, ...]] = set()
        keep_prod_unknown = False

        for mid in mono_cands:
            smid = str(mid)
            if smid == str(unknown_token):
                kept_mono.append(smid)
                keep_prod_unknown = True
                continue

            m_counts = formula_counts.get(smid)
            if m_counts is None:
                continue

            total = scale_counts(m_counts, n)
            key = counts_to_key(total, element_order)
            if key in prod_index:
                kept_mono.append(smid)
                kept_prod_keys.add(key)

        kept_prod_ids: List[str] = []
        for pid in prod_cands:
            spid = str(pid)
            if spid == str(unknown_token):
                if keep_prod_unknown:
                    kept_prod_ids.append(spid)
                continue

            if formula_key.get(spid) in kept_prod_keys:
                kept_prod_ids.append(spid)

        return kept_mono, kept_prod_ids

    def _prune_split_merge(
        self,
        pattern: SplitMergePattern,
        working: Dict[str, List[str]],
        candidate_formula: Mapping[str, Any],
        unknown_token: str = "__UNKNOWN__",
    ) -> Tuple[List[str], Dict[str, List[str]]]:
        """
        Prune domains for a generalized split/merge pattern.

        For normalized pattern:

        .. math::

            a A \\rightleftharpoons \\sum_i b_i P_i

        this method keeps only candidates that participate in at least one exact
        formula-compatible combination:

        .. math::

            a F(A) = \\sum_i b_i F(P_i)

        The unknown token is retained conservatively.
        Part letters are explored in ascending order of current domain size
        (smallest-domain-first).

        :param pattern: Detected split/merge pattern.
        :type pattern: SplitMergePattern
        :param working: Current working domains.
        :type working: Dict[str, List[str]]
        :param candidate_formula: Mapping from candidate ID to formula-like object.
        :type candidate_formula: Mapping[str, Any]
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        :return: Tuple ``(new_whole, new_parts)`` where ``new_whole`` is the
            pruned candidate list for the whole letter and ``new_parts`` maps each
            part letter to its pruned candidate list.
        :rtype: Tuple[List[str], Dict[str, List[str]]]
        """
        from ..Chem.formula_ops import add_formula, dominates, equal, scale_formula

        A = str(pattern.whole)
        a = int(pattern.whole_coeff)
        parts = tuple((str(L), int(c)) for L, c in pattern.parts)

        whole_cands = list(working.get(A, []))
        part_domains: Dict[str, List[str]] = {
            L: list(working.get(L, [])) for L, _ in parts
        }

        keep_whole: Set[str] = set()
        keep_parts: Dict[str, Set[str]] = {
            L: set() for L, _ in parts
        }

        ordered_parts: List[Tuple[str, int]] = sorted(
            parts,
            key=lambda x: (len(part_domains.get(x[0], [])), x[0])
        )

        # Cache scaled formulas for part candidates
        scaled_part_cache: Dict[Tuple[str, str], Optional[Dict[str, int]]] = {}
        for L, coeff in parts:
            for cid in part_domains[L]:
                scid = str(cid)
                if scid == str(unknown_token):
                    scaled_part_cache[(L, scid)] = None
                    continue
                f = candidate_formula.get(scid)
                if f is None:
                    scaled_part_cache[(L, scid)] = None
                else:
                    scaled_part_cache[(L, scid)] = scale_formula(f, coeff)

        def search_parts(
            idx: int,
            scaled_a: Dict[str, int],
            current_sum: Dict[str, int],
            chosen: Dict[str, str],
        ) -> bool:
            """
            Backtracking search over part candidates for a fixed whole candidate.

            :param idx: Current recursion depth in ``ordered_parts``.
            :type idx: int
            :param scaled_a: Scaled formula of the whole side.
            :type scaled_a: Dict[str, int]
            :param current_sum: Current accumulated scaled part sum.
            :type current_sum: Dict[str, int]
            :param chosen: Mapping from part letter to chosen candidate ID.
            :type chosen: Dict[str, str]
            :return: ``True`` if at least one valid completion exists from this
                state, otherwise ``False``.
            :rtype: bool
            """
            if idx == len(ordered_parts):
                if equal(scaled_a, current_sum):
                    for L, cid in chosen.items():
                        keep_parts[L].add(cid)
                    return True
                return False

            L, _ = ordered_parts[idx]
            matched_here = False

            for cid in part_domains[L]:
                scid = str(cid)
                if scid == str(unknown_token):
                    keep_parts[L].add(scid)
                    matched_here = True
                    continue

                scaled_part = scaled_part_cache.get((L, scid))
                if scaled_part is None:
                    continue

                trial_sum = add_formula(current_sum, scaled_part)

                if not dominates(scaled_a, trial_sum):
                    continue

                chosen[L] = scid
                if search_parts(idx + 1, scaled_a, trial_sum, chosen):
                    matched_here = True
                chosen.pop(L, None)

            return matched_here

        for xa in whole_cands:
            sxa = str(xa)
            if sxa == str(unknown_token):
                keep_whole.add(sxa)
                continue

            fa = candidate_formula.get(sxa)
            if fa is None:
                continue

            scaled_a = scale_formula(fa, a)
            matched = search_parts(0, scaled_a, {}, {})

            if matched:
                keep_whole.add(sxa)

        new_whole = [str(cid) for cid in whole_cands if str(cid) in keep_whole]
        new_parts = {
            L: [str(cid) for cid in part_domains[L] if str(cid) in keep_parts[L]]
            for L, _ in parts
        }
        return new_whole, new_parts

    def iterative_prune(
        self,
        problem: Any,
        domains: Optional[Dict[str, List[str]]] = None,
        assigned: Optional[Mapping[str, str]] = None,
        max_iters: int = 5,
    ) -> Dict[str, List[str]]:
        """
        Iteratively prune domains until convergence or iteration limit.

        Unknown candidates are supported conservatively.

        :param problem: Problem-like object exposing reactions, formulas, and
            optionally ``unknown_token``.
        :type problem: Any
        :param domains: Initial domain mapping. If ``None``, use
            ``problem.domain()``.
        :type domains: Optional[Dict[str, List[str]]]
        :param assigned: Current partial assignment.
        :type assigned: Optional[Mapping[str, str]]
        :param max_iters: Maximum number of pruning rounds.
        :type max_iters: int
        :return: Pruned working domains.
        :rtype: Dict[str, List[str]]
        """
        unknown_token = str(getattr(problem, "unknown_token", "__UNKNOWN__"))
        allow_unknown = bool(getattr(problem, "allow_unknown", False))

        if domains is None:
            dom = problem.domain()
        else:
            dom = problem.domain_from_mapping(domains)

        assigned_full: Dict[str, str] = {
            str(k): str(v) for k, v in dict(assigned or {}).items()
        }
        assigned_known: Dict[str, str] = {
            L: v for L, v in assigned_full.items()
            if v != unknown_token
        }

        # Enforce singleton domains for assigned letters
        for L, v in assigned_full.items():
            dom.set_candidates(L, [v])

        # Make sure unknown is present for non-fixed letters in partial mode
        if allow_unknown:
            for L in problem.letters:
                if str(L) not in assigned_full:
                    dom.add_candidates(str(L), [unknown_token])

        working = dom.as_dict()
        candidate_formula = problem.formulas

        elem_set: Set[str] = set()
        for form in candidate_formula.values():
            elem_set |= set(element_counts(form).keys())
        element_order = sorted(elem_set)

        candidate_mass = compute_candidate_masses(
            candidate_formula,
            mass_scale=self.mass_scale,
            unknown_token=unknown_token,
        )
        propagator = MassConstraintPropagator(
            mass_scale=self.mass_scale,
            unknown_token=unknown_token,
        )

        changed = True
        it = 0
        while changed and it < max_iters:
            it += 1
            changed = False

            # rebuild Domain object from current working mapping
            dom = problem.domain_from_mapping(working)

            # re-enforce assigned singletons
            for L, v in assigned_full.items():
                dom.set_candidates(L, [v])

            # keep unknown available on non-fixed letters
            if allow_unknown:
                for L in problem.letters:
                    if str(L) not in assigned_full:
                        dom.add_candidates(str(L), [unknown_token])

            working = dom.as_dict()

            formula_counts, formula_key = self._build_formula_cache(
                working,
                candidate_formula,
                element_order,
                unknown_token=unknown_token,
            )
            letter_index = self._build_letter_index(
                working,
                formula_key,
                unknown_token=unknown_token,
            )

            mass_index = (
                build_mass_index(
                    working,
                    candidate_mass,
                    unknown_token=unknown_token,
                )
                if self.mass_pruning
                else {}
            )

            def _refresh_mass_letter(letter: str) -> None:
                if not self.mass_pruning:
                    return
                mass_index[str(letter)] = build_mass_index_for_letter(
                    working.get(str(letter), []),
                    candidate_mass,
                    unknown_token=unknown_token,
                )

            for rx in problem.reactions:
                letters_in_rx = {str(x) for x in problem._letters_in_reaction(rx)}

                # Fully assigned known reaction -> safe to prune
                fully_known = all(L in assigned_known for L in letters_in_rx)

                # Unknown-capable reaction -> skip conservative pruning
                if not fully_known:
                    unknown_capable = False
                    for L in letters_in_rx:
                        if assigned_full.get(L) == unknown_token:
                            unknown_capable = True
                            break
                        if unknown_token in working.get(L, []):
                            unknown_capable = True
                            break
                    if unknown_capable:
                        continue

                pat = PatternDetector.detect(rx)

                if isinstance(pat, IsomerPattern):
                    a, b = str(pat.a), str(pat.b)
                    before_a = len(working.get(a, []))
                    before_b = len(working.get(b, []))

                    new_a, new_b = self._prune_isomer(
                        pat,
                        working,
                        letter_index,
                        formula_key,
                        unknown_token=unknown_token,
                    )

                    if len(new_a) < before_a:
                        dom.set_candidates(a, new_a)
                        working[a] = dom.as_dict()[a]
                        _refresh_mass_letter(a)
                        changed = True

                    if len(new_b) < before_b:
                        dom.set_candidates(b, new_b)
                        working[b] = dom.as_dict()[b]
                        _refresh_mass_letter(b)
                        changed = True

                elif isinstance(pat, OligomerPattern):
                    m = str(pat.monomer)
                    p = str(pat.product)
                    before_m = len(working.get(m, []))
                    before_p = len(working.get(p, []))

                    new_m, new_p = self._prune_oligomer(
                        pat,
                        working,
                        formula_counts,
                        formula_key,
                        letter_index,
                        element_order,
                        unknown_token=unknown_token,
                    )

                    if len(new_m) < before_m:
                        dom.set_candidates(m, new_m)
                        working[m] = dom.as_dict()[m]
                        _refresh_mass_letter(m)
                        changed = True

                    if len(new_p) < before_p:
                        dom.set_candidates(p, new_p)
                        working[p] = dom.as_dict()[p]
                        _refresh_mass_letter(p)
                        changed = True

                elif isinstance(pat, SplitMergePattern):
                    whole = str(pat.whole)
                    before_whole = len(working.get(whole, []))
                    before_parts = {
                        str(L): len(working.get(str(L), []))
                        for L, _ in pat.parts
                    }

                    new_whole, new_parts = self._prune_split_merge(
                        pat,
                        working=working,
                        candidate_formula=candidate_formula,
                        unknown_token=unknown_token,
                    )

                    if len(new_whole) < before_whole:
                        dom.set_candidates(whole, new_whole)
                        working[whole] = dom.as_dict()[whole]
                        _refresh_mass_letter(whole)
                        changed = True

                    for L, _ in pat.parts:
                        sL = str(L)
                        new_list = new_parts.get(sL, working.get(sL, []))
                        if len(new_list) < before_parts[sL]:
                            dom.set_candidates(sL, new_list)
                            working[sL] = dom.as_dict()[sL]
                            _refresh_mass_letter(sL)
                            changed = True

                else:
                    if not self.mass_pruning:
                        continue

                    updates, contradiction = propagator.prune(
                        rx,
                        domains=working,
                        assigned=assigned_known,
                        candidate_mass=candidate_mass,
                        mass_index=mass_index,
                    )

                    if contradiction:
                        for L in updates:
                            if L not in assigned_full:
                                dom.set_candidates(L, [])
                                working[L] = []
                        changed = True
                        break

                    for L, new_list in updates.items():
                        sL = str(L)
                        if len(new_list) < len(working.get(sL, [])):
                            dom.set_candidates(sL, new_list)
                            working[sL] = dom.as_dict()[sL]
                            _refresh_mass_letter(sL)
                            changed = True

            # Final invariant restoration
            for L, v in assigned_full.items():
                dom.set_candidates(L, [v])

            if allow_unknown:
                for L in problem.letters:
                    if str(L) not in assigned_full:
                        dom.add_candidates(str(L), [unknown_token])

            working = dom.as_dict()

        return working