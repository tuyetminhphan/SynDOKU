from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from ..Chem.conservation_law import ConservationLaw, ConservationLawFinder
from ..Chem.pattern import PatternDetector, SplitMergePattern
from ..Chem.utils import counts_to_key, element_counts

from .domain import Domain
from .formula_pruning import (
    ExhaustiveFormulaPruner,
    FormulaScaleGroupPruner,
    SplitMergePruner,
)
from .mass_index import (
    build_mass_index,
    build_mass_index_for_letter,
    compute_candidate_masses,
)
from .mass_pruning import MassConstraintPropagator
from ..Utils.trace import PruningTrace


logger = logging.getLogger("syndoku.domain_pruner")


class DomainPruner:
    """
    Domain pruning engine.

    Supports:

    - isomer pruning
    - oligomer pruning
    - optional split/merge pruning
    - optional exhaustive formula-balance pruning
    - optional mass propagation
    - conservative handling of unknown candidates
    - optional unified pruning traces
    - optional affected-frontier pruning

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

    Pruning order
    -------------

    The per-reaction pruning order is:

    1. isomer pruning
    2. oligomer pruning
    3. split/merge pattern pruning
    4. exhaustive formula-balance pruning
    5. mass propagation

    Exhaustive formula pruning is intentionally run after the pattern-specific
    formula pruners.

    Affected-frontier pruning
    -------------------------
    If ``affected_only=True`` and an ``affected_letters`` set is provided,
    only reactions touching the current frontier are processed. Any letter whose
    domain is reduced becomes part of the next frontier.

    **Example**

    .. code-block:: python

        A + B >> C
        C >> D
        E + H >> K

        # If C is assigned, affected_letters={"C"}.
        # Only reactions touching C are considered first:
        # A + B >> C and C >> D.
        # E + H >> K is skipped.

    """

    def __init__(
        self,
        io_pruning: bool = True,
        split_merge_pruning: bool = True,
        exhaustive_formula_pruning: bool = False,
        max_formula_sums: int = 200_000,
        max_level: int = 12,
        mass_pruning: bool = True,
        mass_decimals: int = 3,
    ) -> None:
        """
        Initialize the pruner.

        :param io_pruning: Whether to enable isomer & oligomer pruning.
        :type io_pruning: bool
        :param split_merge_pruning: Whether to enable split/merge pattern pruning.
        :type split_merge_pruning: bool
        :param exhaustive_formula_pruning: Whether to enable exhaustive general
            formula-balance pruning.
        :type exhaustive_formula_pruning: bool
        :param max_formula_sums: Maximum number of formula sums to build before
            skipping exhaustive formula pruning conservatively.
        :type max_formula_sums: int
        :param max_level: Maximum multiplicity for oligomer pruning.
        :type max_level: int
        :param mass_pruning: Whether to enable mass-based propagation.
        :type mass_pruning: bool
        :param mass_decimals: Decimal precision used for quantized mass pruning.
        :type mass_decimals: int
        """
        self.io_pruning = bool(io_pruning)
        self.split_merge_pruning = bool(split_merge_pruning)
        self.exhaustive_formula_pruning = bool(exhaustive_formula_pruning)

        self.max_level = int(max_level)
        self.mass_pruning = bool(mass_pruning)
        self.mass_scale = int(10 ** int(mass_decimals))

        self.scale_group_pruner = FormulaScaleGroupPruner()
        self.split_merge_pruner = SplitMergePruner()
        self.exhaustive_formula_pruner = ExhaustiveFormulaPruner(
            max_side_formula_sums=max_formula_sums,
        )

        self.last_traces: List[PruningTrace] = []
        self.last_stats: Dict[str, int] = {}

    @staticmethod
    def _reaction_letters(reaction: Any) -> Set[str]:
        """
        Return all letters appearing in a reaction.

        :param reaction: Reaction-like object with ``lhs`` and ``rhs`` terms.
        :type reaction: Any
        :return: Set of reaction letters.
        :rtype: Set[str]
        """
        return {
            str(term.letter)
            for term in (*reaction.lhs, *reaction.rhs)
        }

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
        Build reusable per-candidate formula caches for current working domains.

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

                formula = candidate_formula.get(scid)

                if formula is None:
                    continue

                counts = element_counts(formula)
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


    def _get_conservation_law(
        self,
        problem: Any,
    ) -> ConservationLaw:
        """
        Return the conservation law associated with a problem.

        If ``problem.conservation_law`` already exists, it is reused. Otherwise
        the law is computed lazily from the reaction network and cached back on
        the problem object when possible.

        :param problem: Problem-like object exposing ``reactions`` and
            ``letters``.
        :type problem: Any
        :return: Conservation-law summary containing inferred isomers and
            oligomers.
        :rtype: ConservationLaw
        """
        law = getattr(problem, "conservation_law", None)

        # if law is not None:
        #     return law

        # law = ConservationLawFinder.from_problem(
        #     problem,
        #     max_level=self.max_level,
        # )

        # try:
        #     setattr(problem, "conservation_law", law)
        # except Exception:
        #     logger.debug(
        #         "Could not cache conservation law on problem",
        #         exc_info=True,
        #     )

        return law

    @staticmethod
    def _snapshot(
        working: Mapping[str, List[str]],
        letters: Iterable[str],
    ) -> Dict[str, List[str]]:
        """
        Build a small domain snapshot for selected letters.

        :param working: Current working domains.
        :type working: Mapping[str, List[str]]
        :param letters: Letters to include.
        :type letters: Iterable[str]
        :return: Domain snapshot.
        :rtype: Dict[str, List[str]]
        """
        return {
            str(letter): list(working.get(str(letter), []))
            for letter in letters
        }

    @staticmethod
    def _has_size_change(
        before: Mapping[str, List[str]],
        after: Mapping[str, List[str]],
    ) -> bool:
        """
        Check whether any domain size changed.

        :param before: Domain snapshot before pruning.
        :type before: Mapping[str, List[str]]
        :param after: Domain snapshot after pruning.
        :type after: Mapping[str, List[str]]
        :return: Whether any size changed.
        :rtype: bool
        """
        for letter, old_values in before.items():
            if len(after.get(letter, [])) != len(old_values):
                return True

        return False

    def iterative_prune(
        self,
        problem: Any,
        domains: Optional[Dict[str, List[str]]] = None,
        assigned: Optional[Mapping[str, str]] = None,
        max_iters: int = 5,
        *,
        traces: bool = False,
        depth: Optional[int] = None,
        trace_preview_limit: int = 10,
        affected_letters: Optional[Iterable[str]] = None,
        affected_only: bool = True,
    ) -> Dict[str, List[str]]:
        """
        Iteratively prune domains until convergence or iteration limit.

        Unknown candidates are supported conservatively.

        If ``traces=True``, pruning trace events are automatically stored in
        ``self.last_traces``. The return value remains the pruned domain mapping.

        If ``affected_only=True``, only reactions touching the current affected
        frontier are processed. The frontier is updated with letters whose
        domains are reduced.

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
        :param traces: Whether to collect pruning trace events.
        :type traces: bool
        :param depth: Optional search depth for trace events.
        :type depth: Optional[int]
        :param trace_preview_limit: Maximum number of removed candidates shown
            per letter in each trace.
        :type trace_preview_limit: int
        :param affected_letters: Initial frontier of changed letters.
        :type affected_letters: Optional[Iterable[str]]
        :param affected_only: Whether to restrict pruning to reactions touched
            by the current affected frontier.
        :type affected_only: bool
        :return: Pruned working domains.
        :rtype: Dict[str, List[str]]
        """

        self.last_traces = []
        trace_enabled = bool(traces)
        trace_events = self.last_traces

        stats: Dict[str, int] = {
            "pruning_rounds": 0,
            "reaction_visits": 0,
            "changed_rounds": 0,
            "io_groups": 0,
            "scale_group_visits": 0,
        }

        unknown_token = str(getattr(problem, "unknown_token", "__UNKNOWN__"))
        allow_unknown = bool(getattr(problem, "allow_unknown", False))

        if domains is None:
            dom: Domain = problem.domain()
        else:
            dom = problem.domain_from_mapping(domains)

        assigned_full: Dict[str, str] = {
            str(letter): str(value)
            for letter, value in dict(assigned or {}).items()
        }
        assigned_known: Dict[str, str] = {
            letter: value
            for letter, value in assigned_full.items()
            if value != unknown_token
        }

        if affected_only and affected_letters is not None:
            frontier: Optional[Set[str]] = {
                str(letter)
                for letter in affected_letters
            }
        elif affected_only and assigned_full:
            frontier = set(assigned_full)
        else:
            frontier = None

        # Enforce singleton domains for assigned letters.
        for letter, value in assigned_full.items():
            dom.set_candidates(letter, [value])

        # Make sure unknown is present for non-fixed letters in partial mode.
        if allow_unknown:
            for letter in problem.letters:
                sletter = str(letter)

                if sletter not in assigned_full:
                    dom.add_candidates(sletter, [unknown_token])

        working = dom.as_dict()
        candidate_formula = problem.fpool

        elem_set: Set[str] = set()
        for formula in candidate_formula.values():
            elem_set |= set(element_counts(formula).keys())

        element_order = sorted(elem_set)

        conservation_law = self._get_conservation_law(problem)
        io_groups = tuple(getattr(conservation_law, "io_groups", ()))
        stats["io_groups"] = len(io_groups)

        scale_group_enabled = self.io_pruning

        group_index: Dict[str, Set[int]] = defaultdict(set)
        for idx, group in enumerate(io_groups):
            for letter in group.members:
                group_index[str(letter)].add(idx)

        candidate_mass: Dict[str, Optional[int]] = {}
        propagator: Optional[MassConstraintPropagator] = None

        if self.mass_pruning:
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
        iteration = 0

        while changed and iteration < max_iters:
            if frontier is not None and not frontier:
                break

            iteration += 1
            stats["pruning_rounds"] += 1
            changed = False
            next_frontier: Set[str] = set()



            # Rebuild Domain object from current working mapping.
            dom = problem.domain_from_mapping(working)

            # Re-enforce assigned singletons.
            for letter, value in assigned_full.items():
                dom.set_candidates(letter, [value])

            # Keep unknown available on non-fixed letters.
            if allow_unknown:
                for letter in problem.letters:
                    sletter = str(letter)

                    if sletter not in assigned_full:
                        dom.add_candidates(sletter, [unknown_token])

            working = dom.as_dict()

            formula_counts: Dict[str, Dict[str, int]] = {}
            formula_key: Dict[str, Tuple[int, ...]] = {}
            letter_index: Dict[str, Dict[Tuple[int, ...], Set[str]]] = {}

            def _rebuild_formula_indexes() -> None:
                """
                Rebuild formula caches and per-letter indexes.

                :return: None.
                :rtype: None
                """
                nonlocal formula_counts, formula_key, letter_index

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

            _rebuild_formula_indexes()

            mass_index = (
                build_mass_index(
                    working,
                    candidate_mass,
                    unknown_token=unknown_token,
                )
                if self.mass_pruning
                else {}
            )

            group_signature: Dict[int, Tuple[Tuple[str, Tuple[str, ...]], ...]] = {}

            def _refresh_mass_letter(letter: str) -> None:
                """
                Refresh the mass index for one letter.

                :param letter: Letter whose mass index should be refreshed.
                :type letter: str
                :return: None.
                :rtype: None
                """
                if not self.mass_pruning:
                    return

                mass_index[str(letter)] = build_mass_index_for_letter(
                    working.get(str(letter), []),
                    candidate_mass,
                    unknown_token=unknown_token,
                )

            def _apply_update(letter: str, new_list: List[str]) -> bool:
                """
                Apply a candidate-list update to one unassigned letter.

                Assigned letters are fixed. They can trigger pruning of
                neighbors, but their singleton domain is not pruned here.

                :param letter: Letter to update.
                :type letter: str
                :param new_list: New candidate list.
                :type new_list: List[str]
                :return: Whether the domain size decreased.
                :rtype: bool
                """
                nonlocal changed

                sletter = str(letter)

                if sletter in assigned_full:
                    return False

                old_list = working.get(sletter, [])

                if len(new_list) < len(old_list):
                    dom.set_candidates(sletter, new_list)
                    working[sletter] = dom.as_dict()[sletter]
                    _refresh_mass_letter(sletter)
                    changed = True
                    next_frontier.add(sletter)
                    return True

                return False

            def _append_domain_trace(
                *,
                event: str,
                reaction: Any,
                before: Mapping[str, List[str]],
                after: Mapping[str, List[str]],
                reason: Optional[str] = None,
                meta: Optional[Mapping[str, Any]] = None,
                result: Optional[bool] = None,
            ) -> None:
                """
                Append a domain pruning trace if tracing is enabled and useful.

                :param event: Domain-pruning event name.
                :type event: str
                :param reaction: Reaction object or string.
                :type reaction: Any
                :param before: Domain snapshot before pruning.
                :type before: Mapping[str, List[str]]
                :param after: Domain snapshot after pruning.
                :type after: Mapping[str, List[str]]
                :param reason: Optional reason.
                :type reason: Optional[str]
                :param meta: Optional metadata.
                :type meta: Optional[Mapping[str, Any]]
                :param result: Optional result flag.
                :type result: Optional[bool]
                :return: None.
                :rtype: None
                """
                if not trace_enabled:
                    return

                if not self._has_size_change(before, after) and result is None:
                    return

                trace_events.append(
                    PruningTrace.domain(
                        event=event,
                        reaction=reaction,
                        before=before,
                        after=after,
                        iteration=iteration,
                        depth=depth,
                        assignment=assigned_full,
                        result=result,
                        reason=reason,
                        meta=meta,
                        preview_limit=trace_preview_limit,
                    )
                )

            def _run_io_groups(
                seed_letters: Iterable[str],
                *,
                reaction: Any,
                reason: str,
            ) -> Set[str]:
                """
                Run formula-scale groups touching the seed letters.

                The propagation is local: if one group prunes a letter, all
                groups touching that changed letter are scheduled.

                :param seed_letters: Seed letters.
                :type seed_letters: Iterable[str]
                :param reaction: Reaction context for tracing.
                :type reaction: Any
                :param reason: Trace reason.
                :type reason: str
                :return: Letters whose domains changed.
                :rtype: Set[str]
                """
                if not scale_group_enabled:
                    return set()

                pending: Set[int] = set()
                for letter in seed_letters:
                    pending.update(group_index.get(str(letter), set()))

                locally_changed: Set[str] = set()

                while pending:
                    group_id = pending.pop()
                    group = io_groups[group_id]
                    affected = tuple(str(letter) for letter in group.members)

                    if any(letter not in working for letter in affected):
                        continue

                    sig = tuple(
                        (letter, tuple(working.get(letter, [])))
                        for letter in affected
                    )

                    if group_signature.get(group_id) == sig:
                        continue

                    group_signature[group_id] = sig

                    before = self._snapshot(working, affected)

                    updates = self.scale_group_pruner.prune(
                        group,
                        working=working,
                        formula_counts=formula_counts,
                        element_order=element_order,
                        unknown_token=unknown_token,
                    )

                    updated_letters: Set[str] = set()

                    for letter, new_values in updates.items():
                        if _apply_update(str(letter), new_values):
                            updated_letters.add(str(letter))

                    after = self._snapshot(working, affected)

                    _append_domain_trace(
                        event="formula_scale_group",
                        reaction=reaction,
                        before=before,
                        after=after,
                        reason=reason,
                        meta={
                            "source": "conservation_law",
                            "ray": [str(x) for x in group.ray],
                            "levels": [
                                {
                                    "level": int(level),
                                    "members": list(members),
                                }
                                for level, members in group.levels
                            ],
                        },
                    )

                    if updated_letters:
                        stats["scale_group_visits"] += 1
                        locally_changed.update(updated_letters)

                        _rebuild_formula_indexes()

                        for letter in updated_letters:
                            pending.update(group_index.get(letter, set()))

                return locally_changed

            for rx in problem.reactions:
                letters_in_rx = self._reaction_letters(rx)

                if frontier is not None and not (letters_in_rx & frontier):
                    continue

                stats["reaction_visits"] += 1

                fully_known = all(
                    letter in assigned_known
                    for letter in letters_in_rx
                )

                if not fully_known:
                    unknown_capable = False

                    for letter in letters_in_rx:
                        if assigned_full.get(letter) == unknown_token:
                            unknown_capable = True
                            break

                        if unknown_token in working.get(letter, []):
                            unknown_capable = True
                            break

                    if unknown_capable:
                        continue

                changed_by_rx: Set[str] = set()

                # --------------------------------------------------------
                # 1. Mass propagation
                # --------------------------------------------------------
                if self.mass_pruning and propagator is not None:
                    before = self._snapshot(working, letters_in_rx)

                    updates, contradiction = propagator.prune(
                        rx,
                        domains=working,
                        assigned=assigned_known,
                        candidate_mass=candidate_mass,
                        mass_index=mass_index,
                    )

                    if contradiction:
                        emptied: List[str] = []

                        for letter in updates:
                            sletter = str(letter)

                            if sletter not in assigned_full:
                                dom.set_candidates(sletter, [])
                                working[sletter] = []
                                emptied.append(sletter)

                        if emptied:
                            changed = True
                            next_frontier.update(emptied)
                            changed_by_rx.update(emptied)

                        after = self._snapshot(working, letters_in_rx)

                        _append_domain_trace(
                            event="mass_contradiction",
                            reaction=rx,
                            before=before,
                            after=after,
                            reason="mass propagation contradiction",
                            result=False,
                        )

                        break

                    for letter, new_list in updates.items():
                        sletter = str(letter)

                        if _apply_update(sletter, new_list):
                            changed_by_rx.add(sletter)

                    after = self._snapshot(working, letters_in_rx)

                    _append_domain_trace(
                        event="mass",
                        reaction=rx,
                        before=before,
                        after=after,
                        reason="mass propagation pruning",
                    )

                    if changed_by_rx:
                        _rebuild_formula_indexes()

                # --------------------------------------------------------
                # 2. Formula-scale group pruning touching this reaction
                # --------------------------------------------------------
                scale_changed = _run_io_groups(
                    set(letters_in_rx) | set(changed_by_rx),
                    reaction=rx,
                    reason="left-nullspace formula-scale group pruning",
                )

                changed_by_rx.update(scale_changed)

                # --------------------------------------------------------
                # 3. Split/merge pruning
                # --------------------------------------------------------
                pat = PatternDetector.detect(rx)

                if self.split_merge_pruning and isinstance(pat, SplitMergePattern):
                    whole = str(pat.whole)
                    part_letters = tuple(str(letter) for letter, _ in pat.parts)
                    affected = (whole,) + part_letters

                    before = self._snapshot(working, affected)

                    new_whole, new_parts = self.split_merge_pruner.prune(
                        pat,
                        working=working,
                        candidate_formula=candidate_formula,
                        unknown_token=unknown_token,
                    )

                    split_changed: Set[str] = set()

                    if _apply_update(whole, new_whole):
                        split_changed.add(whole)

                    for letter, _ in pat.parts:
                        sletter = str(letter)

                        if _apply_update(
                            sletter,
                            new_parts.get(sletter, working.get(sletter, [])),
                        ):
                            split_changed.add(sletter)

                    after = self._snapshot(working, affected)

                    _append_domain_trace(
                        event="split_merge",
                        reaction=rx,
                        before=before,
                        after=after,
                        reason="split/merge formula support pruning",
                        meta={
                            "whole": whole,
                            "whole_coeff": int(pat.whole_coeff),
                            "parts": [
                                (str(letter), int(coeff))
                                for letter, coeff in pat.parts
                            ],
                        },
                    )

                    if split_changed:
                        changed_by_rx.update(split_changed)
                        _rebuild_formula_indexes()

                        scale_changed = _run_io_groups(
                            split_changed,
                            reaction=rx,
                            reason=(
                                "left-nullspace formula-scale group pruning "
                                "after split/merge"
                            ),
                        )

                        changed_by_rx.update(scale_changed)

                # --------------------------------------------------------
                # 4. Exhaustive general formula-balance pruning
                # --------------------------------------------------------
                if self.exhaustive_formula_pruning:
                    before = self._snapshot(working, letters_in_rx)

                    updates, contradiction = self.exhaustive_formula_pruner.prune(
                        rx,
                        working=working,
                        formula_counts=formula_counts,
                        unknown_token=unknown_token,
                    )

                    if contradiction:
                        emptied = []

                        for letter in letters_in_rx:
                            if letter not in assigned_full:
                                dom.set_candidates(letter, [])
                                working[letter] = []
                                emptied.append(letter)

                        if emptied:
                            changed = True
                            next_frontier.update(emptied)
                            changed_by_rx.update(emptied)

                        after = self._snapshot(working, letters_in_rx)

                        _append_domain_trace(
                            event="exhaustive_formula_contradiction",
                            reaction=rx,
                            before=before,
                            after=after,
                            reason="no common formula-balanced side sum",
                            result=False,
                        )

                        break

                    exhaustive_changed: Set[str] = set()

                    for letter, new_list in updates.items():
                        sletter = str(letter)

                        if _apply_update(sletter, new_list):
                            exhaustive_changed.add(sletter)

                    after = self._snapshot(working, letters_in_rx)

                    _append_domain_trace(
                        event="exhaustive_formula",
                        reaction=rx,
                        before=before,
                        after=after,
                        reason="exhaustive formula-balance pruning",
                    )

                    if exhaustive_changed:
                        changed_by_rx.update(exhaustive_changed)
                        _rebuild_formula_indexes()

                        scale_changed = _run_io_groups(
                            exhaustive_changed,
                            reaction=rx,
                            reason=(
                                "left-nullspace formula-scale group pruning "
                                "after exhaustive formula"
                            ),
                        )

                        changed_by_rx.update(scale_changed)

            for letter, value in assigned_full.items():
                dom.set_candidates(letter, [value])

            if allow_unknown:
                for letter in problem.letters:
                    sletter = str(letter)

                    if sletter not in assigned_full:
                        dom.add_candidates(sletter, [unknown_token])

            working = dom.as_dict()

            if changed:
                stats["changed_rounds"] += 1

            if frontier is not None:
                frontier = next_frontier

        self.last_stats = stats
        return working