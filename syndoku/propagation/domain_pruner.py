"""Implementation helpers for :mod:`syndoku.propagation.domain_pruner`."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from ..chem.conservation_law import ConservationLawFinder
from ..chem.utils import counts_to_key, element_counts

from ..models.domain import Domain
from .composition_poset import CompositionPoset, CompositionPosetPruner
from .formula_pruning import IOGroupPruner
from .mass_index import (
    build_mass_index,
    build_mass_index_for_letter,
    compute_candidate_masses,
)
from .mass_pruning import MassConstraintPropagator
from ..utils.trace import PruningTrace


logger = logging.getLogger(__name__)


class DomainPruner:
    """
    Domain pruning engine using compressed IOGroup pruning.

    Pruning order:

    1. mass pruning
    2. IOGroup pruning
       - same-level isomer pruning first
       - cross-level oligomer pruning second
    """

    def __init__(
        self,
        io: bool = True,
        max_multiplicity: int = 12,
        mass: bool = True,
        decimals: int = 3,
        composition: bool = True,
        composition_poset_before_io: bool = True,
    ) -> None:
        """Initialize the instance.

        :param io: Value for ``io``.
        :type io: bool
        :param max_multiplicity: Value for ``max_multiplicity``.
        :type max_multiplicity: int
        :param mass: Value for ``mass``.
        :type mass: bool
        :param decimals: Value for ``decimals``.
        :type decimals: int
        :param composition: Value for ``composition``.
        :type composition: bool
        :param composition_poset_before_io: Value for ``composition_poset_before_io``.
        :type composition_poset_before_io: bool
        :return: Result of the operation.
        :rtype: None
        """
        self.io = bool(io)

        self.max_multiplicity = int(max_multiplicity)
        self.mass = bool(mass)
        self.mass_scale = int(10 ** int(decimals))
        self.composition = bool(composition)
        self.composition_poset_before_io = bool(composition_poset_before_io)

        self.io_group_pruner = IOGroupPruner()

        self.last_traces: List[PruningTrace] = []
        self.last_stats: Dict[str, int] = {}
        self._composition_poset_key: Optional[Tuple[Any, ...]] = None
        self._composition_poset: Optional[CompositionPoset] = None
        self._composition_pruner: Optional[CompositionPosetPruner] = None

    @staticmethod
    def _reaction_letters(reaction: Any) -> Set[str]:
        """Perform the internal reaction letters operation.

        :param reaction: Value for ``reaction``.
        :type reaction: Any
        :return: Result of the operation.
        :rtype: Set[str]
        """
        return {str(term.letter) for term in (*reaction.lhs, *reaction.rhs)}

    @staticmethod
    def _io_group_letters(group: Any) -> Tuple[str, ...]:
        """Perform the internal io group letters operation.

        :param group: Value for ``group``.
        :type group: Any
        :return: Result of the operation.
        :rtype: Tuple[str, ...]
        """
        return tuple(
            str(letter)
            for _, members in getattr(group, "levels", ())
            for letter in members
        )

    @staticmethod
    def _snapshot(
        working: Mapping[str, List[str]],
        letters: Iterable[str],
    ) -> Dict[str, List[str]]:
        """Perform the internal snapshot operation.

        :param working: Value for ``working``.
        :type working: Mapping[str, List[str]]
        :param letters: Value for ``letters``.
        :type letters: Iterable[str]
        :return: Result of the operation.
        :rtype: Dict[str, List[str]]
        """
        return {str(letter): list(working.get(str(letter), [])) for letter in letters}

    @staticmethod
    def _changed_size(
        before: Mapping[str, List[str]],
        after: Mapping[str, List[str]],
    ) -> bool:
        """Perform the internal changed size operation.

        :param before: Value for ``before``.
        :type before: Mapping[str, List[str]]
        :param after: Value for ``after``.
        :type after: Mapping[str, List[str]]
        :return: Result of the operation.
        :rtype: bool
        """
        return any(
            len(after.get(letter, [])) != len(old_values)
            for letter, old_values in before.items()
        )

    @staticmethod
    def _build_formula_cache(
        candidate_formula: Mapping[str, Any],
        element_order: List[str],
        unknown_token: str = "__UNKNOWN__",
    ) -> Tuple[Dict[str, Dict[str, int]], Dict[str, Tuple[int, ...]]]:
        """Perform the internal build formula cache operation.

        :param candidate_formula: Value for ``candidate_formula``.
        :type candidate_formula: Mapping[str, Any]
        :param element_order: Value for ``element_order``.
        :type element_order: List[str]
        :param unknown_token: Value for ``unknown_token``.
        :type unknown_token: str
        :return: Result of the operation.
        :rtype: Tuple[Dict[str, Dict[str, int]], Dict[str, Tuple[int, ...]]]
        """
        unknown = str(unknown_token)

        formula_counts: Dict[str, Dict[str, int]] = {}
        formula_key: Dict[str, Tuple[int, ...]] = {}

        for cid, formula in candidate_formula.items():
            scid = str(cid)

            if scid == unknown:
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
        """Perform the internal build letter index operation.

        :param working: Value for ``working``.
        :type working: Mapping[str, List[str]]
        :param formula_key: Value for ``formula_key``.
        :type formula_key: Mapping[str, Tuple[int, ...]]
        :param unknown_token: Value for ``unknown_token``.
        :type unknown_token: str
        :return: Result of the operation.
        :rtype: Dict[str, Dict[Tuple[int, ...], Set[str]]]
        """
        unknown = str(unknown_token)
        letter_index: Dict[str, Dict[Tuple[int, ...], Set[str]]] = {}

        for letter, cids in working.items():
            mapping: Dict[Tuple[int, ...], Set[str]] = defaultdict(set)

            for cid in cids:
                scid = str(cid)

                if scid == unknown:
                    continue

                key = formula_key.get(scid)

                if key is not None:
                    mapping[key].add(scid)

            letter_index[str(letter)] = mapping

        return letter_index

    @staticmethod
    def _refresh_letter_index(
        letter: str,
        working: Mapping[str, List[str]],
        formula_key: Mapping[str, Tuple[int, ...]],
        letter_index: Dict[str, Dict[Tuple[int, ...], Set[str]]],
        unknown_token: str = "__UNKNOWN__",
    ) -> None:
        """Perform the internal refresh letter index operation.

        :param letter: Value for ``letter``.
        :type letter: str
        :param working: Value for ``working``.
        :type working: Mapping[str, List[str]]
        :param formula_key: Value for ``formula_key``.
        :type formula_key: Mapping[str, Tuple[int, ...]]
        :param letter_index: Value for ``letter_index``.
        :type letter_index: Dict[str, Dict[Tuple[int, ...], Set[str]]]
        :param unknown_token: Value for ``unknown_token``.
        :type unknown_token: str
        :return: Result of the operation.
        :rtype: None
        """
        unknown = str(unknown_token)
        sletter = str(letter)
        mapping: Dict[Tuple[int, ...], Set[str]] = defaultdict(set)

        for cid in working.get(sletter, []):
            scid = str(cid)

            if scid == unknown:
                continue

            key = formula_key.get(scid)

            if key is not None:
                mapping[key].add(scid)

        letter_index[sletter] = mapping

    def _get_conservation_law(self, problem: Any) -> Any:
        """Perform the internal get conservation law operation.

        :param problem: Value for ``problem``.
        :type problem: Any
        :return: Result of the operation.
        :rtype: Any
        """
        law = getattr(problem, "conservation_law", None)

        if law is not None:
            return law

        try:
            law = ConservationLawFinder.from_problem(
                problem,
                max_multiplicity=self.max_multiplicity,
            )
        except TypeError:
            law = ConservationLawFinder.from_problem(
                problem,
                max_level=self.max_multiplicity,
            )

        try:
            setattr(problem, "conservation_law", law)
        except Exception:
            logger.debug(
                "Could not cache conservation law on problem",
                exc_info=True,
            )

        return law

    @staticmethod
    def _build_io_group_index(
        io_groups: Tuple[Any, ...],
    ) -> Tuple[
        Dict[int, Tuple[str, ...]],
        Dict[str, List[int]],
    ]:
        """Perform the internal build io group index operation.

        :param io_groups: Value for ``io_groups``.
        :type io_groups: Tuple[Any, ...]
        :return: Result of the operation.
        :rtype: Tuple[Dict[int, Tuple[str, ...]], Dict[str, List[int]]]
        """
        group_letters: Dict[int, Tuple[str, ...]] = {}
        groups_by_letter: Dict[str, List[int]] = defaultdict(list)

        for group_idx, group in enumerate(io_groups):
            letters = tuple(
                str(letter)
                for _, members in getattr(group, "levels", ())
                for letter in members
            )

            group_letters[group_idx] = letters

            for letter in letters:
                groups_by_letter[letter].append(group_idx)

        return group_letters, groups_by_letter

    def iterative_prune(  # noqa: C901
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
        """Perform the iterative prune operation.

        :param problem: Value for ``problem``.
        :type problem: Any
        :param domains: Value for ``domains``.
        :type domains: Optional[Dict[str, List[str]]]
        :param assigned: Value for ``assigned``.
        :type assigned: Optional[Mapping[str, str]]
        :param max_iters: Value for ``max_iters``.
        :type max_iters: int
        :param traces: Value for ``traces``.
        :type traces: bool
        :param depth: Value for ``depth``.
        :type depth: Optional[int]
        :param trace_preview_limit: Value for ``trace_preview_limit``.
        :type trace_preview_limit: int
        :param affected_letters: Value for ``affected_letters``.
        :type affected_letters: Optional[Iterable[str]]
        :param affected_only: Value for ``affected_only``.
        :type affected_only: bool
        :return: Result of the operation.
        :rtype: Dict[str, List[str]]
        """
        self.last_traces = []

        stats: Dict[str, int] = {
            "pruning_rounds": 0,
            "changed_rounds": 0,
            "reaction_visits": 0,
            "io_group_visits": 0,
            "io_groups": 0,
            "composition_poset_visits": 0,
            "composition_poset_reductions": 0,
        }

        unknown_token = str(getattr(problem, "unknown_token", "__UNKNOWN__"))
        allow_unknown = bool(getattr(problem, "allow_unknown", False))

        if domains is None:
            dom: Domain = problem.domain()
        else:
            dom = problem.domain_from_mapping(domains)

        assigned_full: Dict[str, str] = {
            str(letter): str(value) for letter, value in dict(assigned or {}).items()
        }

        assigned_known: Dict[str, str] = {
            letter: value
            for letter, value in assigned_full.items()
            if value != unknown_token
        }

        for letter, value in assigned_full.items():
            dom.set_candidates(str(letter), [value])

        if allow_unknown:
            for letter in problem.letters:
                sletter = str(letter)

                if sletter not in assigned_full:
                    dom.add_candidates(sletter, [unknown_token])

        working: Dict[str, List[str]] = dom.as_dict()
        candidate_formula = problem.fpool

        elem_set: Set[str] = set()

        for cid, formula in candidate_formula.items():
            if str(cid) == unknown_token:
                continue

            elem_set |= set(element_counts(formula).keys())

        element_order = sorted(elem_set)

        formula_counts, formula_key = self._build_formula_cache(
            candidate_formula,
            element_order,
            unknown_token=unknown_token,
        )

        composition_pruner: Optional[CompositionPosetPruner] = None

        if self.composition:
            poset_key: Tuple[Any, ...] = (
                tuple(element_order),
                tuple(sorted((cid, formula_key[cid]) for cid in formula_key)),
            )
            if self._composition_poset_key != poset_key:
                self._composition_poset = CompositionPoset.build(
                    formula_counts,
                    element_order,
                )
                self._composition_poset_key = poset_key
                self._composition_pruner = CompositionPosetPruner(
                    self._composition_poset,
                    unknown_token=unknown_token,
                )

            if self._composition_poset is not None and (
                self._composition_pruner is None
                or self._composition_pruner.unknown_token != unknown_token
            ):
                self._composition_pruner = CompositionPosetPruner(
                    self._composition_poset,
                    unknown_token=unknown_token,
                )

            composition_pruner = self._composition_pruner

        conservation_law = self._get_conservation_law(problem)
        io_groups = tuple(getattr(conservation_law, "io_groups", ()))
        group_letters, groups_by_letter = self._build_io_group_index(io_groups)
        stats["io_groups"] = len(io_groups)

        reactions = tuple(problem.reactions)
        reaction_letters = tuple(self._reaction_letters(rx) for rx in reactions)

        candidate_mass: Dict[str, Optional[int]] = {}
        propagator: Optional[MassConstraintPropagator] = None

        if self.mass:
            candidate_mass = compute_candidate_masses(
                candidate_formula,
                mass_scale=self.mass_scale,
                unknown_token=unknown_token,
            )

            propagator = MassConstraintPropagator(
                mass_scale=self.mass_scale,
                unknown_token=unknown_token,
            )

        if affected_only and affected_letters is not None:
            frontier: Optional[Set[str]] = {str(letter) for letter in affected_letters}
        elif affected_only and assigned_full:
            frontier = set(assigned_full)
        else:
            frontier = None

        changed = True
        iteration = 0

        while changed and iteration < max_iters:
            if frontier is not None and not frontier:
                break

            iteration += 1
            stats["pruning_rounds"] += 1

            changed = False
            next_frontier: Set[str] = set()

            dom = problem.domain_from_mapping(working)

            for letter, value in assigned_full.items():
                dom.set_candidates(str(letter), [value])

            if allow_unknown:
                for letter in problem.letters:
                    sletter = str(letter)

                    if sletter not in assigned_full:
                        dom.add_candidates(sletter, [unknown_token])

            working = dom.as_dict()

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
                if self.mass
                else {}
            )

            visited_io_groups: Set[int] = set()

            def _apply_update(
                letter: str,
                new_list: List[str],
                *,
                refresh_letter_index: bool = True,
                refresh_mass_index: bool = True,
            ) -> bool:
                """Perform the internal apply update operation.

                :param letter: Value for ``letter``.
                :type letter: str
                :param new_list: Value for ``new_list``.
                :type new_list: List[str]
                :param refresh_letter_index: Value for ``refresh_letter_index``.
                :type refresh_letter_index: bool
                :param refresh_mass_index: Value for ``refresh_mass_index``.
                :type refresh_mass_index: bool
                :return: Result of the operation.
                :rtype: bool
                """
                nonlocal changed

                sletter = str(letter)

                if sletter in assigned_full:
                    return False

                old_list = working.get(sletter, [])
                clean_new = [str(cid) for cid in new_list]

                if len(clean_new) >= len(old_list):
                    return False

                dom.set_candidates(sletter, clean_new)
                working[sletter] = dom.as_dict()[sletter]

                if refresh_mass_index and self.mass:
                    mass_index[sletter] = build_mass_index_for_letter(
                        working.get(sletter, []),
                        candidate_mass,
                        unknown_token=unknown_token,
                    )

                if refresh_letter_index:
                    self._refresh_letter_index(
                        sletter,
                        working,
                        formula_key,
                        letter_index,
                        unknown_token=unknown_token,
                    )

                changed = True
                next_frontier.add(sletter)

                return True

            def _trace(
                *,
                event: str,
                reaction: Any,
                before: Mapping[str, List[str]],
                after: Mapping[str, List[str]],
                reason: str,
                meta: Optional[Mapping[str, Any]] = None,
                result: Optional[bool] = None,
            ) -> None:
                """Perform the internal trace operation.

                :param event: Value for ``event``.
                :type event: str
                :param reaction: Value for ``reaction``.
                :type reaction: Any
                :param before: Value for ``before``.
                :type before: Mapping[str, List[str]]
                :param after: Value for ``after``.
                :type after: Mapping[str, List[str]]
                :param reason: Value for ``reason``.
                :type reason: str
                :param meta: Value for ``meta``.
                :type meta: Optional[Mapping[str, Any]]
                :param result: Value for ``result``.
                :type result: Optional[bool]
                :return: Result of the operation.
                :rtype: None
                """
                if not traces:
                    return

                if result is None and not self._changed_size(before, after):
                    return

                self.last_traces.append(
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

            def _apply_composition_poset(
                reaction: Any,
                letters_in_reaction: Set[str],
            ) -> bool:
                """Apply one composition-poset pass and report contradiction."""
                if composition_pruner is None:
                    return False

                before = self._snapshot(working, letters_in_reaction)
                updates, contradiction = composition_pruner.prune(
                    reaction,
                    working=working,
                    assigned=assigned_known,
                )
                stats["composition_poset_visits"] += 1

                for letter, new_values in updates.items():
                    if _apply_update(
                        str(letter),
                        new_values,
                        refresh_letter_index=True,
                        refresh_mass_index=True,
                    ):
                        stats["composition_poset_reductions"] += 1

                after = self._snapshot(working, letters_in_reaction)

                if contradiction:
                    for letter in letters_in_reaction:
                        if str(letter) not in assigned_full:
                            _apply_update(
                                str(letter),
                                [],
                                refresh_letter_index=True,
                                refresh_mass_index=True,
                            )

                    after = self._snapshot(working, letters_in_reaction)
                    _trace(
                        event="composition_poset_contradiction",
                        reaction=reaction,
                        before=before,
                        after=after,
                        reason="composition-subset DAG contradiction",
                        result=False,
                    )
                    return True

                _trace(
                    event="composition_poset",
                    reaction=reaction,
                    before=before,
                    after=after,
                    reason="composition-subset DAG pruning",
                )
                return False

            round_stopped = False

            # ------------------------------------------------------------
            # One integrated reaction loop:
            # mass -> IOGroup isomer/oligomer propagation
            # ------------------------------------------------------------
            for rx_idx, rx in enumerate(reactions):
                letters_in_rx = reaction_letters[rx_idx]

                if frontier is not None and not (letters_in_rx & frontier):
                    continue

                stats["reaction_visits"] += 1

                # --------------------------------------------------------
                # 1. Mass pruning
                # --------------------------------------------------------
                if self.mass and propagator is not None:
                    before = self._snapshot(working, letters_in_rx)

                    updates, contradiction = propagator.prune(
                        rx,
                        domains=working,
                        assigned=assigned_known,
                        candidate_mass=candidate_mass,
                        mass_index=mass_index,
                    )

                    if contradiction:
                        targets = tuple(str(letter) for letter in updates) or tuple(
                            sorted(letters_in_rx)
                        )

                        for letter in targets:
                            _apply_update(
                                letter,
                                [],
                                refresh_letter_index=True,
                                refresh_mass_index=True,
                            )

                        after = self._snapshot(working, letters_in_rx)

                        _trace(
                            event="mass_contradiction",
                            reaction=rx,
                            before=before,
                            after=after,
                            reason="mass propagation contradiction",
                            result=False,
                        )

                        round_stopped = True
                        break

                    for letter, new_values in updates.items():
                        _apply_update(
                            str(letter),
                            new_values,
                            refresh_letter_index=True,
                            refresh_mass_index=True,
                        )

                    after = self._snapshot(working, letters_in_rx)

                    _trace(
                        event="mass",
                        reaction=rx,
                        before=before,
                        after=after,
                        reason="mass propagation pruning",
                    )

                # --------------------------------------------------------
                # 2. Composition-subset DAG pruning (paper Update rules)
                # --------------------------------------------------------
                if self.composition_poset_before_io and _apply_composition_poset(
                    rx,
                    letters_in_rx,
                ):
                    round_stopped = True
                    break

                # --------------------------------------------------------
                # 3. IOGroup pruning
                #
                # IOGroupPruner refreshes letter_index internally.
                # Therefore, after applying its returned updates to working,
                # skip letter_index refresh here to avoid duplicate work.
                # --------------------------------------------------------
                if self.io:
                    candidate_group_ids: Set[int] = set()

                    for letter in letters_in_rx:
                        candidate_group_ids.update(groups_by_letter.get(letter, ()))

                    for group_idx in sorted(candidate_group_ids):
                        if group_idx in visited_io_groups:
                            continue

                        group = io_groups[group_idx]
                        letters_in_group = group_letters.get(group_idx, ())

                        if not letters_in_group:
                            continue

                        visited_io_groups.add(group_idx)

                        before = self._snapshot(working, letters_in_group)

                        updates = self.io_group_pruner.prune(
                            group,
                            working=working,
                            formula_counts=formula_counts,
                            formula_key=formula_key,
                            letter_index=letter_index,
                            element_order=element_order,
                            unknown_token=unknown_token,
                        )

                        for letter, new_values in updates.items():
                            _apply_update(
                                str(letter),
                                new_values,
                                refresh_letter_index=False,
                                refresh_mass_index=True,
                            )

                        stats["io_group_visits"] += 1
                        after = self._snapshot(working, letters_in_group)

                        _trace(
                            event="io_group",
                            reaction=rx,
                            before=before,
                            after=after,
                            reason=(
                                "IOGroup pruning: same-level isomer first, "
                                "then cross-level oligomer"
                            ),
                            meta={
                                "group_index": group_idx,
                                "levels": [
                                    (int(level), [str(x) for x in members])
                                    for level, members in getattr(group, "levels", ())
                                ],
                            },
                        )

                if not self.composition_poset_before_io and _apply_composition_poset(
                    rx,
                    letters_in_rx,
                ):
                    round_stopped = True
                    break

            # ------------------------------------------------------------
            # Restore invariants for return / next round.
            # No index refresh is needed here because indexes are rebuilt at
            # the start of the next pruning round.
            # ------------------------------------------------------------
            for letter, value in assigned_full.items():
                dom.set_candidates(str(letter), [value])

            if allow_unknown:
                for letter in problem.letters:
                    sletter = str(letter)

                    if sletter not in assigned_full:
                        dom.add_candidates(sletter, [unknown_token])

            working = dom.as_dict()

            if changed:
                stats["changed_rounds"] += 1

            if round_stopped:
                frontier = next_frontier if frontier is not None else None
                continue

            if frontier is not None:
                frontier = next_frontier

        self.last_stats = stats
        return working
