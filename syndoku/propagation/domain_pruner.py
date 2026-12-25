"""Coordinate fixed-point propagation across candidate domains."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from ..chem.conservation_law import ConservationLaw, ConservationLawFinder, IOGroup
from ..chem.formula import HillFormula
from ..chem.reaction import Reaction
from ..chem.utils import counts_to_key, element_counts

from ..models.domain import Domain
from ..models.problem_view import ProblemView
from .composition_poset import CompositionPoset, CompositionPosetPruner
from .formula_pruning import IOGroupPruner
from .mass_index import (
    build_mass_index,
    build_mass_index_for_entity_label,
    compute_candidate_masses,
)
from .mass_pruning import MassConstraintPropagator
from ..utils.trace import PruningTrace


logger = logging.getLogger(__name__)


class DomainPruner:
    """
    Coordinate candidate-domain propagation for a reaction network.

    Apply the enabled pruning rules repeatedly until the domains stabilize or
    the iteration limit is reached. A pass can cover the entire network or
    start with the entities whose domains changed. Assigned candidates remain
    fixed throughout propagation.

    :param io: Prune candidates using isomer and oligomer groups.
    :param max_multiplicity: Maximum formula multiplier used to derive those groups.
    :param mass: Prune candidates using stoichiometric mass constraints.
    :param decimals: Decimal precision used to scale candidate masses.
    :param composition: Enable componentwise composition pruning.
    :param composition_before_io: Run composition pruning before IO-group
        pruning. Set to ``False`` to run composition pruning afterward.
    :param conservation_law: Previously computed conservation law to reuse, if available.
    :param unknown_token: Candidate ID reserved for an unknown assignment.
    """

    def __init__(
        self,
        io: bool = True,
        max_multiplicity: int = 12,
        mass: bool = True,
        decimals: int = 3,
        composition: bool = True,
        composition_before_io: bool = True,
        conservation_law: ConservationLaw | None = None,
        unknown_token: str = "__UNKNOWN__",
    ) -> None:
        self.io = bool(io)

        self.max_multiplicity = int(max_multiplicity)
        self.mass = bool(mass)
        self.mass_scale = int(10 ** int(decimals))
        self.composition = bool(composition)
        self.composition_before_io = bool(composition_before_io)
        self.conservation_law = conservation_law
        self.unknown_token = str(unknown_token)

        self.io_group_pruner = IOGroupPruner()

        self.last_traces: List[PruningTrace] = []
        self.last_stats: Dict[str, int] = {}
        self._composition_poset_key: Optional[Tuple[Any, ...]] = None
        self._composition_poset: Optional[CompositionPoset] = None
        self._composition_pruner: Optional[CompositionPosetPruner] = None

    @staticmethod
    def _reaction_entity_labels(reaction: Reaction) -> Set[str]:
        return {str(term.entity_label) for term in (*reaction.lhs, *reaction.rhs)}

    @staticmethod
    def _io_group_entity_labels(group: IOGroup) -> Tuple[str, ...]:
        return tuple(
            str(entity_label)
            for _, members in getattr(group, "levels", ())
            for entity_label in members
        )

    @staticmethod
    def _snapshot(
        working: Mapping[str, List[str]],
        entity_labels: Iterable[str],
    ) -> Dict[str, List[str]]:
        return {str(label): list(working.get(str(label), [])) for label in entity_labels}

    @staticmethod
    def _changed_size(
        before: Mapping[str, List[str]],
        after: Mapping[str, List[str]],
    ) -> bool:
        return any(
            len(after.get(entity_label, [])) != len(old_values)
            for entity_label, old_values in before.items()
        )

    @staticmethod
    def _build_formula_cache(
        candidate_formula: Mapping[str, HillFormula],
        element_order: List[str],
        unknown_token: str = "__UNKNOWN__",
    ) -> Tuple[Dict[str, Dict[str, int]], Dict[str, Tuple[int, ...]]]:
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
    def _build_entity_label_index(
        working: Mapping[str, List[str]],
        formula_key: Mapping[str, Tuple[int, ...]],
        unknown_token: str = "__UNKNOWN__",
    ) -> Dict[str, Dict[Tuple[int, ...], Set[str]]]:
        unknown = str(unknown_token)
        entity_label_index: Dict[str, Dict[Tuple[int, ...], Set[str]]] = {}

        for entity_label, cids in working.items():
            mapping: Dict[Tuple[int, ...], Set[str]] = defaultdict(set)

            for cid in cids:
                scid = str(cid)

                if scid == unknown:
                    continue

                key = formula_key.get(scid)

                if key is not None:
                    mapping[key].add(scid)

            entity_label_index[str(entity_label)] = mapping

        return entity_label_index

    @staticmethod
    def _refresh_entity_label_index(
        entity_label: str,
        working: Mapping[str, List[str]],
        formula_key: Mapping[str, Tuple[int, ...]],
        entity_label_index: Dict[str, Dict[Tuple[int, ...], Set[str]]],
        unknown_token: str = "__UNKNOWN__",
    ) -> None:
        unknown = str(unknown_token)
        normalized_entity_label = str(entity_label)
        mapping: Dict[Tuple[int, ...], Set[str]] = defaultdict(set)

        for cid in working.get(normalized_entity_label, []):
            scid = str(cid)

            if scid == unknown:
                continue

            key = formula_key.get(scid)

            if key is not None:
                mapping[key].add(scid)

        entity_label_index[normalized_entity_label] = mapping

    def _get_conservation_law(self, problem: ProblemView) -> ConservationLaw:
        law = self.conservation_law

        if law is not None:
            return law

        law = ConservationLawFinder.from_problem(
            problem, max_level=self.max_multiplicity
        )

        self.conservation_law = law
        return law

    @staticmethod
    def _build_io_group_index(
        io_groups: Tuple[IOGroup, ...],
    ) -> Tuple[
        Dict[int, Tuple[str, ...]],
        Dict[str, List[int]],
    ]:
        group_entity_labels: Dict[int, Tuple[str, ...]] = {}
        groups_by_entity_label: Dict[str, List[int]] = defaultdict(list)

        for group_idx, group in enumerate(io_groups):
            entity_labels = tuple(
                str(entity_label)
                for _, members in getattr(group, "levels", ())
                for entity_label in members
            )

            group_entity_labels[group_idx] = entity_labels

            for entity_label in entity_labels:
                groups_by_entity_label[entity_label].append(group_idx)

        return group_entity_labels, groups_by_entity_label

    def iterative_prune(  # noqa: C901
        self,
        problem: ProblemView,
        domains: Mapping[str, Iterable[str]] | None = None,
        assigned: Optional[Mapping[str, str]] = None,
        max_iters: int = 5,
        *,
        traces: bool = False,
        depth: Optional[int] = None,
        trace_preview_limit: int = 10,
        affected_entity_labels: Optional[Iterable[str]] = None,
        affected_only: bool = True,
    ) -> Dict[str, List[str]]:
        """
        Propagate candidate-domain reductions until convergence or the iteration limit.

        :param problem: Problem supplying the reaction network and candidate library.
        :param domains: Current candidate IDs by entity label. Defaults to the
            problem's full candidate set for each entity.
        :param assigned: Current assignment of candidate IDs to abstract entity labels.
        :param max_iters: Maximum number of propagation rounds.
        :param traces: Whether to record trace events.
        :param depth: Current search depth for trace events.
        :param trace_preview_limit: Maximum number of removed candidates to show per entity label.
        :param affected_entity_labels: Entity labels whose domain changes can trigger reaction
            propagation.
        :param affected_only: Whether to propagate only reactions touching the affected
            entity labels.
        :return: Propagated candidate domains keyed by entities.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import ProblemBuilder
            >>> from syndoku.propagation.domain_pruner import DomainPruner
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"], molecular_formulas=["H2", "H4"]
            ... )
            >>> DomainPruner(decimals=5).iterative_prune(problem)
            {'A': ['H2'], 'B': ['H4']}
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

        unknown_token = self.unknown_token

        if domains is None:
            dom = Domain.initial(problem)
        else:
            dom = Domain.from_mapping(domains)

        assigned_full: Dict[str, str] = {
            str(entity_label): str(value) for entity_label, value in dict(assigned or {}).items()
        }

        assigned_known: Dict[str, str] = {
            entity_label: value
            for entity_label, value in assigned_full.items()
            if value != unknown_token
        }

        for entity_label, value in assigned_full.items():
            dom.set_candidates(str(entity_label), [value])

        working: Dict[str, List[str]] = dom.as_dict()
        candidate_formula = problem.molecules.formulas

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
        group_entity_labels, groups_by_entity_label = self._build_io_group_index(io_groups)
        stats["io_groups"] = len(io_groups)

        reactions = tuple(problem.network)
        reaction_entity_labels = tuple(self._reaction_entity_labels(rx) for rx in reactions)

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

        if affected_only and affected_entity_labels is not None:
            frontier: Optional[Set[str]] = {str(label) for label in affected_entity_labels}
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

            dom = Domain.from_mapping(working)

            for entity_label, value in assigned_full.items():
                dom.set_candidates(str(entity_label), [value])

            working = dom.as_dict()

            entity_label_index = self._build_entity_label_index(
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
                entity_label: str,
                new_list: List[str],
                *,
                refresh_entity_label_index: bool = True,
                refresh_mass_index: bool = True,
            ) -> bool:
                nonlocal changed

                normalized_entity_label = str(entity_label)

                if normalized_entity_label in assigned_full:
                    return False

                old_list = working.get(normalized_entity_label, [])
                clean_new = [str(cid) for cid in new_list]

                if len(clean_new) >= len(old_list):
                    return False

                dom.set_candidates(normalized_entity_label, clean_new)
                working[normalized_entity_label] = dom.as_dict()[normalized_entity_label]

                if refresh_mass_index and self.mass:
                    mass_index[normalized_entity_label] = build_mass_index_for_entity_label(
                        working.get(normalized_entity_label, []),
                        candidate_mass,
                        unknown_token=unknown_token,
                    )

                if refresh_entity_label_index:
                    self._refresh_entity_label_index(
                        normalized_entity_label,
                        working,
                        formula_key,
                        entity_label_index,
                        unknown_token=unknown_token,
                    )

                changed = True
                next_frontier.add(normalized_entity_label)

                return True

            def _trace(
                *,
                event: str,
                reaction: Reaction,
                before: Mapping[str, List[str]],
                after: Mapping[str, List[str]],
                reason: str,
                meta: Optional[Mapping[str, Any]] = None,
                result: Optional[bool] = None,
            ) -> None:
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
                reaction: Reaction,
                entity_labels_in_reaction: Set[str],
            ) -> bool:
                """Apply one composition-poset pass and report contradiction."""
                if composition_pruner is None:
                    return False

                before = self._snapshot(working, entity_labels_in_reaction)
                updates, contradiction = composition_pruner.prune(
                    reaction,
                    working=working,
                    assigned=assigned_known,
                )
                stats["composition_poset_visits"] += 1

                for entity_label, new_values in updates.items():
                    if _apply_update(
                        str(entity_label),
                        new_values,
                        refresh_entity_label_index=True,
                        refresh_mass_index=True,
                    ):
                        stats["composition_poset_reductions"] += 1

                after = self._snapshot(working, entity_labels_in_reaction)

                if contradiction:
                    for entity_label in entity_labels_in_reaction:
                        if str(entity_label) not in assigned_full:
                            _apply_update(
                                str(entity_label),
                                [],
                                refresh_entity_label_index=True,
                                refresh_mass_index=True,
                            )

                    after = self._snapshot(working, entity_labels_in_reaction)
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

            # One integrated reaction loop:
            # mass -> IOGroup isomer/oligomer propagation
            for rx_idx, rx in enumerate(reactions):
                entity_labels_in_rx = reaction_entity_labels[rx_idx]

                if frontier is not None and not (entity_labels_in_rx & frontier):
                    continue

                stats["reaction_visits"] += 1

                # 1. Mass pruning
                if self.mass and propagator is not None:
                    before = self._snapshot(working, entity_labels_in_rx)

                    updates, contradiction = propagator.prune(
                        rx,
                        domains=working,
                        assigned=assigned_known,
                        candidate_mass=candidate_mass,
                        mass_index=mass_index,
                    )

                    if contradiction:
                        targets = tuple(str(entity_label) for entity_label in updates) or tuple(
                            sorted(entity_labels_in_rx)
                        )

                        for entity_label in targets:
                            _apply_update(
                                entity_label,
                                [],
                                refresh_entity_label_index=True,
                                refresh_mass_index=True,
                            )

                        after = self._snapshot(working, entity_labels_in_rx)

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

                    for entity_label, new_values in updates.items():
                        _apply_update(
                            str(entity_label),
                            new_values,
                            refresh_entity_label_index=True,
                            refresh_mass_index=True,
                        )

                    after = self._snapshot(working, entity_labels_in_rx)

                    _trace(
                        event="mass",
                        reaction=rx,
                        before=before,
                        after=after,
                        reason="mass propagation pruning",
                    )

                # 2. Composition-subset DAG pruning (paper Update rules)
                if self.composition_before_io and _apply_composition_poset(
                    rx,
                    entity_labels_in_rx,
                ):
                    round_stopped = True
                    break

                # 3. IOGroup pruning
                #
                # IOGroupPruner refreshes entity_label_index internally.
                # Therefore, after applying its returned updates to working,
                # skip entity_label_index refresh here to avoid duplicate work.
                if self.io:
                    candidate_group_ids: Set[int] = set()

                    for entity_label in entity_labels_in_rx:
                        candidate_group_ids.update(groups_by_entity_label.get(entity_label, ()))

                    for group_idx in sorted(candidate_group_ids):
                        if group_idx in visited_io_groups:
                            continue

                        group = io_groups[group_idx]
                        entity_labels_in_group = group_entity_labels.get(group_idx, ())

                        if not entity_labels_in_group:
                            continue

                        visited_io_groups.add(group_idx)

                        before = self._snapshot(working, entity_labels_in_group)

                        updates = self.io_group_pruner.prune(
                            group,
                            working=working,
                            formula_counts=formula_counts,
                            formula_key=formula_key,
                            entity_label_index=entity_label_index,
                            element_order=element_order,
                            unknown_token=unknown_token,
                        )

                        for entity_label, new_values in updates.items():
                            _apply_update(
                                str(entity_label),
                                new_values,
                                refresh_entity_label_index=False,
                                refresh_mass_index=True,
                            )

                        stats["io_group_visits"] += 1
                        after = self._snapshot(working, entity_labels_in_group)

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

                if not self.composition_before_io and _apply_composition_poset(
                    rx,
                    entity_labels_in_rx,
                ):
                    round_stopped = True
                    break

            # Restore invariants for return / next round.
            # No index refresh is needed here because indexes are rebuilt at
            # the start of the next pruning round.
            for entity_label, value in assigned_full.items():
                dom.set_candidates(str(entity_label), [value])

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
