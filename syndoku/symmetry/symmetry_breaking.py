"""Coordinate symmetry-breaking strategies during search."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

from .base import Assignment, Candidate, Domains, EntityLabel, Orbit, _default_value_key
from .orbits import OrbitBucketModel
from .nogood import SBDSNoGoodStore
from .dominance import SBDDDominance
from ..utils.trace import PruningTrace


@dataclass
class SymmetryBreaking:
    """
    Composite symmetry-breaking facade for backtracking search.

    This class composes three symmetry utilities:

    - :class:`~.orbits.OrbitBucketModel` for orbit-invariant bucketing/logging
      and a shared :attr:`~.orbits.OrbitBucketModel.value_key`.
    - :class:`~.nogood.SBDSNoGoodStore` for SBDS (Symmetry Breaking During
      Search) via learned no-goods.
    - :class:`~.dominance.SBDDDominance` for SBDD (Symmetry Breaking by Dominance
      Detection) via visited canonical states.

    Additionally, it can enforce an optional *lex-leader / orbit-order* rule:

    For an orbit ``(L1 < L2 < ...)`` in canonical entity label order, enforce::

        value_key(val(L1)) < value_key(val(L2)) < ...

    If ``traces=True`` is passed to lifecycle methods, trace events are stored in
    :attr:`last_traces`.

    :param bucket: Orbit bucketing utilities.
    :param sbds: SBDS no-good store for learning/pruning symmetric failures.
    :param sbdd: SBDD dominance detector based on canonical visited states.
    :param enforce_orbit_order: Whether to enable the orbit-order rule.
    :param require_equal_init_domains: If ``True``, only enforce orbit-order on
        orbits whose entity labels had identical initial domains.
    :param _active_orbits: Orbits for which orbit-order is active.
    :param last_traces: Most recent collected pruning traces.
    """

    bucket: OrbitBucketModel
    sbds: SBDSNoGoodStore
    sbdd: SBDDDominance

    enforce_orbit_order: bool = True
    require_equal_init_domains: bool = True

    _active_orbits: Tuple[Orbit, ...] = field(default_factory=tuple)
    _active_by_entity_label: Dict[EntityLabel, Tuple[Orbit, ...]] = field(default_factory=dict)
    _symmetry_entity_labels: Set[EntityLabel] = field(default_factory=set)
    last_traces: List[PruningTrace] = field(default_factory=list)
    last_changed_entity_labels: Set[EntityLabel] = field(default_factory=set)

    @classmethod
    def from_orbits(
        cls,
        orbits: Iterable[Iterable[EntityLabel]],
        *,
        domains_at_init: Optional[Domains] = None,
        value_key: Callable[[Candidate], Tuple] = _default_value_key,
        enforce_orbit_order: bool = True,
        sbds_enabled: bool = True,
        sbdd_enabled: bool = True,
        sbds_max_permutations: int = 24,
        require_equal_init_domains: bool = True,
    ) -> "SymmetryBreaking":
        """
        Construct a :class:`~SymmetryBreaking` instance from raw orbit iterables.

        :param orbits: Iterable of orbits, each orbit an iterable of entity labels.
        :param domains_at_init: Domains snapshot used to validate orbit-order
            safety.
        :param value_key: Key function used for deterministic ordering of
            candidate values.
        :param enforce_orbit_order: Enable lex-leader orbit-order constraints.
        :param sbds_enabled: Enable SBDS learned no-goods.
        :param sbdd_enabled: Enable SBDD dominance pruning.
        :param sbds_max_permutations: Cap on permutations considered by SBDS.
        :param require_equal_init_domains: If ``True``, only enforce orbit-order
            for orbits whose initial domains match.
        :return: Configured symmetry-breaking instance.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.symmetry.symmetry_breaking import SymmetryBreaking
            >>> domains = {"A": ["H2", "H4"], "B": ["H2", "H4"]}
            >>> symmetry = SymmetryBreaking.from_orbits([("A", "B")], domains_at_init=domains)
            >>> symmetry.affects("A")
            True
        """
        orb_objs = tuple(Orbit.from_any(o) for o in orbits)

        bucket = OrbitBucketModel(orb_objs, value_key=value_key)
        sbds = SBDSNoGoodStore(
            orb_objs,
            enabled=sbds_enabled,
            max_permutations=sbds_max_permutations,
        )
        sbdd = SBDDDominance(
            orb_objs,
            value_key=value_key,
            enabled=sbdd_enabled,
        )

        inst = cls(
            bucket=bucket,
            sbds=sbds,
            sbdd=sbdd,
            enforce_orbit_order=enforce_orbit_order,
            require_equal_init_domains=require_equal_init_domains,
        )
        inst._active_orbits = inst._choose_active_orbits(domains_at_init)

        # A strict orbit-order constraint already selects one representative for
        # every permutation in a safe (equal-domain) orbit. Running SBDS and
        # SBDD on those same orbits is redundant and was a substantial cost on
        # large instances. Keep dynamic methods only for orbits not covered by
        # the lex leader.
        covered = {orbit.as_frozenset() for orbit in inst._active_orbits}
        dynamic_orbits = tuple(
            orbit for orbit in orb_objs if orbit.as_frozenset() not in covered
        )
        inst.sbds.orbits = dynamic_orbits
        inst.sbds.enabled = bool(sbds_enabled and dynamic_orbits)
        inst.sbdd.orbits = dynamic_orbits
        inst.sbdd.enabled = bool(sbdd_enabled and dynamic_orbits)
        inst._active_by_entity_label = {
            entity_label: tuple(
                orbit for orbit in inst._active_orbits if entity_label in orbit.entity_labels
            )
            for entity_label in {
                item for orbit in inst._active_orbits for item in orbit.entity_labels
            }
        }
        inst._symmetry_entity_labels = {
            entity_label
            for orbit in (*inst._active_orbits, *dynamic_orbits)
            for entity_label in orbit.entity_labels
        }
        return inst

    def affects(self, entity_label: Optional[EntityLabel]) -> bool:
        """
        Return whether assigning ``entity_label`` can activate symmetry work.

        :param entity_label: Abstract entity label.
        :return: Whether assigning ``entity_label`` can activate symmetry work.

        **Example**

        .. code-block:: python

            symmetry.affects("A")
        """
        return entity_label is None or entity_label in self._symmetry_entity_labels

    @staticmethod
    def _snapshot(
        domains: Domains,
        entity_labels: Iterable[EntityLabel],
    ) -> Dict[str, List[Candidate]]:
        """
        Build a domain snapshot for selected entity labels.

        :param domains: Current domains.
        :param entity_labels: Entity labels to include.
        :return: Snapshot mapping.
        """
        return {str(label): list(domains.get(label, [])) for label in entity_labels}

    @staticmethod
    def _assignment_to_str_dict(assigned: Assignment) -> Dict[str, str]:
        """
        Convert an assignment to ``dict[str, str]`` for trace output.

        :param assigned: Assignment mapping.
        :return: Stringified assignment.
        """
        return {str(k): str(v) for k, v in assigned.items()}

    @staticmethod
    def _orbit_to_tuple(orbit: Orbit) -> Tuple[str, ...]:
        """
        Convert an orbit to a trace-friendly tuple.

        :param orbit: Orbit object.
        :return: Tuple of orbit entity labels.
        """
        return tuple(str(entity_label) for entity_label in orbit.entity_labels)

    def _safe_bucket_key(self, assigned: Assignment) -> object:
        """
        Compute a serializable bucket key for trace metadata.

        :param assigned: Assignment mapping.
        :return: Bucket key or ``None`` if unavailable.
        """
        try:
            return [
                [list(orbit_entity_labels), list(values)]
                for orbit_entity_labels, values in self.bucket.bucket_key(assigned)
            ]
        except Exception:
            return None

    def _safe_canonical_key(self, assigned: Assignment) -> object:
        """
        Compute a serializable SBDD canonical key for trace metadata.

        :param assigned: Assignment mapping.
        :return: Canonical key or ``None`` if unavailable.
        """
        try:
            return [
                [str(entity_label), str(value)]
                for entity_label, value in self.sbdd.canonical_key(assigned)
            ]
        except Exception:
            return None

    def _choose_active_orbits(
        self,
        domains_at_init: Optional[Domains],
    ) -> Tuple[Orbit, ...]:
        """
        Select which orbits should participate in orbit-order constraints.

        :param domains_at_init: Optional initial domains snapshot.
        :return: Active orbits for orbit-order pruning.
        """
        if not self.enforce_orbit_order:
            return tuple()

        if not self.require_equal_init_domains:
            return tuple(self.bucket.orbits)

        if domains_at_init is None:
            return tuple(self.bucket.orbits)

        active: List[Orbit] = []
        for orb in self.bucket.orbits:
            sig0 = None
            ok = True

            for entity_label in orb.entity_labels:
                sig = frozenset(domains_at_init.get(entity_label, []))
                if sig0 is None:
                    sig0 = sig
                elif sig != sig0:
                    ok = False
                    break

            if ok:
                active.append(orb)

        return tuple(active)

    def _orbit_order_violation(
        self,
        assigned: Assignment,
        focus_entity_label: Optional[EntityLabel] = None,
    ) -> Optional[Tuple[Orbit, EntityLabel, EntityLabel]]:
        """
        Return the first orbit-order violation, if any.

        :param assigned: Partial or complete assignment mapping.
        :return: ``(orbit, left_entity_label, right_entity_label)`` if violated; otherwise
            ``None``.
        """
        if not self.enforce_orbit_order or not self._active_orbits:
            return None

        value_key = self.bucket.value_key

        orbits = (
            self._active_by_entity_label.get(focus_entity_label, ())
            if focus_entity_label is not None
            else self._active_orbits
        )
        for orb in orbits:
            for i in range(len(orb.entity_labels) - 1):
                left = orb.entity_labels[i]
                right = orb.entity_labels[i + 1]

                if left in assigned and right in assigned:
                    if not (value_key(assigned[left]) < value_key(assigned[right])):
                        return orb, left, right

        return None

    def _consistent_orbit_order(self, assigned: Assignment) -> bool:
        """
        Check local consistency of orbit-order constraints.

        :param assigned: Partial or complete assignment mapping.
        :return: ``True`` if all checked neighbor constraints are satisfied.
        """
        return self._orbit_order_violation(assigned) is None

    def forward_prune_orbit_order(  # noqa: C901
        self,
        domains: Domains,
        assigned: Assignment,
        *,
        traces: bool = False,
        depth: Optional[int] = None,
        focus_entity_label: Optional[EntityLabel] = None,
        trace_preview_limit: int = 10,
    ) -> Set[EntityLabel]:
        """
        Forward-prune domains using orbit-order implied bounds.

        Given strict orbit-order constraints, each unassigned entity label ``L`` in an
        orbit can often be restricted by:

        - a lower bound from the closest assigned entity label to its left
        - an upper bound from the closest assigned entity label to its right

        A candidate ``v`` remains feasible for ``L`` only if::

            value_key(v) > lower_bound
            value_key(v) < upper_bound

        If ``traces=True``, changed domains are recorded in
        :attr:`last_traces`.

        .. warning::
           This method mutates ``domains`` in-place.

        :param domains: Current mutable domains mapping.
        :param assigned: Current partial assignment mapping.
        :param traces: Whether to collect pruning trace events.
        :param depth: Optional search depth for trace events.
        :param focus_entity_label: Optional currently focused entity label.
        :param trace_preview_limit: Maximum number of removed candidates shown
            per entity label.
        :return: Entities whose candidate domains were reduced.

        **Example**

        .. code-block:: python

            symmetry.forward_prune_orbit_order(domains, {"A": "H2"})
        """
        if not self.enforce_orbit_order or not self._active_orbits:
            return set()

        value_key = self.bucket.value_key
        trace_enabled = bool(traces)

        changed_set: Set[EntityLabel] = set()
        orbits = (
            self._active_by_entity_label.get(focus_entity_label, ())
            if focus_entity_label is not None
            else self._active_orbits
        )

        for orb in orbits:
            before = self._snapshot(domains, orb.entity_labels) if trace_enabled else {}

            # left-to-right lower bounds
            last_lower = None
            lower: Dict[EntityLabel, Optional[Tuple]] = {}

            for entity_label in orb.entity_labels:
                lower[entity_label] = last_lower
                if entity_label in assigned:
                    last_lower = value_key(assigned[entity_label])

            # right-to-left upper bounds
            last_upper = None
            upper: Dict[EntityLabel, Optional[Tuple]] = {}

            for entity_label in reversed(orb.entity_labels):
                upper[entity_label] = last_upper
                if entity_label in assigned:
                    last_upper = value_key(assigned[entity_label])

            changed = False
            changed_entity_labels: List[str] = []

            for entity_label in orb.entity_labels:
                if entity_label in assigned:
                    continue

                lo = lower[entity_label]
                hi = upper[entity_label]

                old_values = domains.get(entity_label, [])
                kept: List[Candidate] = []

                for value in old_values:
                    key = value_key(value)
                    ok = True

                    if lo is not None:
                        ok = ok and (key > lo)

                    if hi is not None:
                        ok = ok and (key < hi)

                    if ok:
                        kept.append(value)

                if len(kept) < len(old_values):
                    domains[entity_label] = kept
                    changed = True
                    changed_entity_labels.append(str(entity_label))
                    changed_set.add(entity_label)

            if changed and trace_enabled:
                after = self._snapshot(domains, orb.entity_labels)
                self.last_traces.append(
                    PruningTrace.symmetry(
                        event="orbit_order_forward_prune",
                        rule="LEX_LEADER",
                        assignment=assigned,
                        before=before,
                        after=after,
                        depth=depth,
                        focus_entity_label=(
                            str(focus_entity_label) if focus_entity_label is not None else None
                        ),
                        orbit=self._orbit_to_tuple(orb),
                        result=True,
                        reason="orbit-order bounds removed infeasible candidates",
                        meta={
                            "changed_entity_labels": changed_entity_labels,
                            "changed_letters": changed_entity_labels,
                        },
                        preview_limit=trace_preview_limit,
                    )
                )

        return changed_set

    def pre_branch(
        self,
        domains: Domains,
        assigned: Assignment,
        *,
        focus_entity_label: Optional[EntityLabel] = None,
        traces: bool = False,
        depth: Optional[int] = None,
        trace_preview_limit: int = 10,
    ) -> bool:
        """
        Apply symmetry-breaking checks right before branching continues.

        The method applies, in order:

        - SBDS learned no-good pruning
        - orbit-order fast reject
        - orbit-order forward pruning
        - SBDD dominance pruning

        If ``traces=True``, events are stored in :attr:`last_traces`.

        .. warning::
           This method may mutate ``domains`` in-place via
           :meth:`~SymmetryBreaking.forward_prune_orbit_order`.

        :param domains: Current mutable domains mapping.
        :param assigned: Current partial assignment mapping.
        :param focus_entity_label: Optional focus entity label.
        :param traces: Whether to collect pruning trace events.
        :param depth: Optional search depth for trace events.
        :param trace_preview_limit: Maximum number of removed candidates shown
            per entity label.
        :return: ``True`` if the branch remains feasible; ``False`` to prune.

        **Example**

        .. code-block:: python

            symmetry.pre_branch(domains, {"A": "H2"})
        """
        trace_enabled = bool(traces)
        self.last_changed_entity_labels.clear()

        if trace_enabled:
            self.last_traces = []

        if not self.affects(focus_entity_label):
            return True

        # SBDS learned no-goods
        if self.sbds.violated(assigned, focus_entity_label=focus_entity_label):
            if trace_enabled:
                self.last_traces.append(
                    PruningTrace(
                        kind="symmetry",
                        event="sbds_prune",
                        depth=depth,
                        assignment=self._assignment_to_str_dict(assigned),
                        result=False,
                        reason="SBDS learned no-good violated",
                        rule="SBDS",
                        focus_entity_label=(
                            str(focus_entity_label) if focus_entity_label is not None else None
                        ),
                        meta={
                            "nogood_count": len(self.sbds.nogoods),
                            "bucket_key": self._safe_bucket_key(assigned),
                        },
                    )
                )
            return False

        # Orbit-order fast reject
        violation = self._orbit_order_violation(
            assigned,
            focus_entity_label=focus_entity_label,
        )
        if violation is not None:
            orb, left, right = violation

            if trace_enabled:
                self.last_traces.append(
                    PruningTrace(
                        kind="symmetry",
                        event="orbit_order_reject",
                        entity_labels=(str(left), str(right)),
                        depth=depth,
                        assignment=self._assignment_to_str_dict(assigned),
                        result=False,
                        reason=(
                            "orbit-order requires "
                            f"value_key({left}) < value_key({right})"
                        ),
                        rule="LEX_LEADER",
                        focus_entity_label=(
                            str(focus_entity_label) if focus_entity_label is not None else None
                        ),
                        orbit=self._orbit_to_tuple(orb),
                    )
                )
            return False

        self.last_changed_entity_labels.update(
            self.forward_prune_orbit_order(
                domains,
                assigned,
                traces=trace_enabled,
                depth=depth,
                focus_entity_label=focus_entity_label,
                trace_preview_limit=trace_preview_limit,
            )
        )

        # SBDD dominance pruning
        if self.sbdd.enabled and self.sbdd.should_prune(assigned):
            if trace_enabled:
                self.last_traces.append(
                    PruningTrace(
                        kind="symmetry",
                        event="sbdd_prune",
                        depth=depth,
                        assignment=self._assignment_to_str_dict(assigned),
                        result=False,
                        reason="SBDD canonical state was already explored",
                        rule="SBDD",
                        focus_entity_label=(
                            str(focus_entity_label) if focus_entity_label is not None else None
                        ),
                        meta={
                            "visited_count": len(self.sbdd.visited),
                            "canonical_key": self._safe_canonical_key(assigned),
                        },
                    )
                )
            return False

        return True

    def post_failure(
        self,
        assigned: Assignment,
        *,
        focus_entity_label: Optional[EntityLabel] = None,
        traces: bool = False,
        depth: Optional[int] = None,
    ) -> None:
        """
        Update SBDS state after a branch is proven impossible.

        If ``traces=True``, learned no-good statistics are stored in
        :attr:`last_traces`.

        :param assigned: Partial assignment at failure time.
        :param focus_entity_label: If provided, SBDS only learns from orbits
            containing this entity label.
        :param traces: Whether to collect pruning trace events.
        :param depth: Optional search depth for trace events.
        :return: ``None``.

        **Example**

        .. code-block:: python

            symmetry.post_failure({"A": "H2"})
        """
        if not self.sbds.enabled:
            return
        if focus_entity_label is not None and not any(
            focus_entity_label in orbit.entity_labels for orbit in self.sbds.orbits
        ):
            return

        before_count = len(self.sbds.nogoods)
        self.sbds.on_failure(assigned, focus_entity_label=focus_entity_label)
        after_count = len(self.sbds.nogoods)

        if traces:
            learned = after_count - before_count
            self.last_traces.append(
                PruningTrace(
                    kind="symmetry",
                    event="sbds_learn",
                    depth=depth,
                    assignment=self._assignment_to_str_dict(assigned),
                    result=True,
                    reason=f"SBDS learned {learned} symmetric no-good(s)",
                    rule="SBDS",
                    focus_entity_label=(
                        str(focus_entity_label) if focus_entity_label is not None else None
                    ),
                    meta={
                        "nogoods_before": before_count,
                        "nogoods_after": after_count,
                        "learned": learned,
                        "bucket_key": self._safe_bucket_key(assigned),
                    },
                )
            )

    def mark_done(
        self,
        assigned: Assignment,
        *,
        traces: bool = False,
        depth: Optional[int] = None,
        focus_entity_label: Optional[EntityLabel] = None,
    ) -> None:
        """
        Mark the subtree rooted at ``assigned`` as fully explored.

        If ``traces=True``, SBDD visited-state statistics are stored in
        :attr:`last_traces`.

        :param assigned: Partial assignment whose subtree has been fully
            explored.
        :param traces: Whether to collect pruning trace events.
        :param depth: Optional search depth for trace events.
        :param focus_entity_label: Optional currently focused entity label.
        :return: ``None``.

        **Example**

        .. code-block:: python

            symmetry.mark_done({"A": "H2"})
        """
        if not self.sbdd.enabled:
            return
        if focus_entity_label is not None and not any(
            focus_entity_label in orbit.entity_labels for orbit in self.sbdd.orbits
        ):
            return

        before_count = len(self.sbdd.visited)
        canonical_key = self._safe_canonical_key(assigned) if traces else None

        self.sbdd.mark_done(assigned)

        after_count = len(self.sbdd.visited)

        if traces:
            self.last_traces.append(
                PruningTrace(
                    kind="symmetry",
                    event="sbdd_mark_done",
                    depth=depth,
                    assignment=self._assignment_to_str_dict(assigned),
                    result=True,
                    reason="SBDD marked canonical state as fully explored",
                    rule="SBDD",
                    focus_entity_label=(
                        str(focus_entity_label) if focus_entity_label is not None else None
                    ),
                    meta={
                        "visited_before": before_count,
                        "visited_after": after_count,
                        "added": after_count > before_count,
                        "canonical_key": canonical_key,
                    },
                )
            )
