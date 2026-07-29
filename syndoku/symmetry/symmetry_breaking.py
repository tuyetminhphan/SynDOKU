"""Implementation helpers for :mod:`syndoku.symmetry.symmetry_breaking`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

from .base import Assignment, Candidate, Domains, Letter, Orbit, _default_value_key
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

    For an orbit ``(L1 < L2 < ...)`` in canonical letter order, enforce::

        value_key(val(L1)) < value_key(val(L2)) < ...

    If ``traces=True`` is passed to lifecycle methods, trace events are stored in
    :attr:`last_traces`.

    :param bucket: Orbit bucketing utilities.
    :type bucket: OrbitBucketModel
    :param sbds: SBDS no-good store for learning/pruning symmetric failures.
    :type sbds: SBDSNoGoodStore
    :param sbdd: SBDD dominance detector based on canonical visited states.
    :type sbdd: SBDDDominance
    :param enforce_orbit_order: Whether to enable the orbit-order rule.
    :type enforce_orbit_order: bool
    :param require_equal_init_domains: If ``True``, only enforce orbit-order on
        orbits whose letters had identical initial domains.
    :type require_equal_init_domains: bool
    :param _active_orbits: Orbits for which orbit-order is active.
    :type _active_orbits: Tuple[Orbit, ...]
    :param last_traces: Most recent collected pruning traces.
    :type last_traces: List[PruningTrace]
    """

    bucket: OrbitBucketModel
    sbds: SBDSNoGoodStore
    sbdd: SBDDDominance

    enforce_orbit_order: bool = True
    require_equal_init_domains: bool = True

    _active_orbits: Tuple[Orbit, ...] = field(default_factory=tuple)
    _active_by_letter: Dict[Letter, Tuple[Orbit, ...]] = field(default_factory=dict)
    _symmetry_letters: Set[Letter] = field(default_factory=set)
    last_traces: List[PruningTrace] = field(default_factory=list)
    last_changed_letters: Set[Letter] = field(default_factory=set)

    @classmethod
    def from_orbits(
        cls,
        orbits: Iterable[Iterable[Letter]],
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

        :param orbits: Iterable of orbits, each orbit an iterable of letters.
        :type orbits: Iterable[Iterable[Letter]]
        :param domains_at_init: Domains snapshot used to validate orbit-order
            safety.
        :type domains_at_init: Optional[Domains]
        :param value_key: Key function used for deterministic ordering of
            candidate values.
        :type value_key: Callable[[Candidate], Tuple]
        :param enforce_orbit_order: Enable lex-leader orbit-order constraints.
        :type enforce_orbit_order: bool
        :param sbds_enabled: Enable SBDS learned no-goods.
        :type sbds_enabled: bool
        :param sbdd_enabled: Enable SBDD dominance pruning.
        :type sbdd_enabled: bool
        :param sbds_max_permutations: Cap on permutations considered by SBDS.
        :type sbds_max_permutations: int
        :param require_equal_init_domains: If ``True``, only enforce orbit-order
            for orbits whose initial domains match.
        :type require_equal_init_domains: bool
        :return: Configured symmetry-breaking instance.
        :rtype: SymmetryBreaking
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
        inst._active_by_letter = {
            letter: tuple(
                orbit for orbit in inst._active_orbits if letter in orbit.letters
            )
            for letter in {
                item for orbit in inst._active_orbits for item in orbit.letters
            }
        }
        inst._symmetry_letters = {
            letter
            for orbit in (*inst._active_orbits, *dynamic_orbits)
            for letter in orbit.letters
        }
        return inst

    def affects(self, letter: Optional[Letter]) -> bool:
        """Return whether assigning ``letter`` can activate symmetry work."""
        return letter is None or letter in self._symmetry_letters

    @staticmethod
    def _snapshot(
        domains: Domains,
        letters: Iterable[Letter],
    ) -> Dict[str, List[Candidate]]:
        """
        Build a domain snapshot for selected letters.

        :param domains: Current domains.
        :type domains: Domains
        :param letters: Letters to include.
        :type letters: Iterable[Letter]
        :return: Snapshot mapping.
        :rtype: Dict[str, List[Candidate]]
        """
        return {str(letter): list(domains.get(letter, [])) for letter in letters}

    @staticmethod
    def _assignment_to_str_dict(assigned: Assignment) -> Dict[str, str]:
        """
        Convert an assignment to ``dict[str, str]`` for trace output.

        :param assigned: Assignment mapping.
        :type assigned: Assignment
        :return: Stringified assignment.
        :rtype: Dict[str, str]
        """
        return {str(k): str(v) for k, v in assigned.items()}

    @staticmethod
    def _orbit_to_tuple(orbit: Orbit) -> Tuple[str, ...]:
        """
        Convert an orbit to a trace-friendly tuple.

        :param orbit: Orbit object.
        :type orbit: Orbit
        :return: Tuple of orbit letters.
        :rtype: Tuple[str, ...]
        """
        return tuple(str(letter) for letter in orbit.letters)

    def _safe_bucket_key(self, assigned: Assignment) -> object:
        """
        Compute a serializable bucket key for trace metadata.

        :param assigned: Assignment mapping.
        :type assigned: Assignment
        :return: Bucket key or ``None`` if unavailable.
        :rtype: object
        """
        try:
            return [
                [list(orbit_letters), list(values)]
                for orbit_letters, values in self.bucket.bucket_key(assigned)
            ]
        except Exception:
            return None

    def _safe_canonical_key(self, assigned: Assignment) -> object:
        """
        Compute a serializable SBDD canonical key for trace metadata.

        :param assigned: Assignment mapping.
        :type assigned: Assignment
        :return: Canonical key or ``None`` if unavailable.
        :rtype: object
        """
        try:
            return [
                [str(letter), str(value)]
                for letter, value in self.sbdd.canonical_key(assigned)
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
        :type domains_at_init: Optional[Domains]
        :return: Active orbits for orbit-order pruning.
        :rtype: Tuple[Orbit, ...]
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

            for letter in orb.letters:
                sig = frozenset(domains_at_init.get(letter, []))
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
        focus_letter: Optional[Letter] = None,
    ) -> Optional[Tuple[Orbit, Letter, Letter]]:
        """
        Return the first orbit-order violation, if any.

        :param assigned: Partial or complete assignment mapping.
        :type assigned: Assignment
        :return: ``(orbit, left_letter, right_letter)`` if violated; otherwise
            ``None``.
        :rtype: Optional[Tuple[Orbit, Letter, Letter]]
        """
        if not self.enforce_orbit_order or not self._active_orbits:
            return None

        value_key = self.bucket.value_key

        orbits = (
            self._active_by_letter.get(focus_letter, ())
            if focus_letter is not None
            else self._active_orbits
        )
        for orb in orbits:
            for i in range(len(orb.letters) - 1):
                left = orb.letters[i]
                right = orb.letters[i + 1]

                if left in assigned and right in assigned:
                    if not (value_key(assigned[left]) < value_key(assigned[right])):
                        return orb, left, right

        return None

    def _consistent_orbit_order(self, assigned: Assignment) -> bool:
        """
        Check local consistency of orbit-order constraints.

        :param assigned: Partial or complete assignment mapping.
        :type assigned: Assignment
        :return: ``True`` if all checked neighbor constraints are satisfied.
        :rtype: bool
        """
        return self._orbit_order_violation(assigned) is None

    def forward_prune_orbit_order(  # noqa: C901
        self,
        domains: Domains,
        assigned: Assignment,
        *,
        traces: bool = False,
        depth: Optional[int] = None,
        focus_letter: Optional[Letter] = None,
        trace_preview_limit: int = 10,
    ) -> Set[Letter]:
        """
        Forward-prune domains using orbit-order implied bounds.

        Given strict orbit-order constraints, each unassigned letter ``L`` in an
        orbit can often be restricted by:

        - a lower bound from the closest assigned letter to its left
        - an upper bound from the closest assigned letter to its right

        A candidate ``v`` remains feasible for ``L`` only if::

            value_key(v) > lower_bound
            value_key(v) < upper_bound

        If ``traces=True``, changed domains are recorded in
        :attr:`last_traces`.

        .. warning::
           This method mutates ``domains`` in-place.

        :param domains: Current mutable domains mapping.
        :type domains: Domains
        :param assigned: Current partial assignment mapping.
        :type assigned: Assignment
        :param traces: Whether to collect pruning trace events.
        :type traces: bool
        :param depth: Optional search depth for trace events.
        :type depth: Optional[int]
        :param focus_letter: Optional currently focused letter.
        :type focus_letter: Optional[Letter]
        :param trace_preview_limit: Maximum number of removed candidates shown
            per letter.
        :type trace_preview_limit: int
        :return: ``None``.
        :rtype: None
        """
        if not self.enforce_orbit_order or not self._active_orbits:
            return set()

        value_key = self.bucket.value_key
        trace_enabled = bool(traces)

        changed_set: Set[Letter] = set()
        orbits = (
            self._active_by_letter.get(focus_letter, ())
            if focus_letter is not None
            else self._active_orbits
        )

        for orb in orbits:
            before = self._snapshot(domains, orb.letters) if trace_enabled else {}

            # left-to-right lower bounds
            last_lower = None
            lower: Dict[Letter, Optional[Tuple]] = {}

            for letter in orb.letters:
                lower[letter] = last_lower
                if letter in assigned:
                    last_lower = value_key(assigned[letter])

            # right-to-left upper bounds
            last_upper = None
            upper: Dict[Letter, Optional[Tuple]] = {}

            for letter in reversed(orb.letters):
                upper[letter] = last_upper
                if letter in assigned:
                    last_upper = value_key(assigned[letter])

            changed = False
            changed_letters: List[str] = []

            for letter in orb.letters:
                if letter in assigned:
                    continue

                lo = lower[letter]
                hi = upper[letter]

                old_values = domains.get(letter, [])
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
                    domains[letter] = kept
                    changed = True
                    changed_letters.append(str(letter))
                    changed_set.add(letter)

            if changed and trace_enabled:
                after = self._snapshot(domains, orb.letters)
                self.last_traces.append(
                    PruningTrace.symmetry(
                        event="orbit_order_forward_prune",
                        rule="LEX_LEADER",
                        assignment=assigned,
                        before=before,
                        after=after,
                        depth=depth,
                        focus_letter=(
                            str(focus_letter) if focus_letter is not None else None
                        ),
                        orbit=self._orbit_to_tuple(orb),
                        result=True,
                        reason="orbit-order bounds removed infeasible candidates",
                        meta={
                            "changed_letters": changed_letters,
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
        focus_letter: Optional[Letter] = None,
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
        :type domains: Domains
        :param assigned: Current partial assignment mapping.
        :type assigned: Assignment
        :param focus_letter: Optional focus letter.
        :type focus_letter: Optional[Letter]
        :param traces: Whether to collect pruning trace events.
        :type traces: bool
        :param depth: Optional search depth for trace events.
        :type depth: Optional[int]
        :param trace_preview_limit: Maximum number of removed candidates shown
            per letter.
        :type trace_preview_limit: int
        :return: ``True`` if the branch remains feasible; ``False`` to prune.
        :rtype: bool
        """
        trace_enabled = bool(traces)
        self.last_changed_letters.clear()

        if trace_enabled:
            self.last_traces = []

        if not self.affects(focus_letter):
            return True

        # SBDS learned no-goods
        if self.sbds.violated(assigned, focus_letter=focus_letter):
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
                        focus_letter=(
                            str(focus_letter) if focus_letter is not None else None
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
            focus_letter=focus_letter,
        )
        if violation is not None:
            orb, left, right = violation

            if trace_enabled:
                self.last_traces.append(
                    PruningTrace(
                        kind="symmetry",
                        event="orbit_order_reject",
                        letters=(str(left), str(right)),
                        depth=depth,
                        assignment=self._assignment_to_str_dict(assigned),
                        result=False,
                        reason=(
                            "orbit-order requires "
                            f"value_key({left}) < value_key({right})"
                        ),
                        rule="LEX_LEADER",
                        focus_letter=(
                            str(focus_letter) if focus_letter is not None else None
                        ),
                        orbit=self._orbit_to_tuple(orb),
                    )
                )
            return False

        self.last_changed_letters.update(
            self.forward_prune_orbit_order(
                domains,
                assigned,
                traces=trace_enabled,
                depth=depth,
                focus_letter=focus_letter,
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
                        focus_letter=(
                            str(focus_letter) if focus_letter is not None else None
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
        focus_letter: Optional[Letter] = None,
        traces: bool = False,
        depth: Optional[int] = None,
    ) -> None:
        """
        Update SBDS state after a branch is proven impossible.

        If ``traces=True``, learned no-good statistics are stored in
        :attr:`last_traces`.

        :param assigned: Partial assignment at failure time.
        :type assigned: Assignment
        :param focus_letter: If provided, SBDS only learns from orbits
            containing this letter.
        :type focus_letter: Optional[Letter]
        :param traces: Whether to collect pruning trace events.
        :type traces: bool
        :param depth: Optional search depth for trace events.
        :type depth: Optional[int]
        :return: ``None``.
        :rtype: None
        """
        if not self.sbds.enabled:
            return
        if focus_letter is not None and not any(
            focus_letter in orbit.letters for orbit in self.sbds.orbits
        ):
            return

        before_count = len(self.sbds.nogoods)
        self.sbds.on_failure(assigned, focus_letter=focus_letter)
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
                    focus_letter=(
                        str(focus_letter) if focus_letter is not None else None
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
        focus_letter: Optional[Letter] = None,
    ) -> None:
        """
        Mark the subtree rooted at ``assigned`` as fully explored.

        If ``traces=True``, SBDD visited-state statistics are stored in
        :attr:`last_traces`.

        :param assigned: Partial assignment whose subtree has been fully
            explored.
        :type assigned: Assignment
        :param traces: Whether to collect pruning trace events.
        :type traces: bool
        :param depth: Optional search depth for trace events.
        :type depth: Optional[int]
        :param focus_letter: Optional currently focused letter.
        :type focus_letter: Optional[Letter]
        :return: ``None``.
        :rtype: None
        """
        if not self.sbdd.enabled:
            return
        if focus_letter is not None and not any(
            focus_letter in orbit.letters for orbit in self.sbdd.orbits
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
                    focus_letter=(
                        str(focus_letter) if focus_letter is not None else None
                    ),
                    meta={
                        "visited_before": before_count,
                        "visited_after": after_count,
                        "added": after_count > before_count,
                        "canonical_key": canonical_key,
                    },
                )
            )
