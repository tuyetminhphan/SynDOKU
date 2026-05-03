from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import networkx as nx

from ..Utils.trace import PruningTrace
from .mass_relations import MassPoset
from ..Domain.mass_index import (
    MassIndex,
    build_mass_index,
    compute_candidate_masses,
    keep_between,
    keep_geq,
    keep_leq,
    mass_min_max,
)


class PartialOrderPruner:
    """
    Prune domains using a :class:`MassPoset`.

    The pruner enforces:

    - SCALE edges by interval propagation
    - LT edges by strict interval pruning
    - swap constraints ``A+B == C+D`` using known order or domain bounds

    EQ pruning and EQ validation are intentionally omitted because equal-mass
    relations are expected to be handled through symmetry orbits elsewhere.

    Frontier pruning
    ----------------
    If ``affected_only=True`` and ``affected_letters`` is provided, only poset
    constraints touching the current frontier are processed. Any letter whose
    domain is reduced becomes part of the next frontier.

    **Example**

    .. code-block:: python

        # If C was just assigned, start with:
        affected_letters = {"C"}

        # Only LT/SCALE/swap constraints touching C are processed first.
        # If this prunes A or D, next frontier becomes {"A", "D"}.
    """

    def __init__(self, poset: MassPoset, *, mass_decimals: int = 2) -> None:
        """
        Initialize the partial-order pruner.

        :param poset: Mass poset.
        :type poset: MassPoset
        :param mass_decimals: Number of mass decimals used for integer scaling.
        :type mass_decimals: int
        """
        self.poset = poset
        self.mass_scale = int(10 ** int(mass_decimals))
        self.last_traces: List[PruningTrace] = []

        G = poset.to_digraph()
        self._lt_desc: Dict[str, Set[str]] = {
            str(u): set(str(v) for v in nx.descendants(G, u))
            for u in G.nodes()
        }

    @staticmethod
    def _strict_ub(max_mass: Optional[int]) -> Optional[int]:
        """
        Convert a non-strict upper bound into a strict integer upper bound.

        :param max_mass: Maximum mass.
        :type max_mass: Optional[int]
        :return: Strict upper bound.
        :rtype: Optional[int]
        """
        if max_mass is None:
            return None

        return int(max_mass) - 1

    @staticmethod
    def _strict_lb(min_mass: Optional[int]) -> Optional[int]:
        """
        Convert a non-strict lower bound into a strict integer lower bound.

        :param min_mass: Minimum mass.
        :type min_mass: Optional[int]
        :return: Strict lower bound.
        :rtype: Optional[int]
        """
        if min_mass is None:
            return None

        return int(min_mass) + 1

    @staticmethod
    def _ceil_div(a: int, b: int) -> int:
        """
        Compute integer ceiling division.

        :param a: Numerator.
        :type a: int
        :param b: Denominator.
        :type b: int
        :return: ``ceil(a / b)``.
        :rtype: int
        """
        return (a + b - 1) // b

    @staticmethod
    def _snapshot(
        domains: Mapping[str, Sequence[str]],
        letters: Optional[Iterable[str]] = None,
    ) -> Dict[str, List[str]]:
        """
        Copy selected domain entries.

        :param domains: Domains.
        :type domains: Mapping[str, Sequence[str]]
        :param letters: Optional letters to snapshot.
        :type letters: Optional[Iterable[str]]
        :return: Domain snapshot.
        :rtype: Dict[str, List[str]]
        """
        if letters is None:
            return {str(k): list(v) for k, v in domains.items()}

        return {
            str(k): list(domains[k])
            for k in letters
            if k in domains
        }

    @staticmethod
    def _restrict_current(
        current: Sequence[str],
        kept: Sequence[str],
    ) -> List[str]:
        """
        Restrict the current domain by a kept-list without reintroducing values.

        :param current: Current domain.
        :type current: Sequence[str]
        :param kept: Kept candidates computed from a mass index.
        :type kept: Sequence[str]
        :return: Restricted domain.
        :rtype: List[str]
        """
        allowed = set(kept)
        return [x for x in current if x in allowed]

    @staticmethod
    def _candidate_mass_of(
        value: Any,
        candidate_mass: Mapping[Any, Optional[int]],
    ) -> Optional[int]:
        """
        Look up a candidate mass robustly.

        :param value: Candidate value.
        :type value: Any
        :param candidate_mass: Candidate mass map.
        :type candidate_mass: Mapping[Any, Optional[int]]
        :return: Scaled integer mass if available.
        :rtype: Optional[int]
        """
        if value in candidate_mass:
            mass = candidate_mass[value]
            return None if mass is None else int(mass)

        text = str(value)

        if text in candidate_mass:
            mass = candidate_mass[text]
            return None if mass is None else int(mass)

        return None

    @staticmethod
    def _touches_frontier(
        letters: Iterable[str],
        frontier: Optional[Set[str]],
    ) -> bool:
        """
        Return whether a constraint should be processed under frontier pruning.

        :param letters: Letters involved in the constraint.
        :type letters: Iterable[str]
        :param frontier: Current affected frontier. ``None`` means global mode.
        :type frontier: Optional[Set[str]]
        :return: Whether the constraint touches the frontier.
        :rtype: bool
        """
        if frontier is None:
            return True

        return bool(set(str(x) for x in letters) & frontier)

    def _known_lt(self, U: str, V: str) -> bool:
        """
        Check whether ``U < V`` is known from LT reachability.

        :param U: Smaller letter.
        :type U: str
        :param V: Greater letter.
        :type V: str
        :return: Whether the relation is known.
        :rtype: bool
        """
        return V in self._lt_desc.get(U, set())

    def _known_gt(
        self,
        U: str,
        V: str,
        mass_index: Dict[str, MassIndex],
    ) -> bool:
        """
        Return ``True`` if ``m(U) > m(V)`` is known.

        This can be known either from the poset closure or from current domain
        bounds.

        :param U: Candidate greater letter.
        :type U: str
        :param V: Candidate smaller letter.
        :type V: str
        :param mass_index: Current mass index.
        :type mass_index: Dict[str, MassIndex]
        :return: Whether ``U > V`` is known.
        :rtype: bool
        """
        if self._known_lt(V, U):
            return True

        if U not in mass_index or V not in mass_index:
            return False

        u_min, _ = mass_min_max(mass_index[U].masses)
        _, v_max = mass_min_max(mass_index[V].masses)

        if u_min is None or v_max is None:
            return False

        return int(u_min) > int(v_max)

    def _enforce_lt(
        self,
        U: str,
        V: str,
        working: Dict[str, List[str]],
        assigned: Dict[str, str],
        mass_index: Dict[str, MassIndex],
        *,
        trace_events: Optional[List[PruningTrace]] = None,
        iteration: Optional[int] = None,
        depth: Optional[int] = None,
        event: str = "lt_prune",
        relation: str = "lt",
        edge: Optional[Tuple[str, str]] = None,
        reason: Optional[str] = None,
        meta: Optional[Mapping[str, Any]] = None,
        trace_preview_limit: int = 10,
        changed_letters: Optional[Set[str]] = None,
    ) -> bool:
        """
        Enforce ``U < V`` by strict interval pruning.

        :param U: Smaller letter.
        :type U: str
        :param V: Greater letter.
        :type V: str
        :param working: Working domains.
        :type working: Dict[str, List[str]]
        :param assigned: Assigned singleton values.
        :type assigned: Dict[str, str]
        :param mass_index: Current mass index.
        :type mass_index: Dict[str, MassIndex]
        :param trace_events: Optional trace list.
        :type trace_events: Optional[List[PruningTrace]]
        :param iteration: Optional pruning iteration.
        :type iteration: Optional[int]
        :param depth: Optional search depth.
        :type depth: Optional[int]
        :param event: Trace event name.
        :type event: str
        :param relation: Relation label.
        :type relation: str
        :param edge: Optional trace edge.
        :type edge: Optional[Tuple[str, str]]
        :param reason: Optional reason.
        :type reason: Optional[str]
        :param meta: Optional metadata.
        :type meta: Optional[Mapping[str, Any]]
        :param trace_preview_limit: Removed-candidate preview limit.
        :type trace_preview_limit: int
        :param changed_letters: Optional frontier accumulator.
        :type changed_letters: Optional[Set[str]]
        :return: Whether any domain changed.
        :rtype: bool
        """
        U = str(U)
        V = str(V)

        if U not in working or V not in working:
            return False

        if U in assigned or V in assigned:
            return False

        if U not in mass_index or V not in mass_index:
            return False

        u_entry = mass_index[U]
        v_entry = mass_index[V]

        u_min, _ = mass_min_max(u_entry.masses)
        _, v_max = mass_min_max(v_entry.masses)

        if u_min is None or v_max is None:
            return False

        before = self._snapshot(working, [U, V])
        changed = False

        ub_u = self._strict_ub(v_max)
        lb_v = self._strict_lb(u_min)

        if ub_u is not None:
            kept_U = self._restrict_current(working[U], keep_leq(u_entry, ub_u))

            if len(kept_U) < len(working[U]):
                working[U] = kept_U
                changed = True

                if changed_letters is not None:
                    changed_letters.add(U)

        if lb_v is not None:
            kept_V = self._restrict_current(working[V], keep_geq(v_entry, lb_v))

            if len(kept_V) < len(working[V]):
                working[V] = kept_V
                changed = True

                if changed_letters is not None:
                    changed_letters.add(V)

        if changed and trace_events is not None:
            after = self._snapshot(working, [U, V])
            trace_events.append(
                PruningTrace.poset(
                    event=event,
                    before=before,
                    after=after,
                    iteration=iteration,
                    depth=depth,
                    relation=relation,
                    edge=edge or (U, V),
                    assignment=assigned,
                    reason=reason or f"enforced strict mass order {U} < {V}",
                    meta=dict(meta or {}),
                    preview_limit=trace_preview_limit,
                )
            )

        return changed

    def validate_assigned(
        self,
        problem: Any,
        assignment: Mapping[str, str],
        *,
        depth: Optional[int] = None,
        traces: bool = True,
    ) -> Union[bool, Tuple[bool, List[PruningTrace]]]:
        """
        Validate assigned letters against poset constraints.

        This validates only concrete assigned endpoints.

        :param problem: Problem-like object exposing ``fpool``.
        :type problem: Any
        :param assignment: Current assignment.
        :type assignment: Mapping[str, str]
        :param depth: Optional search depth.
        :type depth: Optional[int]
        :param traces: If ``True``, return trace events.
        :type traces: bool
        :return: Validation result, optionally with traces.
        :rtype: Union[bool, Tuple[bool, List[PruningTrace]]]
        """
        trace_events: List[PruningTrace] = []
        assignment_str = {str(k): str(v) for k, v in assignment.items()}

        candidate_mass = compute_candidate_masses(
            problem.fpool,
            mass_scale=self.mass_scale,
        )

        mass_by_letter: Dict[str, int] = {}

        for L, value in assignment_str.items():
            mass = self._candidate_mass_of(value, candidate_mass)

            if mass is None:
                trace_events.append(
                    PruningTrace(
                        kind="poset",
                        event="missing_mass",
                        letters=(L,),
                        depth=depth,
                        assignment=assignment_str,
                        result=False,
                        reason=f"assigned value for {L} is missing from candidate_mass",
                        meta={"letter": L, "value": value},
                    )
                )
                return (False, trace_events) if traces else False

            mass_by_letter[L] = mass

        for U, V, ratio in self.poset.scale_edges:
            U = str(U)
            V = str(V)

            p = int(ratio.numerator)
            q = int(ratio.denominator)

            if U not in mass_by_letter or V not in mass_by_letter:
                continue

            u_mass = mass_by_letter[U]
            v_mass = mass_by_letter[V]

            if q * v_mass != p * u_mass:
                trace_events.append(
                    PruningTrace(
                        kind="poset",
                        event="scale_failed",
                        letters=(U, V),
                        depth=depth,
                        assignment=assignment_str,
                        result=False,
                        relation="scale",
                        edge=(U, V),
                        reason=f"SCALE requires m({V}) = {ratio} * m({U})",
                        meta={
                            "ratio": str(ratio),
                            "masses": {
                                U: u_mass,
                                V: v_mass,
                            },
                        },
                    )
                )
                return (False, trace_events) if traces else False

        for U, V in self.poset.lt_edges:
            U = str(U)
            V = str(V)

            if U not in mass_by_letter or V not in mass_by_letter:
                continue

            u_mass = mass_by_letter[U]
            v_mass = mass_by_letter[V]

            if not u_mass < v_mass:
                trace_events.append(
                    PruningTrace(
                        kind="poset",
                        event="lt_failed",
                        letters=(U, V),
                        depth=depth,
                        assignment=assignment_str,
                        result=False,
                        relation="lt",
                        edge=(U, V),
                        reason=f"LT requires m({U}) < m({V})",
                        meta={
                            "masses": {
                                U: u_mass,
                                V: v_mass,
                            },
                        },
                    )
                )
                return (False, trace_events) if traces else False

        for A, B, C, D in self.poset.swap_constraints:
            A = str(A)
            B = str(B)
            C = str(C)
            D = str(D)

            if not all(L in mass_by_letter for L in (A, B, C, D)):
                continue

            left = mass_by_letter[A] + mass_by_letter[B]
            right = mass_by_letter[C] + mass_by_letter[D]

            if left != right:
                trace_events.append(
                    PruningTrace(
                        kind="poset",
                        event="swap_failed",
                        letters=(A, B, C, D),
                        depth=depth,
                        assignment=assignment_str,
                        result=False,
                        relation="swap",
                        reason=(
                            f"swap constraint requires "
                            f"m({A}) + m({B}) == m({C}) + m({D})"
                        ),
                        meta={
                            "constraint": (A, B, C, D),
                            "left_mass": left,
                            "right_mass": right,
                        },
                    )
                )
                return (False, trace_events) if traces else False

        return (True, trace_events) if traces else True

    def iterative_prune(
        self,
        problem: Any,
        domains: Dict[str, List[str]],
        assigned: Optional[Mapping[str, str]] = None,
        max_iters: int = 5,
        *,
        traces: bool = False,
        depth: Optional[int] = None,
        trace_preview_limit: int = 10,
        affected_letters: Optional[Iterable[str]] = None,
        affected_only: bool = True,
    ) -> Union[Dict[str, List[str]], Tuple[Dict[str, List[str]], List[PruningTrace]]]:
        """
        Iteratively prune domains using the mass poset.

        :param problem: Problem-like object exposing ``fpool``.
        :type problem: Any
        :param domains: Letter domains.
        :type domains: Dict[str, List[str]]
        :param assigned: Optional fixed assignments.
        :type assigned: Optional[Mapping[str, str]]
        :param max_iters: Maximum pruning iterations.
        :type max_iters: int
        :param traces: If ``True``, return :class:`PruningTrace` events and store
            them in :attr:`last_traces`.
        :type traces: bool
        :param depth: Optional search depth for trace events.
        :type depth: Optional[int]
        :param trace_preview_limit: Removed-candidate preview limit.
        :type trace_preview_limit: int
        :param affected_letters: Initial frontier of changed letters.
        :type affected_letters: Optional[Iterable[str]]
        :param affected_only: Whether to restrict pruning to constraints touched
            by the current affected frontier.
        :type affected_only: bool
        :return: Pruned domains, optionally with trace events.
        :rtype: Union[Dict[str, List[str]], Tuple[Dict[str, List[str]], List[PruningTrace]]]
        """
        self.last_traces = []

        working = {str(k): list(v) for k, v in domains.items()}
        assigned_dict = {str(k): str(v) for k, v in dict(assigned or {}).items()}
        trace_events: Optional[List[PruningTrace]] = [] if traces else None

        if affected_only and affected_letters is not None:
            frontier: Optional[Set[str]] = {
                str(letter)
                for letter in affected_letters
            }
        elif affected_only and assigned_dict:
            frontier = set(assigned_dict)
        else:
            frontier = None

        for L, v in assigned_dict.items():
            working[L] = [v]

        candidate_mass = compute_candidate_masses(
            problem.fpool,
            mass_scale=self.mass_scale,
        )

        changed = True
        it = 0

        while changed and it < max_iters:
            if frontier is not None and not frontier:
                break

            it += 1
            changed = False
            next_frontier: Set[str] = set()

            mass_index = build_mass_index(working, candidate_mass)

            # ------------------------------------------------------------
            # 1. SCALE edges
            # ------------------------------------------------------------
            for U, V, ratio in self.poset.scale_edges:
                U = str(U)
                V = str(V)

                if not self._touches_frontier((U, V), frontier):
                    continue

                p = int(ratio.numerator)
                q = int(ratio.denominator)

                if p <= 0 or q <= 0:
                    continue

                if U not in working or V not in working:
                    continue

                if U in assigned_dict or V in assigned_dict:
                    continue

                if U not in mass_index or V not in mass_index:
                    continue

                u_entry = mass_index[U]
                v_entry = mass_index[V]

                u_min, u_max = mass_min_max(u_entry.masses)
                v_min, v_max = mass_min_max(v_entry.masses)

                if (
                    u_min is None
                    or u_max is None
                    or v_min is None
                    or v_max is None
                ):
                    continue

                before = self._snapshot(working, [U, V])
                pair_changed = False

                v_lo = self._ceil_div(p * int(u_min), q)
                v_hi = (p * int(u_max)) // q
                kept_V = self._restrict_current(
                    working[V],
                    keep_between(v_entry, v_lo, v_hi),
                )

                if len(kept_V) < len(working[V]):
                    working[V] = kept_V
                    pair_changed = True
                    changed = True
                    next_frontier.add(V)

                u_lo = self._ceil_div(q * int(v_min), p)
                u_hi = (q * int(v_max)) // p
                kept_U = self._restrict_current(
                    working[U],
                    keep_between(u_entry, u_lo, u_hi),
                )

                if len(kept_U) < len(working[U]):
                    working[U] = kept_U
                    pair_changed = True
                    changed = True
                    next_frontier.add(U)

                if pair_changed and trace_events is not None:
                    after = self._snapshot(working, [U, V])
                    trace_events.append(
                        PruningTrace.poset(
                            event="scale_prune",
                            before=before,
                            after=after,
                            iteration=it,
                            depth=depth,
                            relation="scale",
                            edge=(U, V),
                            assignment=assigned_dict,
                            reason=f"propagated scale relation m({V}) = {ratio} * m({U})",
                            meta={"ratio": str(ratio)},
                            preview_limit=trace_preview_limit,
                        )
                    )

            # ------------------------------------------------------------
            # 2. LT edges
            # ------------------------------------------------------------
            for U, V in self.poset.lt_edges:
                U = str(U)
                V = str(V)

                if not self._touches_frontier((U, V), frontier):
                    continue

                if self._enforce_lt(
                    U,
                    V,
                    working,
                    assigned_dict,
                    mass_index,
                    trace_events=trace_events,
                    iteration=it,
                    depth=depth,
                    event="lt_prune",
                    relation="lt",
                    edge=(U, V),
                    reason=f"enforced inferred LT relation {U} < {V}",
                    trace_preview_limit=trace_preview_limit,
                    changed_letters=next_frontier,
                ):
                    changed = True

            # ------------------------------------------------------------
            # 3. Swap constraints
            # ------------------------------------------------------------
            for A, B, C, D in self.poset.swap_constraints:
                A = str(A)
                B = str(B)
                C = str(C)
                D = str(D)

                if not self._touches_frontier((A, B, C, D), frontier):
                    continue

                if (
                    A not in working
                    or B not in working
                    or C not in working
                    or D not in working
                ):
                    continue

                constraint_meta = {
                    "swap_constraint": (A, B, C, D),
                }

                if self._known_gt(A, C, mass_index):
                    if self._enforce_lt(
                        B,
                        D,
                        working,
                        assigned_dict,
                        mass_index,
                        trace_events=trace_events,
                        iteration=it,
                        depth=depth,
                        event="swap_prune",
                        relation="swap",
                        edge=(B, D),
                        reason=f"{A} > {C} in {A}+{B}={C}+{D} implies {B} < {D}",
                        meta={
                            **constraint_meta,
                            "trigger": (A, C),
                        },
                        trace_preview_limit=trace_preview_limit,
                        changed_letters=next_frontier,
                    ):
                        changed = True

                if self._known_gt(A, D, mass_index):
                    if self._enforce_lt(
                        B,
                        C,
                        working,
                        assigned_dict,
                        mass_index,
                        trace_events=trace_events,
                        iteration=it,
                        depth=depth,
                        event="swap_prune",
                        relation="swap",
                        edge=(B, C),
                        reason=f"{A} > {D} in {A}+{B}={C}+{D} implies {B} < {C}",
                        meta={
                            **constraint_meta,
                            "trigger": (A, D),
                        },
                        trace_preview_limit=trace_preview_limit,
                        changed_letters=next_frontier,
                    ):
                        changed = True

                if self._known_gt(B, C, mass_index):
                    if self._enforce_lt(
                        A,
                        D,
                        working,
                        assigned_dict,
                        mass_index,
                        trace_events=trace_events,
                        iteration=it,
                        depth=depth,
                        event="swap_prune",
                        relation="swap",
                        edge=(A, D),
                        reason=f"{B} > {C} in {A}+{B}={C}+{D} implies {A} < {D}",
                        meta={
                            **constraint_meta,
                            "trigger": (B, C),
                        },
                        trace_preview_limit=trace_preview_limit,
                        changed_letters=next_frontier,
                    ):
                        changed = True

                if self._known_gt(B, D, mass_index):
                    if self._enforce_lt(
                        A,
                        C,
                        working,
                        assigned_dict,
                        mass_index,
                        trace_events=trace_events,
                        iteration=it,
                        depth=depth,
                        event="swap_prune",
                        relation="swap",
                        edge=(A, C),
                        reason=f"{B} > {D} in {A}+{B}={C}+{D} implies {A} < {C}",
                        meta={
                            **constraint_meta,
                            "trigger": (B, D),
                        },
                        trace_preview_limit=trace_preview_limit,
                        changed_letters=next_frontier,
                    ):
                        changed = True

            for L, v in assigned_dict.items():
                working[L] = [v]

            if frontier is not None:
                frontier = next_frontier

        if traces:
            self.last_traces = list(trace_events or [])
            return working, self.last_traces

        return working