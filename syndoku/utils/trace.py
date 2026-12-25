"""Structured tracing for pruning and solver decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from collections import Counter


def _resolve_focus_entity_label(
    focus_entity_label: str | None, focus_letter: str | None
) -> str | None:
    if focus_entity_label is not None and focus_letter is not None:
        raise TypeError("Pass either focus_entity_label or focus_letter.")
    return focus_entity_label if focus_entity_label is not None else focus_letter


@dataclass(frozen=True)
class PruningTrace:
    """
    Unified trace event for pruning and validation.

    This class can represent:

    - domain pruning
    - symmetry-breaking pruning
    - exact final validation

    :param kind: Trace category, e.g. ``"domain"``, ``"symmetry"``, or
        ``"exact"``.
    :param event: Specific event name, e.g. ``"isomer"``, ``"lt_prune"``,
        ``"sbdd_prune"``, or ``"constraint_failed"``.
    :param reaction: Optional reaction string.
    :param entity_labels: Affected entity labels.
    :param iteration: Optional pruning iteration.
    :param depth: Optional search depth.
    :param before_sizes: Domain sizes before pruning.
    :param after_sizes: Domain sizes after pruning.
    :param removed: Removed candidates by entity label.
    :param assignment: Optional assignment snapshot.
    :param result: Optional boolean result for validation or branch checks.
    :param reason: Optional reason for pruning or validation failure.
    :param constraint: Optional constraint name for exact validation.
    :param rule: Optional symmetry rule, e.g. ``"SBDS"``, ``"SBDD"``,
        or ``"LEX_LEADER"``.
    :param focus_entity_label: Label of the entity being considered in the current branch.
    :param orbit: Optional symmetry orbit involved in pruning.
    :param meta: Extra structured metadata for rare stage-specific information.

    **Example**

    .. code-block:: pycon

        >>> trace = PruningTrace.domain(
        ...     event="isomer",
        ...     reaction="A>>B",
        ...     before={"A": ["x1", "x2", "x3"]},
        ...     after={"A": ["x1", "x3"]},
        ... )
        >>> trace.to_dict()["removed"]
        {'A': ['x2']}

    """

    kind: str
    event: str

    reaction: Optional[str] = None
    entity_labels: Tuple[str, ...] = field(default_factory=tuple)

    iteration: Optional[int] = None
    depth: Optional[int] = None

    before_sizes: Dict[str, int] = field(default_factory=dict)
    after_sizes: Dict[str, int] = field(default_factory=dict)
    removed: Dict[str, list[str]] = field(default_factory=dict)

    assignment: Dict[str, str] = field(default_factory=dict)
    result: Optional[bool] = None
    reason: Optional[str] = None

    # Exact validation fields
    constraint: Optional[str] = None

    # Symmetry-breaking fields
    rule: Optional[str] = None
    focus_entity_label: Optional[str] = None
    orbit: Tuple[str, ...] = field(default_factory=tuple)

    # Escape hatch for rare extra data
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def letters(self) -> Tuple[str, ...]:
        """Compatibility alias for :attr:`entity_labels`."""
        return self.entity_labels

    @property
    def focus_letter(self) -> Optional[str]:
        """Compatibility alias for :attr:`focus_entity_label`."""
        return self.focus_entity_label

    @classmethod
    def from_domains(
        cls,
        *,
        kind: str,
        event: str,
        before: Mapping[str, Sequence[Any]],
        after: Mapping[str, Sequence[Any]],
        reaction: Any = None,
        iteration: Optional[int] = None,
        depth: Optional[int] = None,
        assignment: Optional[Mapping[str, Any]] = None,
        result: Optional[bool] = None,
        reason: Optional[str] = None,
        constraint: Optional[str] = None,
        rule: Optional[str] = None,
        focus_entity_label: Optional[str] = None,
        orbit: Optional[Sequence[str]] = None,
        meta: Optional[Mapping[str, Any]] = None,
        preview_limit: int = 10,
        focus_letter: Optional[str] = None,
    ) -> "PruningTrace":
        """
        Build a trace from before/after domain snapshots.

        :param kind: Trace category.
        :param event: Specific event name.
        :param before: Domains before pruning.
        :param after: Domains after pruning.
        :param reaction: Optional reaction object or string.
        :param iteration: Optional pruning iteration.
        :param depth: Optional search depth.
        :param assignment: Optional assignment snapshot.
        :param result: Optional boolean result.
        :param reason: Optional pruning reason.
        :param constraint: Optional constraint name.
        :param rule: Optional symmetry rule.
        :param focus_entity_label: Optional focus entity label.
        :param orbit: Optional symmetry orbit.
        :param meta: Extra metadata.
        :param preview_limit: Maximum number of removed candidates per entity label.
        :param focus_letter: Compatibility alias for ``focus_entity_label``.
        :return: Trace event.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.utils.trace import PruningTrace
            >>> trace = PruningTrace.from_domains(
            ...     kind="domain",
            ...     event="mass",
            ...     before={"A": ["H2", "H4"]},
            ...     after={"A": ["H2"]},
            ... )
            >>> trace.after_sizes
            {'A': 1}
        """
        focus_entity_label = _resolve_focus_entity_label(focus_entity_label, focus_letter)
        changed_entity_labels = tuple(
            sorted(
                str(entity_label)
                for entity_label in before
                if len(after.get(entity_label, ())) != len(before[entity_label])
            )
        )

        before_sizes = {label: len(before[label]) for label in changed_entity_labels}

        after_sizes = {label: len(after.get(label, ())) for label in changed_entity_labels}

        removed = cls._removed_by_entity_label(
            before,
            after,
            entity_labels=changed_entity_labels,
            limit=preview_limit,
        )

        return cls(
            kind=str(kind),
            event=str(event),
            reaction=cls._reaction_to_str(reaction),
            entity_labels=changed_entity_labels,
            iteration=iteration,
            depth=depth,
            before_sizes=before_sizes,
            after_sizes=after_sizes,
            removed=removed,
            assignment=cls._assignment_to_str_dict(assignment),
            result=result,
            reason=reason,
            constraint=constraint,
            rule=rule,
            focus_entity_label=(
                str(focus_entity_label) if focus_entity_label is not None else None
            ),
            orbit=tuple(str(x) for x in orbit) if orbit is not None else tuple(),
            meta=dict(meta or {}),
        )

    @classmethod
    def domain(
        cls,
        *,
        event: str,
        before: Mapping[str, Sequence[Any]],
        after: Mapping[str, Sequence[Any]],
        reaction: Any = None,
        iteration: Optional[int] = None,
        depth: Optional[int] = None,
        assignment: Optional[Mapping[str, Any]] = None,
        result: Optional[bool] = None,
        reason: Optional[str] = None,
        meta: Optional[Mapping[str, Any]] = None,
        preview_limit: int = 10,
    ) -> "PruningTrace":
        """
        Build a domain-pruning trace.

        :param event: Domain pruning event name.
        :param before: Domains before pruning.
        :param after: Domains after pruning.
        :param reaction: Optional reaction object or string.
        :param iteration: Optional pruning iteration.
        :param depth: Optional search depth.
        :param assignment: Optional assignment snapshot.
        :param result: Optional boolean result.
        :param reason: Optional pruning reason.
        :param meta: Extra metadata.
        :param preview_limit: Maximum number of removed candidates per entity label.
        :return: Trace event.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.utils.trace import PruningTrace
            >>> trace = PruningTrace.domain(
            ...     event="mass",
            ...     before={"A": ["H2", "H4"]},
            ...     after={"A": ["H2"]},
            ... )
            >>> trace.removed
            {'A': ['H4']}
        """
        return cls.from_domains(
            kind="domain",
            event=event,
            reaction=reaction,
            before=before,
            after=after,
            iteration=iteration,
            depth=depth,
            assignment=assignment,
            result=result,
            reason=reason,
            meta=meta,
            preview_limit=preview_limit,
        )

    @classmethod
    def symmetry(
        cls,
        *,
        event: str,
        rule: str,
        assignment: Optional[Mapping[str, Any]] = None,
        before: Optional[Mapping[str, Sequence[Any]]] = None,
        after: Optional[Mapping[str, Sequence[Any]]] = None,
        depth: Optional[int] = None,
        focus_entity_label: Optional[str] = None,
        orbit: Optional[Sequence[str]] = None,
        result: Optional[bool] = None,
        reason: Optional[str] = None,
        meta: Optional[Mapping[str, Any]] = None,
        preview_limit: int = 10,
        focus_letter: Optional[str] = None,
    ) -> "PruningTrace":
        """
        Build a symmetry-breaking trace.

        :param event: Symmetry event name.
        :param rule: Symmetry rule, e.g. ``"SBDS"``, ``"SBDD"``,
            or ``"LEX_LEADER"``.
        :param assignment: Current assignment snapshot.
        :param before: Optional domains before pruning.
        :param after: Optional domains after pruning.
        :param depth: Optional search depth.
        :param focus_entity_label: Optional focus entity label.
        :param orbit: Optional symmetry orbit.
        :param result: Optional branch result.
        :param reason: Optional pruning reason.
        :param meta: Extra metadata.
        :param preview_limit: Maximum number of removed candidates per entity label.
        :param focus_letter: Compatibility alias for ``focus_entity_label``.
        :return: Trace event.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.utils.trace import PruningTrace
            >>> trace = PruningTrace.symmetry(
            ...     event="prune",
            ...     rule="SBDD",
            ...     assignment={"A": "H2"},
            ...     result=False,
            ... )
            >>> trace.rule, trace.result
            ('SBDD', False)
        """
        focus_entity_label = _resolve_focus_entity_label(focus_entity_label, focus_letter)
        if before is not None and after is not None:
            return cls.from_domains(
                kind="symmetry",
                event=event,
                before=before,
                after=after,
                depth=depth,
                assignment=assignment,
                result=result,
                reason=reason,
                rule=rule,
                focus_entity_label=focus_entity_label,
                orbit=orbit,
                meta=meta,
                preview_limit=preview_limit,
            )

        return cls(
            kind="symmetry",
            event=str(event),
            depth=depth,
            assignment=cls._assignment_to_str_dict(assignment),
            result=result,
            reason=reason,
            rule=str(rule),
            focus_entity_label=(
                str(focus_entity_label) if focus_entity_label is not None else None
            ),
            orbit=tuple(str(x) for x in orbit) if orbit is not None else tuple(),
            meta=dict(meta or {}),
        )

    @classmethod
    def exact(
        cls,
        *,
        event: str,
        reaction: Any,
        constraint: str,
        assignment: Optional[Mapping[str, Any]] = None,
        result: bool,
        depth: Optional[int] = None,
        reason: Optional[str] = None,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> "PruningTrace":
        """
        Build an exact final-validation trace.

        :param event: Exact validation event name.
        :param reaction: Reaction object or reaction string.
        :param constraint: Constraint name.
        :param assignment: Current assignment snapshot.
        :param result: Validation result.
        :param depth: Optional search depth.
        :param reason: Optional failure reason.
        :param meta: Extra metadata.
        :return: Trace event.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.utils.trace import PruningTrace
            >>> trace = PruningTrace.exact(
            ...     event="validated",
            ...     reaction="A>>B",
            ...     constraint="AtomBalance",
            ...     result=True,
            ... )
            >>> trace.result
            True
        """
        return cls(
            kind="exact",
            event=str(event),
            reaction=cls._reaction_to_str(reaction),
            depth=depth,
            assignment=cls._assignment_to_str_dict(assignment),
            result=bool(result),
            reason=reason,
            constraint=str(constraint),
            meta=dict(meta or {}),
        )

    def to_dict(self) -> Dict[str, object]:  # noqa: C901
        """
        Convert the trace to a JSON-friendly dictionary.

        Empty fields are omitted.

        :return: Serializable trace dictionary.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.utils.trace import PruningTrace
            >>> trace = PruningTrace(kind="precheck", event="nonconservative_network", result=False)
            >>> payload = trace.to_dict()
            >>> payload
            {'kind': 'precheck', 'event': 'nonconservative_network', 'result': False}
        """
        out: Dict[str, object] = {
            "kind": self.kind,
            "event": self.event,
        }

        if self.reaction is not None:
            out["reaction"] = self.reaction

        if self.entity_labels:
            out["entity_labels"] = list(self.entity_labels)
            out["letters"] = list(self.entity_labels)

        if self.iteration is not None:
            out["iteration"] = self.iteration

        if self.depth is not None:
            out["depth"] = self.depth

        if self.before_sizes:
            out["before_sizes"] = self.before_sizes

        if self.after_sizes:
            out["after_sizes"] = self.after_sizes

        if self.removed:
            out["removed"] = self.removed

        if self.assignment:
            out["assignment"] = self.assignment

        if self.result is not None:
            out["result"] = self.result

        if self.reason is not None:
            out["reason"] = self.reason

        if self.constraint is not None:
            out["constraint"] = self.constraint

        if self.rule is not None:
            out["rule"] = self.rule

        if self.focus_entity_label is not None:
            out["focus_entity_label"] = self.focus_entity_label
            out["focus_letter"] = self.focus_entity_label

        if self.orbit:
            out["orbit"] = list(self.orbit)

        if self.meta:
            out["meta"] = self._serializable(self.meta)

        return out

    @staticmethod
    def _reaction_to_str(reaction: Any) -> Optional[str]:
        """
        Convert a reaction-like object to string.

        :param reaction: Reaction object or reaction string.
        :return: Reaction string, if available.
        """
        if reaction is None:
            return None

        if hasattr(reaction, "rxn_str"):
            return str(getattr(reaction, "rxn_str"))

        return str(reaction)

    @staticmethod
    def _assignment_to_str_dict(
        assignment: Optional[Mapping[str, Any]],
    ) -> Dict[str, str]:
        """
        Convert an assignment mapping to ``dict[str, str]``.

        :param assignment: Assignment mapping.
        :return: Stringified assignment.
        """
        if assignment is None:
            return {}

        return {str(k): str(v) for k, v in assignment.items()}

    @classmethod
    def _removed_by_entity_label(
        cls,
        before: Mapping[str, Sequence[Any]],
        after: Mapping[str, Sequence[Any]],
        *,
        entity_labels: Sequence[str],
        limit: int,
    ) -> Dict[str, list[str]]:
        """
        Compute removed candidates by entity label.

        :param before: Domains before pruning.
        :param after: Domains after pruning.
        :param entity_labels: Entity labels to inspect.
        :param limit: Maximum number of removed candidates per entity label.
        :return: Removed candidates by entity label.
        """
        removed: Dict[str, list[str]] = {}

        for entity_label in entity_labels:
            old_values = [str(x) for x in before.get(entity_label, ())]
            new_values = {str(x) for x in after.get(entity_label, ())}

            gone = [x for x in old_values if x not in new_values]
            if gone:
                removed[str(entity_label)] = gone[:limit]

        return removed

    @classmethod
    def _serializable(cls, value: Any) -> Any:
        """
        Convert common Python objects into JSON-friendly values.

        :param value: Input value.
        :return: Serializable value.
        """
        if value is None:
            return None

        if isinstance(value, (str, int, float, bool)):
            return value

        if isinstance(value, tuple):
            return [cls._serializable(x) for x in value]

        if isinstance(value, list):
            return [cls._serializable(x) for x in value]

        if isinstance(value, set):
            return [cls._serializable(x) for x in sorted(value, key=str)]

        if isinstance(value, frozenset):
            return [cls._serializable(x) for x in sorted(value, key=str)]

        if isinstance(value, Mapping):
            return {str(k): cls._serializable(v) for k, v in value.items()}

        return str(value)


def summarize_traces(traces: Sequence[PruningTrace]) -> Dict[str, Any]:
    """
    Aggregate trace counts and domain sizes before and after pruning.

    :param traces: Trace events to summarize or log.
    :return: Counts of trace events, removed values, exact checks, and symmetry rules.

    **Example**

    .. code-block:: pycon

        >>> from syndoku.utils.trace import PruningTrace, summarize_traces
        >>> trace = PruningTrace.domain(
        ...     event="mass", before={"A": ["H2", "H4"]}, after={"A": ["H2"]}
        ... )
        >>> summary = summarize_traces([trace])
        >>> summary["removed_total"]
        1
    """
    event_counts = Counter()
    removed_by_event = Counter()
    exact_by_constraint = Counter()
    exact_fail_by_constraint = Counter()
    symmetry_by_rule = Counter()

    for tr in traces:
        key = f"{tr.kind}:{tr.event}"
        event_counts[key] += 1

        # Use before_sizes/after_sizes, not len(tr.removed).
        # tr.removed is only a preview and may be truncated.
        removed_n = 0
        for entity_label, before_n in tr.before_sizes.items():
            after_n = tr.after_sizes.get(entity_label, before_n)
            removed_n += max(0, int(before_n) - int(after_n))

        if removed_n:
            removed_by_event[key] += removed_n

        if tr.kind == "exact" and tr.constraint:
            exact_by_constraint[tr.constraint] += 1
            if tr.result is False:
                exact_fail_by_constraint[tr.constraint] += 1

        if tr.kind == "symmetry":
            rule = tr.rule or tr.event
            symmetry_by_rule[rule] += 1

    return {
        "trace_event_counts": dict(event_counts),
        "removed_by_event": dict(removed_by_event),
        "trace_exact_by_constraint": dict(exact_by_constraint),
        "trace_exact_fail_by_constraint": dict(exact_fail_by_constraint),
        "trace_symmetry_by_rule": dict(symmetry_by_rule),
        "removed_total": int(sum(removed_by_event.values())),
    }
