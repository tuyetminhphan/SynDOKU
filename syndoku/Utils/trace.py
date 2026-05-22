from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from collections import Counter


@dataclass(frozen=True)
class PruningTrace:
    """
    Unified trace event for pruning and validation.

    This class can represent:

    - domain pruning
    - partial-order / Hasse pruning
    - symmetry-breaking pruning
    - exact final validation

    :param kind: Trace category, e.g. ``"domain"``, ``"poset"``,
        ``"symmetry"``, or ``"exact"``.
    :type kind: str
    :param event: Specific event name, e.g. ``"isomer"``, ``"lt_prune"``,
        ``"sbdd_prune"``, or ``"constraint_failed"``.
    :type event: str
    :param reaction: Optional reaction string.
    :type reaction: Optional[str]
    :param letters: Affected letters.
    :type letters: Tuple[str, ...]
    :param iteration: Optional pruning iteration.
    :type iteration: Optional[int]
    :param depth: Optional search depth.
    :type depth: Optional[int]
    :param before_sizes: Domain sizes before pruning.
    :type before_sizes: Dict[str, int]
    :param after_sizes: Domain sizes after pruning.
    :type after_sizes: Dict[str, int]
    :param removed: Removed candidates by letter.
    :type removed: Dict[str, list[str]]
    :param assignment: Optional assignment snapshot.
    :type assignment: Dict[str, str]
    :param result: Optional boolean result for validation or branch checks.
    :type result: Optional[bool]
    :param reason: Optional reason for pruning or validation failure.
    :type reason: Optional[str]
    :param constraint: Optional constraint name for exact validation.
    :type constraint: Optional[str]
    :param relation: Optional poset relation, e.g. ``"lt"``, ``"eq"``,
        ``"scale"``, or ``"swap"``.
    :type relation: Optional[str]
    :param edge: Optional Hasse / poset edge.
    :type edge: Optional[Tuple[str, str]]
    :param rule: Optional symmetry rule, e.g. ``"SBDS"``, ``"SBDD"``,
        or ``"LEX_LEADER"``.
    :type rule: Optional[str]
    :param focus_letter: Optional currently branched or focused letter.
    :type focus_letter: Optional[str]
    :param orbit: Optional symmetry orbit involved in pruning.
    :type orbit: Tuple[str, ...]
    :param meta: Extra structured metadata for rare stage-specific information.
    :type meta: Dict[str, Any]

    **Example**

    .. code-block:: python

        >>> trace = PruningTrace.domain(
        ...     event="isomer",
        ...     reaction="A>>B",
        ...     before={"A": ["x1", "x2", "x3"]},
        ...     after={"A": ["x1", "x3"]},
        ... )
        >>> trace.to_dict()
        {
            'kind': 'domain',
            'event': 'isomer',
            'reaction': 'A>>B',
            'letters': ['A'],
            'before_sizes': {'A': 3},
            'after_sizes': {'A': 2},
            'removed': {'A': ['x2']}
        }

    """

    kind: str
    event: str

    reaction: Optional[str] = None
    letters: Tuple[str, ...] = field(default_factory=tuple)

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

    # Poset / Hasse fields
    relation: Optional[str] = None
    edge: Optional[Tuple[str, str]] = None

    # Symmetry-breaking fields
    rule: Optional[str] = None
    focus_letter: Optional[str] = None
    orbit: Tuple[str, ...] = field(default_factory=tuple)

    # Escape hatch for rare extra data
    meta: Dict[str, Any] = field(default_factory=dict)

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
        relation: Optional[str] = None,
        edge: Optional[Tuple[str, str]] = None,
        rule: Optional[str] = None,
        focus_letter: Optional[str] = None,
        orbit: Optional[Sequence[str]] = None,
        meta: Optional[Mapping[str, Any]] = None,
        preview_limit: int = 10,
    ) -> "PruningTrace":
        """
        Build a trace from before/after domain snapshots.

        :param kind: Trace category.
        :type kind: str
        :param event: Specific event name.
        :type event: str
        :param before: Domains before pruning.
        :type before: Mapping[str, Sequence[Any]]
        :param after: Domains after pruning.
        :type after: Mapping[str, Sequence[Any]]
        :param reaction: Optional reaction object or string.
        :type reaction: Any
        :param iteration: Optional pruning iteration.
        :type iteration: Optional[int]
        :param depth: Optional search depth.
        :type depth: Optional[int]
        :param assignment: Optional assignment snapshot.
        :type assignment: Optional[Mapping[str, Any]]
        :param result: Optional boolean result.
        :type result: Optional[bool]
        :param reason: Optional pruning reason.
        :type reason: Optional[str]
        :param constraint: Optional constraint name.
        :type constraint: Optional[str]
        :param relation: Optional poset relation.
        :type relation: Optional[str]
        :param edge: Optional poset edge.
        :type edge: Optional[Tuple[str, str]]
        :param rule: Optional symmetry rule.
        :type rule: Optional[str]
        :param focus_letter: Optional focus letter.
        :type focus_letter: Optional[str]
        :param orbit: Optional symmetry orbit.
        :type orbit: Optional[Sequence[str]]
        :param meta: Extra metadata.
        :type meta: Optional[Mapping[str, Any]]
        :param preview_limit: Maximum number of removed candidates per letter.
        :type preview_limit: int
        :return: Trace event.
        :rtype: PruningTrace
        """
        changed_letters = tuple(
            sorted(
                str(letter)
                for letter in before
                if len(after.get(letter, ())) != len(before[letter])
            )
        )

        before_sizes = {
            letter: len(before[letter])
            for letter in changed_letters
        }

        after_sizes = {
            letter: len(after.get(letter, ()))
            for letter in changed_letters
        }

        removed = cls._removed_by_letter(
            before,
            after,
            letters=changed_letters,
            limit=preview_limit,
        )

        return cls(
            kind=str(kind),
            event=str(event),
            reaction=cls._reaction_to_str(reaction),
            letters=changed_letters,
            iteration=iteration,
            depth=depth,
            before_sizes=before_sizes,
            after_sizes=after_sizes,
            removed=removed,
            assignment=cls._assignment_to_str_dict(assignment),
            result=result,
            reason=reason,
            constraint=constraint,
            relation=relation,
            edge=edge,
            rule=rule,
            focus_letter=str(focus_letter) if focus_letter is not None else None,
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
        :type event: str
        :param before: Domains before pruning.
        :type before: Mapping[str, Sequence[Any]]
        :param after: Domains after pruning.
        :type after: Mapping[str, Sequence[Any]]
        :param reaction: Optional reaction object or string.
        :type reaction: Any
        :param iteration: Optional pruning iteration.
        :type iteration: Optional[int]
        :param depth: Optional search depth.
        :type depth: Optional[int]
        :param assignment: Optional assignment snapshot.
        :type assignment: Optional[Mapping[str, Any]]
        :param result: Optional boolean result.
        :type result: Optional[bool]
        :param reason: Optional pruning reason.
        :type reason: Optional[str]
        :param meta: Extra metadata.
        :type meta: Optional[Mapping[str, Any]]
        :param preview_limit: Maximum number of removed candidates per letter.
        :type preview_limit: int
        :return: Trace event.
        :rtype: PruningTrace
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
    def poset(
        cls,
        *,
        event: str,
        before: Mapping[str, Sequence[Any]],
        after: Mapping[str, Sequence[Any]],
        iteration: Optional[int] = None,
        depth: Optional[int] = None,
        relation: Optional[str] = None,
        edge: Optional[Tuple[str, str]] = None,
        assignment: Optional[Mapping[str, Any]] = None,
        result: Optional[bool] = None,
        reason: Optional[str] = None,
        meta: Optional[Mapping[str, Any]] = None,
        preview_limit: int = 10,
    ) -> "PruningTrace":
        """
        Build a partial-order / Hasse pruning trace.

        :param event: Poset pruning event name.
        :type event: str
        :param before: Domains before pruning.
        :type before: Mapping[str, Sequence[Any]]
        :param after: Domains after pruning.
        :type after: Mapping[str, Sequence[Any]]
        :param iteration: Optional pruning iteration.
        :type iteration: Optional[int]
        :param depth: Optional search depth.
        :type depth: Optional[int]
        :param relation: Optional relation label, e.g. ``"lt"``, ``"eq"``,
            ``"scale"``, or ``"swap"``.
        :type relation: Optional[str]
        :param edge: Optional Hasse edge.
        :type edge: Optional[Tuple[str, str]]
        :param assignment: Optional assignment snapshot.
        :type assignment: Optional[Mapping[str, Any]]
        :param result: Optional boolean result.
        :type result: Optional[bool]
        :param reason: Optional pruning reason.
        :type reason: Optional[str]
        :param meta: Extra metadata.
        :type meta: Optional[Mapping[str, Any]]
        :param preview_limit: Maximum number of removed candidates per letter.
        :type preview_limit: int
        :return: Trace event.
        :rtype: PruningTrace
        """
        return cls.from_domains(
            kind="poset",
            event=event,
            before=before,
            after=after,
            iteration=iteration,
            depth=depth,
            assignment=assignment,
            result=result,
            reason=reason,
            relation=relation,
            edge=edge,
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
        focus_letter: Optional[str] = None,
        orbit: Optional[Sequence[str]] = None,
        result: Optional[bool] = None,
        reason: Optional[str] = None,
        meta: Optional[Mapping[str, Any]] = None,
        preview_limit: int = 10,
    ) -> "PruningTrace":
        """
        Build a symmetry-breaking trace.

        :param event: Symmetry event name.
        :type event: str
        :param rule: Symmetry rule, e.g. ``"SBDS"``, ``"SBDD"``,
            or ``"LEX_LEADER"``.
        :type rule: str
        :param assignment: Current assignment snapshot.
        :type assignment: Optional[Mapping[str, Any]]
        :param before: Optional domains before pruning.
        :type before: Optional[Mapping[str, Sequence[Any]]]
        :param after: Optional domains after pruning.
        :type after: Optional[Mapping[str, Sequence[Any]]]
        :param depth: Optional search depth.
        :type depth: Optional[int]
        :param focus_letter: Optional focus letter.
        :type focus_letter: Optional[str]
        :param orbit: Optional symmetry orbit.
        :type orbit: Optional[Sequence[str]]
        :param result: Optional branch result.
        :type result: Optional[bool]
        :param reason: Optional pruning reason.
        :type reason: Optional[str]
        :param meta: Extra metadata.
        :type meta: Optional[Mapping[str, Any]]
        :param preview_limit: Maximum number of removed candidates per letter.
        :type preview_limit: int
        :return: Trace event.
        :rtype: PruningTrace
        """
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
                focus_letter=focus_letter,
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
            focus_letter=str(focus_letter) if focus_letter is not None else None,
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
        :type event: str
        :param reaction: Reaction object or reaction string.
        :type reaction: Any
        :param constraint: Constraint name.
        :type constraint: str
        :param assignment: Current assignment snapshot.
        :type assignment: Optional[Mapping[str, Any]]
        :param result: Validation result.
        :type result: bool
        :param depth: Optional search depth.
        :type depth: Optional[int]
        :param reason: Optional failure reason.
        :type reason: Optional[str]
        :param meta: Extra metadata.
        :type meta: Optional[Mapping[str, Any]]
        :return: Trace event.
        :rtype: PruningTrace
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

    def to_dict(self) -> Dict[str, object]:
        """
        Convert the trace to a JSON-friendly dictionary.

        Empty fields are omitted.

        :return: Serializable trace dictionary.
        :rtype: Dict[str, object]
        """
        out: Dict[str, object] = {
            "kind": self.kind,
            "event": self.event,
        }

        if self.reaction is not None:
            out["reaction"] = self.reaction

        if self.letters:
            out["letters"] = list(self.letters)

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

        if self.relation is not None:
            out["relation"] = self.relation

        if self.edge is not None:
            out["edge"] = self._serializable(self.edge)

        if self.rule is not None:
            out["rule"] = self.rule

        if self.focus_letter is not None:
            out["focus_letter"] = self.focus_letter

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
        :type reaction: Any
        :return: Reaction string, if available.
        :rtype: Optional[str]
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
        :type assignment: Optional[Mapping[str, Any]]
        :return: Stringified assignment.
        :rtype: Dict[str, str]
        """
        if assignment is None:
            return {}

        return {str(k): str(v) for k, v in assignment.items()}

    @classmethod
    def _removed_by_letter(
        cls,
        before: Mapping[str, Sequence[Any]],
        after: Mapping[str, Sequence[Any]],
        *,
        letters: Sequence[str],
        limit: int,
    ) -> Dict[str, list[str]]:
        """
        Compute removed candidates by letter.

        :param before: Domains before pruning.
        :type before: Mapping[str, Sequence[Any]]
        :param after: Domains after pruning.
        :type after: Mapping[str, Sequence[Any]]
        :param letters: Letters to inspect.
        :type letters: Sequence[str]
        :param limit: Maximum number of removed candidates per letter.
        :type limit: int
        :return: Removed candidates by letter.
        :rtype: Dict[str, list[str]]
        """
        removed: Dict[str, list[str]] = {}

        for letter in letters:
            old_values = [str(x) for x in before.get(letter, ())]
            new_values = {str(x) for x in after.get(letter, ())}

            gone = [x for x in old_values if x not in new_values]
            if gone:
                removed[str(letter)] = gone[:limit]

        return removed

    @classmethod
    def _serializable(cls, value: Any) -> Any:
        """
        Convert common Python objects into JSON-friendly values.

        :param value: Input value.
        :type value: Any
        :return: Serializable value.
        :rtype: Any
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
        for letter, before_n in tr.before_sizes.items():
            after_n = tr.after_sizes.get(letter, before_n)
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