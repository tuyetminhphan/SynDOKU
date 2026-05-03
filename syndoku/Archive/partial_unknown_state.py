from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Set, Tuple

from ..Domain.tuple_constraint import TupleConstraint


@dataclass
class PartialUnknownState:
    """
    Mutable search state for partial-unknown solving.

    :param assignment: Current letter-to-candidate assignment.
    :type assignment: Dict[str, str]
    :param domains: Current domains as sets.
    :type domains: Dict[str, Set[str]]
    :param constraints: Active generated tuple constraints.
    :type constraints: List[TupleConstraint]
    :param rule_support: Template labels supporting each reaction.
    :type rule_support: Dict[str, Set[str]]
    :param generated_by: Provenance labels for generated candidates.
    :type generated_by: Dict[str, Set[str]]
    :param rule_gaps: Complete-side applications that could not be supported.
    :type rule_gaps: Set[Tuple[str, str, Tuple[str, ...]]]
    :param trace: Human-readable branch trace.
    :type trace: List[str]
    :param frontier_queue: Queue of reaction sides to revisit.
    :type frontier_queue: Deque[Tuple[str, str]]
    :param queued_frontier: Set of queued reaction-side keys.
    :type queued_frontier: Set[Tuple[str, str]]
    :param applied_apps: Complete-side applications already processed.
    :type applied_apps: Set[Tuple[str, str, Tuple[str, ...]]]
    :param dirty_letters: Letters whose assignment/domain changed since the
        last stable propagation point.
    :type dirty_letters: Set[str]
    :param revision: Monotone revision counter incremented on domain changes.
    :type revision: int
    :param domain_prune_revision: Last revision seen by domain pruning.
    :type domain_prune_revision: int
    :param rule_support_revision: Last revision seen by rule-support pruning.
    :type rule_support_revision: int
    :param poset_revision: Last revision seen by poset pruning.
    :type poset_revision: int

    **Example**

    .. code-block:: python

        >>> state = PartialUnknownState(assignment={}, domains={"A": {"x"}})
        >>> state.clone().domains == state.domains
        True
    """

    assignment: Dict[str, str]
    domains: Dict[str, Set[str]]
    constraints: List[TupleConstraint] = field(default_factory=list)
    rule_support: Dict[str, Set[str]] = field(default_factory=dict)
    generated_by: Dict[str, Set[str]] = field(default_factory=dict)
    rule_gaps: Set[Tuple[str, str, Tuple[str, ...]]] = field(default_factory=set)
    trace: List[str] = field(default_factory=list)
    frontier_queue: Deque[Tuple[str, str]] = field(default_factory=deque)
    queued_frontier: Set[Tuple[str, str]] = field(default_factory=set)
    applied_apps: Set[Tuple[str, str, Tuple[str, ...]]] = field(default_factory=set)
    dirty_letters: Set[str] = field(default_factory=set)
    revision: int = 0
    domain_prune_revision: int = -1
    rule_support_revision: int = -1
    poset_revision: int = -1

    def clone(self) -> "PartialUnknownState":
        """
        Return a deep-enough copy for branching.

        :return: Cloned state.
        :rtype: PartialUnknownState
        """
        return PartialUnknownState(
            assignment=dict(self.assignment),
            domains={letter: set(values) for letter, values in self.domains.items()},
            constraints=[
                TupleConstraint(c.name, c.letters, set(c.tuples), c.provenance)
                for c in self.constraints
            ],
            rule_support={k: set(v) for k, v in self.rule_support.items()},
            generated_by={k: set(v) for k, v in self.generated_by.items()},
            rule_gaps=set(self.rule_gaps),
            trace=list(self.trace),
            frontier_queue=deque(self.frontier_queue),
            queued_frontier=set(self.queued_frontier),
            applied_apps=set(self.applied_apps),
            dirty_letters=set(self.dirty_letters),
            revision=int(self.revision),
            domain_prune_revision=int(self.domain_prune_revision),
            rule_support_revision=int(self.rule_support_revision),
            poset_revision=int(self.poset_revision),
        )
