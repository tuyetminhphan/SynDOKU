"""Tuple constraints used to filter candidate assignments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Set, Tuple


@dataclass(frozen=True)
class TupleConstraint:
    """Allowed joint assignments for several generated entity labels.

    When a template generates candidates for ``C`` and ``D`` together, the
    constraint preserves the allowed pairs across both domains.

    :param name: Identifier for the constraint.
    :param entity_labels: Entity labels in the order used by each candidate tuple.
    :param tuples: Joint assignments allowed by the constraint.
    :param provenance: Optional label identifying the template application.
    """

    name: str
    entity_labels: Tuple[str, ...]
    tuples: Set[Tuple[str, ...]]
    provenance: str = ""

    @property
    def letters(self) -> Tuple[str, ...]:
        """Compatibility alias for :attr:`entity_labels`."""
        return self.entity_labels

    def filtered(
        self,
        assignment: Mapping[str, str],
        domains: Mapping[str, Set[str]],
    ) -> "TupleConstraint":
        """
        Remove tuples incompatible with the current assignment and domains.

        :param assignment: Mapping from abstract entity labels to assigned values.
        :param domains: Mapping from abstract entity labels to candidate IDs.
        :return: Constraint containing the surviving tuples.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.search.tuple_constraint import TupleConstraint
            >>> constraint = TupleConstraint(
            ...     "pair", ("A", "B"), {("H2", "H4"), ("H4", "H2")}
            ... )
            >>> domains = {"A": {"H2", "H4"}, "B": {"H2", "H4"}}
            >>> filtered = constraint.filtered({"A": "H2"}, domains)
            >>> sorted(filtered.tuples)
            [('H2', 'H4')]
        """
        kept: Set[Tuple[str, ...]] = set()

        for tup in self.tuples:
            ok = True

            for entity_label, value in zip(self.entity_labels, tup):
                assigned = assignment.get(entity_label)

                if assigned is not None and assigned != value:
                    ok = False
                    break

                if value not in domains.get(entity_label, set()):
                    ok = False
                    break

            if ok:
                kept.add(tup)

        return TupleConstraint(
            name=self.name,
            entity_labels=self.entity_labels,
            tuples=kept,
            provenance=self.provenance,
        )

    def supported_domains(
        self,
        assignment: Mapping[str, str],
        domains: Mapping[str, Set[str]],
    ) -> Dict[str, Set[str]]:
        """
        Project surviving tuples back into entity domains.

        :param assignment: Mapping from abstract entity labels to assigned values.
        :param domains: Mapping from abstract entity labels to candidate IDs.
        :return: Values supported by at least one surviving tuple, keyed by entity label.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.search.tuple_constraint import TupleConstraint
            >>> constraint = TupleConstraint("pair", ("A", "B"), {("H2", "H4")})
            >>> domains = {"A": {"H2"}, "B": {"H4"}}
            >>> supported = constraint.supported_domains({"A": "H2"}, domains)
            >>> sorted((label, sorted(ids)) for label, ids in supported.items())
            [('A', ['H2']), ('B', ['H4'])]
        """

        filtered = self.filtered(assignment, domains)

        supported: Dict[str, Set[str]] = {label: set() for label in self.entity_labels}

        for tup in filtered.tuples:
            for entity_label, value in zip(filtered.entity_labels, tup):
                supported[entity_label].add(value)

        return supported

    def is_satisfied_by(self, assignment: Mapping[str, str]) -> bool:
        """
        Check tuple constraint once all relevant entity labels are assigned.

        :param assignment: Mapping from abstract entity labels to assigned values.
        :return: Whether the assignment is compatible with an allowed tuple.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.search.tuple_constraint import TupleConstraint
            >>> constraint = TupleConstraint("pair", ("A", "B"), {("H2", "H4")})
            >>> matches = constraint.is_satisfied_by({"A": "H2", "B": "H4"})
            >>> matches
            True
        """

        if not all(entity_label in assignment for entity_label in self.entity_labels):
            return True

        tup = tuple(assignment[entity_label] for entity_label in self.entity_labels)
        return tup in self.tuples
