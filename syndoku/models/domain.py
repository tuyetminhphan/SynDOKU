"""Mutable candidate domains for abstract entities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Dict,
    Iterable,
    Mapping,
    Tuple,
    List,
    Iterator,
)

from .problem_view import ProblemView


@dataclass
class Domain:
    """
    Domain of allowed candidate IDs per entity label.

    Conceptually, this stores for each entity label (e.g., ``'A'``, ``'B'``) the set
    of allowed candidate identifiers drawn from a pool, such as formula IDs,
    structure IDs, or a special unknown token.

    Internally, immutable tuples are stored per entity label, but the object behaves
    like a mutable mapping: domains may be replaced, restricted, or filtered.

    :param _data: Internal mapping from entity label to candidate tuple.
    """

    _data: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    # Constructors

    @classmethod
    def from_mapping(cls, data: Mapping[str, Iterable[str]]) -> "Domain":
        """
        Construct a :class:`Domain` from an arbitrary mapping.

        :param data: Mapping from entity label to iterable of candidate IDs.
        :return: New domain instance.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2", "H4"], "B": ["H4"]})
            >>> domain.as_dict()
            {'A': ['H2', 'H4'], 'B': ['H4']}
        """
        normalized: Dict[str, Tuple[str, ...]] = {}
        for entity_label, ids in data.items():
            seen = set()
            vals: List[str] = []
            for x in ids:
                sx = str(x)
                if sx not in seen:
                    vals.append(sx)
                    seen.add(sx)
            normalized[str(entity_label)] = tuple(vals)
        return cls(normalized)

    @classmethod
    def initial(
        cls,
        problem: "ProblemView",
        *,
        include_unknown: bool = False,
        unknown_token: str = "__UNKNOWN__",
    ) -> "Domain":
        """
        Construct a :class:`Domain` from a :class:`~syndoku.models.problem_view.ProblemView`.

        Each abstract entity is initially allowed to take any molecule
        candidate. Unknown-value handling is an explicit search option rather
        than problem data.

        :param problem: Problem exposing the entities and candidate library.
        :param include_unknown: Whether to include an unknown value in each initial domain.
        :param unknown_token: Candidate ID reserved for the unknown value.
        :return: New domain with full initial candidate space per entity label.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain, ProblemBuilder
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"], molecular_formulas=["H2", "H4"]
            ... )
            >>> Domain.initial(problem).as_dict()
            {'A': ['H2', 'H4'], 'B': ['H2', 'H4']}
        """
        all_ids: List[str] = [str(candidate_id) for candidate_id in problem.molecules]
        unknown_token = str(unknown_token)

        if include_unknown and unknown_token not in all_ids:
            all_ids.append(unknown_token)

        all_ids_tuple: Tuple[str, ...] = tuple(all_ids)

        data: Dict[str, Tuple[str, ...]] = {
            str(entity): all_ids_tuple for entity in problem.entities
        }
        return cls(data)

    @classmethod
    def from_problem(cls, problem: "ProblemView") -> "Domain":
        """
        Compatibility alias for :meth:`initial`.

        :param problem: Reaction network and candidate libraries to use.
        :return: Initial candidate domains for the problem.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain, ProblemBuilder
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"], molecular_formulas=["H2", "H4"]
            ... )
            >>> Domain.from_problem(problem).as_dict()
            {'A': ['H2', 'H4'], 'B': ['H2', 'H4']}
        """
        return cls.initial(problem)

    # Basic mapping-like API

    def entity_labels(self) -> Tuple[str, ...]:
        """
        Return all entity labels that have a domain.

        :return: Tuple of entity labels in domain order.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2", "H4"], "B": ["H4"]})
            >>> domain.entity_labels()
            ('A', 'B')
        """
        return tuple(self._data.keys())

    def candidates(self, entity_label: str) -> Tuple[str, ...]:
        """
        Return the current candidate IDs for a given entity label.

        :param entity_label: Entity label.
        :return: Tuple of candidate IDs for the given entity label. May be empty.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2", "H4"], "B": ["H4"]})
            >>> domain.candidates("A")
            ('H2', 'H4')
        """
        return self._data.get(str(entity_label), tuple())

    def __contains__(self, entity_label: object) -> bool:
        """
        Test whether an entity label exists in the domain mapping.

        :param entity_label: Candidate entity label key.
        :return: ``True`` if the entity label exists, otherwise ``False``.
        """
        return str(entity_label) in self._data

    def __getitem__(self, entity_label: str) -> Tuple[str, ...]:
        """
        Return the candidate tuple for a given entity label.

        :param entity_label: Entity label.
        :return: Candidate tuple.
        """
        return self.candidates(entity_label)

    def __iter__(self) -> Iterator[str]:
        """
        Iterate over entity labels present in the domain.

        :return: Iterator over domain entity labels.
        """
        return iter(self._data.keys())

    def __len__(self) -> int:
        """
        Return the number of entity labels tracked in the domain.

        :return: Number of entity labels.
        """
        return len(self._data)

    # Mutation / restriction

    def set_candidates(self, entity_label: str, ids: Iterable[str]) -> None:
        """
        Replace the candidate list for a given entity label.

        Order is preserved and duplicates are removed stably.

        :param entity_label: Entity label to update.
        :param ids: New iterable of candidate IDs.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2", "H4"], "B": ["H4"]})
            >>> domain.set_candidates("A", ["H2"])
            >>> domain.candidates("A")
            ('H2',)
        """
        seen = set()
        vals: List[str] = []
        for x in ids:
            sx = str(x)
            if sx not in seen:
                vals.append(sx)
                seen.add(sx)
        self._data[str(entity_label)] = tuple(vals)

    def restrict_entity_label(self, entity_label: str, ids: Iterable[str]) -> None:
        """
        Restrict the domain of an entity label to a subset of its current candidates.

        IDs not in the current domain are silently discarded.

        :param entity_label: Entity label to restrict.
        :param ids: Iterable of pool keys to keep.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2", "H4"], "B": ["H4"]})
            >>> domain.restrict_entity_label("A", ["H2"])
            >>> domain.candidates("A")
            ('H2',)
        """
        entity_label = str(entity_label)
        current = set(self._data.get(entity_label, ()))
        if not current:
            # nothing to do; entity_label has empty domain already
            return
        keep = current.intersection(str(x) for x in ids)
        self._data[entity_label] = tuple(keep)

    def add_candidates(self, entity_label: str, ids: Iterable[str]) -> None:
        """
        Add one or more candidate IDs to the domain of an entity label.

        Candidate IDs already present in the domain are not duplicated. New
        candidates are appended in the order they are encountered.

        :param entity_label: Entity label to update.
        :param ids: Iterable of candidate IDs to add.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2"]})
            >>> domain.add_candidates("A", ["H4"])
            >>> domain.candidates("A")
            ('H2', 'H4')
        """
        entity_label = str(entity_label)
        current = list(self._data.get(entity_label, ()))
        seen = set(current)

        for x in ids:
            sx = str(x)
            if sx not in seen:
                current.append(sx)
                seen.add(sx)

        self._data[entity_label] = tuple(current)

    def remove_candidates(self, entity_label: str, ids: Iterable[str]) -> None:
        """
        Remove specific pool keys from the domain of an entity label.

        :param entity_label: Entity label to modify.
        :param ids: Iterable of pool keys to remove.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2", "H4"], "B": ["H4"]})
            >>> domain.remove_candidates("A", ["H2"])
            >>> domain.candidates("A")
            ('H4',)
        """
        entity_label = str(entity_label)
        current = set(self._data.get(entity_label, ()))
        if not current:
            return
        to_remove = set(str(x) for x in ids)
        new = current.difference(to_remove)
        self._data[entity_label] = tuple(new)

    def copy(self) -> Domain:
        """
        Return a shallow copy of this Domain.

        :return: Copied Domain.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2", "H4"], "B": ["H4"]})
            >>> domain.copy().as_dict()
            {'A': ['H2', 'H4'], 'B': ['H4']}
        """
        return Domain(dict(self._data))

    # Convenience helpers

    def as_dict(self) -> Dict[str, List[str]]:
        """
        Return the domain as a plain dict of lists.

        Useful for interoperability with functions that expect a
        Mapping[str, Iterable[str]].

        :return: Mapping entity label -> list of pool keys.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2", "H4"], "B": ["H4"]})
            >>> domain.as_dict()
            {'A': ['H2', 'H4'], 'B': ['H4']}
        """
        return {entity_label: list(ids) for entity_label, ids in self._data.items()}

    def entity_label_size(self, entity_label: str) -> int:
        """
        Return the number of candidates for a given entity label.

        :param entity_label: Entity label.
        :return: Number of candidates in the domain of this entity label.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2", "H4"], "B": ["H4"]})
            >>> domain.entity_label_size("A")
            2
        """
        return len(self._data.get(str(entity_label), ()))

    def total_size(self) -> int:
        """
        Return the total number of (entity label, candidate) pairs.

        :return: Sum of candidate counts across all entity labels.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2", "H4"], "B": ["H4"]})
            >>> domain.total_size()
            3
        """
        return sum(len(ids) for ids in self._data.values())

    def unit_entity_labels(self) -> List[str]:
        """
        Return all entity labels that currently have exactly one candidate.

        These are natural targets for unit propagation.

        :return: List of entity labels with domain size 1.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2", "H4"], "B": ["H4"]})
            >>> domain.unit_entity_labels()
            ['B']
        """
        return [entity_label for entity_label, ids in self._data.items() if len(ids) == 1]

    letters = entity_labels
    unit_letters = unit_entity_labels

    def restrict_letter(self, letter: str, ids: Iterable[str]) -> None:
        """Compatibility alias for :meth:`restrict_entity_label`.

        :param letter: Entity label whose domain is restricted.
        :param ids: Candidate IDs to keep if they are present in the domain.
        """
        self.restrict_entity_label(letter, ids)

    def letter_size(self, letter: str) -> int:
        """Compatibility alias for :meth:`entity_label_size`.

        :param letter: Entity label whose candidates are counted.
        """
        return self.entity_label_size(letter)

    def has_candidate(self, entity_label: str, candidate: str) -> bool:
        """
        Test whether a given candidate is present in the domain of an entity label.

        :param entity_label: Entity label.
        :param candidate: Candidate ID to test.
        :return: ``True`` if the candidate is present, otherwise ``False``.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2", "H4"], "B": ["H4"]})
            >>> domain.has_candidate("A", "H2")
            True
        """
        return str(candidate) in set(self._data.get(str(entity_label), ()))

    def non_unknown_candidates(
        self,
        entity_label: str,
        unknown_token: str = "__UNKNOWN__",
    ) -> Tuple[str, ...]:
        """
        Return all candidates for an entity label except the unknown token.

        :param entity_label: Entity label.
        :param unknown_token: Special token representing an unknown entity.
        :return: Tuple of candidates excluding the unknown token.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2", "H4"], "B": ["H4"]})
            >>> domain.non_unknown_candidates("A")
            ('H2', 'H4')
        """
        return tuple(
            x for x in self._data.get(str(entity_label), ()) if str(x) != str(unknown_token)
        )

    def is_unit_known(
        self,
        entity_label: str,
        unknown_token: str = "__UNKNOWN__",
    ) -> bool:
        """
        Return whether an entity label has exactly one candidate and that candidate is
        not the unknown token.

        :param entity_label: Entity label.
        :param unknown_token: Special token representing an unknown entity.
        :return: ``True`` if the entity label is a singleton with a known candidate,
            otherwise ``False``.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain
            >>> domain = Domain.from_mapping({"A": ["H2"]})
            >>> domain.is_unit_known("A")
            True
        """
        vals = self._data.get(str(entity_label), ())
        return len(vals) == 1 and str(vals[0]) != str(unknown_token)
