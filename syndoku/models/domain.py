"""Implementation helpers for :mod:`syndoku.models.domain`."""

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

from .problem import Problem


@dataclass
class Domain:
    """
    Domain of allowed candidate IDs per letter.

    Conceptually, this stores for each letter (e.g., ``'A'``, ``'B'``) the set
    of allowed candidate identifiers drawn from a pool, such as formula IDs,
    structure IDs, or a special unknown token.

    Internally, immutable tuples are stored per letter, but the object behaves
    like a mutable mapping: domains may be replaced, restricted, or filtered.

    :param _data: Internal mapping from letter to candidate tuple.
    :type _data: Dict[str, Tuple[str, ...]]
    """

    _data: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_mapping(cls, data: Mapping[str, Iterable[str]]) -> "Domain":
        """
        Construct a :class:`Domain` from an arbitrary mapping.

        :param data: Mapping from letter to iterable of candidate IDs.
        :type data: Mapping[str, Iterable[str]]
        :return: New domain instance.
        :rtype: Domain
        """
        normalized: Dict[str, Tuple[str, ...]] = {}
        for letter, ids in data.items():
            seen = set()
            vals: List[str] = []
            for x in ids:
                sx = str(x)
                if sx not in seen:
                    vals.append(sx)
                    seen.add(sx)
            normalized[str(letter)] = tuple(vals)
        return cls(normalized)

    @classmethod
    def from_problem(cls, problem: Problem) -> "Domain":
        """
        Construct a :class:`Domain` from a :class:`~syndoku.models.problem.Problem`.

        Each letter is initially allowed to take any entry from
        ``problem.fpool``. If the problem enables unknown assignment
        (``problem.allow_unknown``), the unknown token
        ``problem.unknown_token`` is appended to each letter domain.

        Expects ``problem`` to expose:

        - ``problem.letters``: iterable of letters
        - ``problem.fpool``: mapping of candidate ID -> formula
        - optionally ``problem.allow_unknown``: bool
        - optionally ``problem.unknown_token``: str

        :param problem: Problem instance.
        :type problem: Problem
        :return: New domain with full initial candidate space per letter.
        :rtype: Domain
        """
        all_ids: List[str] = [str(k) for k in problem.fpool.keys()]

        allow_unknown = bool(getattr(problem, "allow_unknown", False))
        unknown_token = str(getattr(problem, "unknown_token", "__UNKNOWN__"))

        if allow_unknown and unknown_token not in all_ids:
            all_ids.append(unknown_token)

        all_ids_tuple: Tuple[str, ...] = tuple(all_ids)

        data: Dict[str, Tuple[str, ...]] = {
            str(letter): all_ids_tuple for letter in problem.letters
        }
        return cls(data)

    # ------------------------------------------------------------------
    # Basic mapping-like API
    # ------------------------------------------------------------------

    def letters(self) -> Tuple[str, ...]:
        """
        Return all letters that have a domain.

        :return: Tuple of letter names.
        :rtype: Tuple[str, ...]
        """
        return tuple(self._data.keys())

    def candidates(self, letter: str) -> Tuple[str, ...]:
        """
        Return the current candidate IDs for a given letter.

        :param letter: Species label.
        :type letter: str
        :return: Tuple of candidate IDs for the given letter. May be empty.
        :rtype: Tuple[str, ...]
        """
        return self._data.get(str(letter), tuple())

    def __contains__(self, letter: object) -> bool:
        """
        Test whether a letter exists in the domain mapping.

        :param letter: Candidate letter key.
        :type letter: object
        :return: ``True`` if the letter exists, otherwise ``False``.
        :rtype: bool
        """
        return str(letter) in self._data

    def __getitem__(self, letter: str) -> Tuple[str, ...]:
        """
        Return the candidate tuple for a given letter.

        :param letter: Species label.
        :type letter: str
        :return: Candidate tuple.
        :rtype: Tuple[str, ...]
        """
        return self.candidates(letter)

    def __iter__(self) -> Iterator[str]:
        """
        Iterate over letters present in the domain.

        :return: Iterator over domain letters.
        :rtype: Iterator[str]
        """
        return iter(self._data.keys())

    def __len__(self) -> int:
        """
        Return the number of letters tracked in the domain.

        :return: Number of letters.
        :rtype: int
        """
        return len(self._data)

    # ------------------------------------------------------------------
    # Mutation / restriction
    # ------------------------------------------------------------------

    def set_candidates(self, letter: str, ids: Iterable[str]) -> None:
        """
        Replace the candidate list for a given letter.

        Order is preserved and duplicates are removed stably.

        :param letter: Species label to update.
        :type letter: str
        :param ids: New iterable of candidate IDs.
        :type ids: Iterable[str]
        """
        seen = set()
        vals: List[str] = []
        for x in ids:
            sx = str(x)
            if sx not in seen:
                vals.append(sx)
                seen.add(sx)
        self._data[str(letter)] = tuple(vals)

    def restrict_letter(self, letter: str, ids: Iterable[str]) -> None:
        """
        Restrict the domain of a letter to a subset of its current candidates.

        IDs not in the current domain are silently discarded.

        :param letter: Species label to restrict.
        :type letter: str
        :param ids: Iterable of pool keys to keep.
        :type ids: Iterable[str]
        """
        letter = str(letter)
        current = set(self._data.get(letter, ()))
        if not current:
            # nothing to do; letter has empty domain already
            return
        keep = current.intersection(str(x) for x in ids)
        self._data[letter] = tuple(keep)

    def add_candidates(self, letter: str, ids: Iterable[str]) -> None:
        """
        Add one or more candidate IDs to the domain of a letter.

        Candidate IDs already present in the domain are not duplicated. New
        candidates are appended in the order they are encountered.

        :param letter: Species label to update.
        :type letter: str
        :param ids: Iterable of candidate IDs to add.
        :type ids: Iterable[str]
        """
        letter = str(letter)
        current = list(self._data.get(letter, ()))
        seen = set(current)

        for x in ids:
            sx = str(x)
            if sx not in seen:
                current.append(sx)
                seen.add(sx)

        self._data[letter] = tuple(current)

    def remove_candidates(self, letter: str, ids: Iterable[str]) -> None:
        """
        Remove specific pool keys from the domain of a letter.

        :param letter: Species label to modify.
        :type letter: str
        :param ids: Iterable of pool keys to remove.
        :type ids: Iterable[str]
        """
        letter = str(letter)
        current = set(self._data.get(letter, ()))
        if not current:
            return
        to_remove = set(str(x) for x in ids)
        new = current.difference(to_remove)
        self._data[letter] = tuple(new)

    def copy(self) -> Domain:
        """
        Return a shallow copy of this Domain.

        :return: Copied Domain.
        :rtype: Domain
        """
        return Domain(dict(self._data))

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def as_dict(self) -> Dict[str, List[str]]:
        """
        Return the domain as a plain dict of lists.

        Useful for interoperability with functions that expect a
        Mapping[str, Iterable[str]].

        :return: Mapping letter -> list of pool keys.
        :rtype: Dict[str, List[str]]
        """
        return {letter: list(ids) for letter, ids in self._data.items()}

    def letter_size(self, letter: str) -> int:
        """
        Return the number of candidates for a given letter.

        :param letter: Species label.
        :type letter: str
        :return: Number of candidates in the domain of this letter.
        :rtype: int
        """
        return len(self._data.get(str(letter), ()))

    def total_size(self) -> int:
        """
        Return the total number of (letter, candidate) pairs.

        :return: Sum of candidate counts across all letters.
        :rtype: int
        """
        return sum(len(ids) for ids in self._data.values())

    def unit_letters(self) -> List[str]:
        """
        Return all letters that currently have exactly one candidate.

        These are natural targets for unit propagation.

        :return: List of letters with domain size 1.
        :rtype: List[str]
        """
        return [letter for letter, ids in self._data.items() if len(ids) == 1]

    def has_candidate(self, letter: str, candidate: str) -> bool:
        """
        Test whether a given candidate is present in the domain of a letter.

        :param letter: Species label.
        :type letter: str
        :param candidate: Candidate ID to test.
        :type candidate: str
        :return: ``True`` if the candidate is present, otherwise ``False``.
        :rtype: bool
        """
        return str(candidate) in set(self._data.get(str(letter), ()))

    def non_unknown_candidates(
        self,
        letter: str,
        unknown_token: str = "__UNKNOWN__",
    ) -> Tuple[str, ...]:
        """
        Return all candidates for a letter except the unknown token.

        :param letter: Species label.
        :type letter: str
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        :return: Tuple of candidates excluding the unknown token.
        :rtype: Tuple[str, ...]
        """
        return tuple(
            x for x in self._data.get(str(letter), ()) if str(x) != str(unknown_token)
        )

    def is_unit_known(
        self,
        letter: str,
        unknown_token: str = "__UNKNOWN__",
    ) -> bool:
        """
        Return whether a letter has exactly one candidate and that candidate is
        not the unknown token.

        :param letter: Species label.
        :type letter: str
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        :return: ``True`` if the letter is a singleton with a known candidate,
            otherwise ``False``.
        :rtype: bool
        """
        vals = self._data.get(str(letter), ())
        return len(vals) == 1 and str(vals[0]) != str(unknown_token)
