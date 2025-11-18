from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Dict,
    Iterable,
    Mapping,
    Tuple,
    List,
    Iterator,
    Optional,
    MutableMapping,
    Any,
)

from .problem import Problem


@dataclass
class Domain:
    """
    Domain of allowed pool IDs per letter.

    Conceptually, this stores for each letter (e.g., 'A', 'B', ...) the set of
    allowed formula IDs or structure IDs drawn from a pool (e.g., Problem.fpool).

    Internally it keeps immutable tuples per letter but behaves like a mutable
    mapping: you can restrict or replace candidate lists per letter.

    :param data: Optional initial mapping from letter -> iterable of pool IDs.
    :type data: Optional[Mapping[str, Iterable[str]]]
    """

    _data: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_mapping(cls, data: Mapping[str, Iterable[str]]) -> "Domain":
        """
        Construct a Domain from an arbitrary mapping.

        :param data: Mapping from letter -> iterable of pool keys
                     (keys of problem.fpool).
        :type data: Mapping[str, Iterable[str]]
        :return: New Domain instance.
        :rtype: Domain
        """
        normalized: Dict[str, Tuple[str, ...]] = {
            str(letter): tuple(str(x) for x in ids) for letter, ids in data.items()
        }
        return cls(normalized)

    @classmethod
    def from_problem(cls, problem: Problem) -> Domain:
        """
        Construct a Domain where each letter can take any entry from fpool.

        Expects `problem` to expose:
          - problem.letters: iterable of letters (e.g. ('A','B',...))
          - problem.fpool: Dict[str, HillFormula]

        Keys of `problem.fpool` (Hill formula strings / SMILES) are used
        directly as domain elements.

        :param problem: Problem instance.
        :type problem: Problem
        :return: New Domain with full fpool domain for each letter.
        :rtype: Domain
        """
        all_ids: Tuple[str, ...] = tuple(problem.fpool.keys())
        data: Dict[str, Tuple[str, ...]] = {
            str(letter): all_ids for letter in problem.letters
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

        :param letter: Species label (e.g., 'A').
        :type letter: str
        :return: Tuple of candidate IDs for this letter (may be empty).
        :rtype: Tuple[str, ...]
        """
        return self._data.get(str(letter), tuple())

    def __contains__(self, letter: object) -> bool:
        return str(letter) in self._data

    def __getitem__(self, letter: str) -> Tuple[str, ...]:
        return self.candidates(letter)

    def __iter__(self) -> Iterator[str]:
        return iter(self._data.keys())

    def __len__(self) -> int:
        return len(self._data)

    # ------------------------------------------------------------------
    # Mutation / restriction
    # ------------------------------------------------------------------

    def set_candidates(self, letter: str, ids: Iterable[str]) -> None:
        """
        Replace the candidate list for a given letter.

        :param letter: Species label to update.
        :type letter: str
        :param ids: New iterable of pool keys forming the domain.
        :type ids: Iterable[str]
        """
        self._data[str(letter)] = tuple(str(x) for x in ids)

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
        return [l for l, ids in self._data.items() if len(ids) == 1]
