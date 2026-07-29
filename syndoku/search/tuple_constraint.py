"""Implementation helpers for :mod:`syndoku.search.tuple_constraint`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Set, Tuple


@dataclass(frozen=True)
class TupleConstraint:
    """Allowed joint assignments for several generated letters.

    This prevents the classic edge case where `(C, D)` candidates generated
    together are incorrectly projected into independent `C` and `D` domains.
    """

    name: str
    letters: Tuple[str, ...]
    tuples: Set[Tuple[str, ...]]
    provenance: str = ""

    def filtered(
        self,
        assignment: Mapping[str, str],
        domains: Mapping[str, Set[str]],
    ) -> "TupleConstraint":
        """Perform the filtered operation.

        :param assignment: Value for ``assignment``.
        :type assignment: Mapping[str, str]
        :param domains: Value for ``domains``.
        :type domains: Mapping[str, Set[str]]
        :return: Result of the operation.
        :rtype: 'TupleConstraint'
        """
        kept: Set[Tuple[str, ...]] = set()

        for tup in self.tuples:
            ok = True

            for letter, value in zip(self.letters, tup):
                assigned = assignment.get(letter)

                if assigned is not None and assigned != value:
                    ok = False
                    break

                if value not in domains.get(letter, set()):
                    ok = False
                    break

            if ok:
                kept.add(tup)

        return TupleConstraint(
            name=self.name,
            letters=self.letters,
            tuples=kept,
            provenance=self.provenance,
        )

    def supported_domains(
        self,
        assignment: Mapping[str, str],
        domains: Mapping[str, Set[str]],
    ) -> Dict[str, Set[str]]:
        """Project surviving tuples back into per-letter domains."""

        filtered = self.filtered(assignment, domains)

        supported: Dict[str, Set[str]] = {letter: set() for letter in self.letters}

        for tup in filtered.tuples:
            for letter, value in zip(filtered.letters, tup):
                supported[letter].add(value)

        return supported

    def is_satisfied_by(self, assignment: Mapping[str, str]) -> bool:
        """Check tuple constraint once all relevant letters are assigned."""

        if not all(letter in assignment for letter in self.letters):
            return True

        tup = tuple(assignment[letter] for letter in self.letters)
        return tup in self.tuples
