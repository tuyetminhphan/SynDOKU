"""Implementation helpers for :mod:`syndoku.symmetry.base`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Mapping, Tuple

Letter = str
Candidate = str
Assignment = Mapping[Letter, Candidate]
Domains = Dict[Letter, List[Candidate]]


def _default_value_key(v: Candidate) -> Tuple:
    """
    Return a stable default ordering key for candidate values.

    This helper is used to impose a deterministic ordering when sorting candidate
    values inside symmetry orbits.

    If you want chemistry-aware ordering, pass a different ``value_key`` such as
    ``(mass, smiles)`` or ``(formula_vector, smiles)``.

    :param v: Candidate value to be ordered.
    :type v: Candidate
    :return: A sortable key. By default this is the candidate itself.
    :rtype: Tuple[str]
    """
    return (v,)


@dataclass(frozen=True)
class Orbit:
    """
    Independently permutable symmetry block, stored in canonical sorted order.

    Every permutation within a block must preserve the problem while fixing all
    letters outside that block. This is stronger than membership in the same
    mathematical automorphism-group orbit, where mapping two letters may require
    simultaneous changes elsewhere. Storing the block as a sorted tuple ensures
    a canonical, deterministic form.

    :param letters: Letters belonging to the orbit in canonical sorted order.
    :type letters: Tuple[Letter, ...]
    """

    letters: Tuple[Letter, ...]

    @staticmethod
    def from_any(letters: Iterable[Letter]) -> "Orbit":
        """
        Construct an :class:`~Orbit` from any iterable of letters.

        The input is normalized by:
        - converting items to ``str``,
        - de-duplicating,
        - sorting.

        The resulting orbit must contain at least two distinct letters.

        :param letters: Iterable of letters (or letter-like objects) to include.
        :type letters: Iterable[Letter]
        :raises ValueError: If fewer than two distinct letters are provided.
        :return: A normalized orbit instance.
        :rtype: Orbit
        """

        ls = tuple(sorted(set(str(x) for x in letters)))
        if len(ls) < 2:
            raise ValueError("Orbit must contain at least 2 letters.")
        return Orbit(ls)

    def as_frozenset(self) -> FrozenSet[Letter]:
        """
        Return the orbit letters as a :class:`frozenset`.

        This is convenient for using orbits as dictionary keys while maintaining
        orbit-invariant behavior.

        :return: Frozen set of orbit letters.
        :rtype: FrozenSet[Letter]
        """
        return frozenset(self.letters)
