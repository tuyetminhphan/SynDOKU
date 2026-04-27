from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Tuple, List, Sequence

import numpy as np


@dataclass(frozen=True)
class ReactionTerm:
    """
    Stoichiometric term: coefficient x letter (e.g., '2A').

    :param coeff: Positive integer coefficient.
    :type coeff: int
    :param letter: Single uppercase species label, e.g., 'A'.
    :type letter: str
    """

    coeff: int
    letter: str


@dataclass(frozen=True)
class Reaction:
    """
    A reaction: sum(lhs) >> sum(rhs).

    :param lhs: Left-hand side terms.
    :type lhs: Tuple[ReactionTerm, ...]
    :param rhs: Right-hand side terms.
    :type rhs: Tuple[ReactionTerm, ...]

    **Example**

    .. code-block:: python

        >>> from syndoku.Chem.reaction import Reaction

        >>> rxn = Reaction.parse("2A+H >> B")
        >>> rxn
        Reaction(
            lhs=(
                ReactionTerm(coeff=2, letter='A'),
                ReactionTerm(coeff=1, letter='H')
                ),
            rhs=(ReactionTerm(coeff=1, letter='B'),)
        )

        >>> rxn.lhs
        (ReactionTerm(coeff=2, letter='A'), ReactionTerm(coeff=1, letter='H'))

        >>> rxn.rhs
        (ReactionTerm(coeff=1, letter='B'),)

    """
    rxn_str: str
    lhs: Tuple[ReactionTerm, ...]
    rhs: Tuple[ReactionTerm, ...]

    @staticmethod
    def parse(text: str) -> "Reaction":
        """
        Parse a compact reaction string like '2A>>B', 'H+3C>>G'.

        :param text: Reaction text '...>>...'; terms separated by '+'; coeff optional (=1).
        :type text: str
        :return: Reaction object.
        :rtype: Reaction
        """
        t = text.strip().replace(" ", "")
        if ">>" not in t:
            raise ValueError(f"Bad reaction: {text}")

        l, r = t.split(">>", 1)

        return Reaction(
            rxn_str=t,
            lhs=tuple(_parse_side(l)),
            rhs=tuple(_parse_side(r)),
        )

    @property
    def arity(self) -> Tuple[int, int]:
        """
        Total number of molecules on each side, *including coefficients*.

        Example:
          lhs = (2A, B) -> n_lhs = 3
          rhs = (C,)    -> n_rhs = 1

        :return: (n_lhs, n_rhs)
        """
        n_lhs = sum(term.coeff for term in self.lhs)
        n_rhs = sum(term.coeff for term in self.rhs)
        return n_lhs, n_rhs

    @staticmethod
    def _expand_side(side: Sequence[ReactionTerm]) -> List[str]:
        """
        Expand a reaction side to a flat list of letters respecting stoichiometry.

        Example:
          side = (2A, B) -> ["A", "A", "B"]
        """
        out: List[str] = []
        for t in side:
            out.extend([t.letter] * t.coeff)
        return out

    @property
    def lhs_expanded(self) -> List[str]:
        """
        Left-hand side as a flat list of letters, respecting stoichiometry.

        Example:
          lhs = (2A, B) -> ["A", "A", "B"]
        """
        return self._expand_side(self.lhs)

    @property
    def rhs_expanded(self) -> List[str]:
        """
        Right-hand side as a flat list of letters, respecting stoichiometry.

        Example:
          rhs = (C,) -> ["C"]
        """
        return self._expand_side(self.rhs)


def _parse_side(side: str) -> Iterable[ReactionTerm]:
    if not side:
        return []
    for chunk in side.split("+"):
        k = 0
        while k < len(chunk) and chunk[k].isdigit():
            k += 1
        coeff = int(chunk[:k]) if k else 1
        if k >= len(chunk):
            raise ValueError(f"Missing letter in term '{chunk}'")
        letter = chunk[k:].upper()
        # if len(letter) != 1 or not letter.isalpha():
        #     raise ValueError(f"Expected single uppercase letter, got '{letter}'")
        yield ReactionTerm(coeff, letter)


def reaction_arity(reaction: str, include_coeff: bool = False) -> Tuple[int, int]:
    """
    Compute (n_reactants, n_products) for an abstract reaction like 'A+B>>C+D'
    or '2A+B>>C'.

    If include_coeff is False (default), each '+'-separated term counts as 1,
    regardless of coefficient (i.e. '2A' and 'A' both count as 1).
    If include_coeff is True, leading integer coefficients are summed
    (e.g. '2A+B' counts as 3 on that side).

    :param reaction: Abstract reaction string, with '>>' as arrow.
    :type reaction: str
    :param include_coeff: Whether to count stoichiometric coefficients.
    :type include_coeff: bool
    :return: Tuple (n_lhs, n_rhs)
    :rtype: Tuple[int, int]
    """
    lhs, rhs = reaction.split(">>")

    def count_side(side: str) -> int:
        n = 0
        for term in side.split("+"):
            term = term.strip()
            if not term:
                continue

            if not include_coeff:
                # Original behavior: each term counts as 1
                n += 1
            else:
                # Parse leading digits as coefficient, default to 1
                i = 0
                while i < len(term) and term[i].isdigit():
                    i += 1
                if i == 0:
                    coeff = 1
                else:
                    coeff = int(term[:i])
                n += coeff
        return n

    return count_side(lhs), count_side(rhs)


@dataclass(frozen=True)
class ReactionNetwork:
    """
    Container for a collection of Reaction objects.

    :param reactions: Tuple of Reaction instances that form the network.
    :type reactions: Tuple[Reaction, ...]
    """

    reactions: Tuple["Reaction", ...]

    @classmethod
    def from_str(cls, reactions: Iterable[str]) -> "ReactionNetwork":
        """
        Build a ReactionNetwork by parsing reaction strings.

        Example reaction strings: "2A+H>>B", "A>>B+C", ">>A" (empty lhs allowed).

        :param reactions: Iterable of reaction text strings.
        :type reactions: Iterable[str]
        :return: ReactionNetwork
        :rtype: ReactionNetwork
        """
        return cls(tuple(Reaction.parse(s) for s in reactions))

    @classmethod
    def from_rxn(cls, reactions: Iterable["Reaction"]) -> "ReactionNetwork":
        """
        Build a ReactionNetwork from existing Reaction objects.

        :param reactions: Iterable of Reaction instances.
        :type reactions: Iterable[Reaction]
        :return: ReactionNetwork
        """
        return cls(tuple(reactions))

    @property
    def species(self) -> Tuple[str, ...]:
        """
        Return sorted tuple of unique species (single-letter labels) appearing
        in the network (lhs or rhs).

        :return: tuple of species letters (e.g., ('A', 'B', 'C'))
        :rtype: Tuple[str, ...]
        """
        s = set()
        for rxn in self.reactions:
            for term in rxn.lhs:
                s.add(term.letter)
            for term in rxn.rhs:
                s.add(term.letter)
        return tuple(sorted(s))

    def stoichiometric_matrix(
        self, species_order: Sequence[str] | None = None
    ) -> List[List[int]]:
        """
        Compute stoichiometric matrix as a list-of-lists.

        Rows correspond to species (in `species_order` or computed order),
        columns correspond to reactions in the stored order.

        Each matrix entry is: (coef_on_rhs) - (coef_on_lhs).

        :param species_order: Optional sequence specifying row order. If None,
                              uses `self.species`.
        :type species_order: Sequence[str] | None
        :return: stoichiometric matrix (rows=species, cols=reactions)
        :rtype: List[List[int]]
        """
        if species_order is None:
            species_order = self.species
        else:
            # ensure uppercase single-letter species (no validation beyond that)
            species_order = tuple(str(s).upper() for s in species_order)
            missing = set(self.species) - set(species_order)
            if missing:
                raise ValueError(
                    "species_order is missing species referenced by the reactions: "
                    f"{sorted(missing)}"
                )

        # map species -> row index
        idx = {s: i for i, s in enumerate(species_order)}
        # initialize matrix rows x cols
        rows = len(species_order)
        cols = len(self.reactions)
        S = np.zeros((rows, cols), dtype=int)

        for j, rxn in enumerate(self.reactions):
            for term in rxn.rhs:
                i = idx.get(term.letter)
                S[i, j] += int(term.coeff)
            for term in rxn.lhs:
                i = idx.get(term.letter)
                S[i, j] -= int(term.coeff)

        return S

    def __len__(self) -> int:
        """Number of reactions in the network."""
        return len(self.reactions)

    def __iter__(self):
        """Iterate over Reaction objects in stored order."""
        return iter(self.reactions)
