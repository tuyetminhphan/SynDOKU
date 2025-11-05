from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Tuple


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
        return Reaction(tuple(_parse_side(l)), tuple(_parse_side(r)))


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
        if len(letter) != 1 or not letter.isalpha():
            raise ValueError(f"Expected single uppercase letter, got '{letter}'")
        yield ReactionTerm(coeff, letter)
