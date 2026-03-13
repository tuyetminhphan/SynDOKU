from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple
from collections import Counter, defaultdict
from fractions import Fraction


@dataclass(frozen=True)
class IsomerPattern:
    """
    Single-to-single with equal coefficients: ``a*A -> a*B``.

    :param a: Letter on one side.
    :type a: str
    :param b: Letter on the other side.
    :type b: str
    :param coeff: Shared stoichiometric coefficient.
    :type coeff: int
    """

    a: str
    b: str
    coeff: int = 1


@dataclass(frozen=True)
class OligomerPattern:
    """
    Oligomerization pattern: ``n*X -> Y`` (or reverse), with ``n > 1`` and
    ``X != Y``.

    :param monomer: Repeated monomer letter.
    :type monomer: str
    :param product: Product letter.
    :type product: str
    :param multiplicity: Oligomerization multiplicity.
    :type multiplicity: int
    """

    monomer: str
    product: str
    multiplicity: int


@dataclass(frozen=True)
class SplitMergePattern:
    """
    Split/merge pattern with one distinct letter on one side and two or more
    distinct letters on the other side.

    Normalized form:

    .. math::

        a A \\rightleftharpoons \\sum_i b_i P_i

    regardless of the original reaction direction.

    Examples include:

    - ``A >> B + C``
    - ``A >> B + C + D``
    - ``A >> 2B + C + 3D``
    - ``B + C + D >> A``

    :param whole: Single-letter side.
    :type whole: str
    :param whole_coeff: Stoichiometric coefficient of ``whole``.
    :type whole_coeff: int
    :param parts: Tuple of ``(letter, coeff)`` pairs on the multi-letter side.
    :type parts: Tuple[Tuple[str, int], ...]
    """

    whole: str
    whole_coeff: int
    parts: Tuple[Tuple[str, int], ...]


@dataclass(frozen=True)
class OtherPattern:
    pass


class PatternDetector:
    @staticmethod
    def detect(reaction: Any) -> Any:
        lhs = [(t.letter, int(t.coeff)) for t in reaction.lhs]
        rhs = [(t.letter, int(t.coeff)) for t in reaction.rhs]

        def collapse(terms: Iterable[Tuple[str, int]]) -> List[Tuple[str, int]]:
            counts: Dict[str, int] = Counter()
            for letter, coeff in terms:
                counts[str(letter)] += int(coeff)
            return list(counts.items())

        lhs = collapse(lhs)
        rhs = collapse(rhs)

        # isomer-like
        if len(lhs) == 1 and len(rhs) == 1:
            la, ca = lhs[0]
            lb, cb = rhs[0]
            if ca == cb:
                return IsomerPattern(a=la, b=lb, coeff=ca)

        # oligomer-like (two letters total)
        letters = set([l for l, _ in lhs] + [l for l, _ in rhs])
        if len(letters) == 2:

            def match(side_from, side_to):
                if len(side_from) == 1 and len(side_to) == 1:
                    lf, cf = side_from[0]
                    lt, ct = side_to[0]
                    if cf > 1 and ct == 1 and lf != lt:
                        return OligomerPattern(monomer=lf, product=lt, multiplicity=cf)
                return None

            p = match(lhs, rhs) or match(rhs, lhs)
            if p:
                return p

        # split/merge-like: a*A <=> sum_i b_i*P_i
        def match_split_merge(
            side_one: List[Tuple[str, int]],
            side_many: List[Tuple[str, int]],
        ) -> SplitMergePattern | None:
            if len(side_one) == 1 and len(side_many) >= 2:
                (whole, whole_coeff) = side_one[0]
                parts = tuple(
                    (str(letter), int(coeff))
                    for letter, coeff in sorted(side_many, key=lambda x: x[0])
                )

                # all letters must be distinct and different from the whole
                letters = [p[0] for p in parts]
                if whole in letters:
                    return None
                if len(set(letters)) != len(letters):
                    return None

                return SplitMergePattern(
                    whole=str(whole),
                    whole_coeff=int(whole_coeff),
                    parts=parts,
                )
            return None

        p = match_split_merge(lhs, rhs) or match_split_merge(rhs, lhs)
        if p:
            return p

        return OtherPattern()
