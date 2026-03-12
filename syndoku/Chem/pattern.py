from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple
from collections import Counter, defaultdict
from fractions import Fraction


@dataclass(frozen=True)
class IsomerPattern:
    """Single-to-single with equal coefficients: a*A -> a*B."""

    a: str
    b: str
    coeff: int = 1


@dataclass(frozen=True)
class OligomerPattern:
    """Oligomerization: n*X -> Y (or reverse), n>1 and X!=Y."""

    monomer: str
    product: str
    multiplicity: int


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

        return OtherPattern()
