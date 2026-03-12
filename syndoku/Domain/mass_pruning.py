from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple
from collections import Counter, defaultdict
from fractions import Fraction

from ..Chem.pattern import IsomerPattern, OligomerPattern, OtherPattern, PatternDetector

from .mass_index import (
    MassIndex,
    # MassIndexCache,
    keep_between,
    range_sum_min_max,
)


class MassConstraintPropagator:
    """
    General bound-consistency propagator for stoichiometric mass equalities.

    For each reaction:
      sum_LHS(coeff*mass(letter)) == sum_RHS(coeff*mass(letter))

    It uses only per-letter mass ranges induced by current domains and performs:
      - infeasibility check via side interval overlap
      - per-variable tightening via interval algebra

    Notes:
      - Unknown-mass candidates are kept conservatively.
      - If a letter has no known masses in its domain, the reaction is skipped.
    """

    def __init__(self, *, mass_scale: int) -> None:
        self.mass_scale = int(mass_scale)

    @staticmethod
    def _collapse_terms(terms: Iterable[Any]) -> Dict[str, int]:
        d: Dict[str, int] = Counter()
        for t in terms:
            d[str(t.letter)] += int(t.coeff)
        return dict(d)

    @staticmethod
    def _ceil_div(a: int, b: int) -> int:
        # ceil(a/b) for b>0
        return (a + b - 1) // b

    def prune(
        self,
        rxn: Any,
        *,
        domains: Dict[str, List[str]],
        assigned: Mapping[str, str],
        candidate_mass: Mapping[str, Optional[int]],
        mass_index: MassIndex,
    ) -> Tuple[Dict[str, List[str]], bool]:
        """
        Returns (updates, contradiction).
        """
        lhs = self._collapse_terms(rxn.lhs)
        rhs = self._collapse_terms(rxn.rhs)
        involved = set(lhs) | set(rhs)
        if not involved:
            return {}, False

        minL, maxL = range_sum_min_max(
            lhs, assigned=assigned, domains=domains, candidate_mass=candidate_mass
        )
        minR, maxR = range_sum_min_max(
            rhs, assigned=assigned, domains=domains, candidate_mass=candidate_mass
        )
        if minL is None or minR is None:
            return {}, False

        # infeasible if side intervals disjoint
        if int(maxL) < int(minR) or int(maxR) < int(minL):
            return {L: [] for L in involved if L in domains}, True

        updates: Dict[str, List[str]] = {}

        # helper to compute min/max sum excluding one variable
        def sum_excluding(
            side: Dict[str, int], exclude: str
        ) -> Tuple[Optional[int], Optional[int]]:
            side2 = {k: v for k, v in side.items() if k != exclude}
            return range_sum_min_max(
                side2, assigned=assigned, domains=domains, candidate_mass=candidate_mass
            )

        # tighten each variable (bound consistency)
        for X in sorted(involved):
            if X in assigned:
                continue

            if X in lhs:
                a = int(lhs[X])
                if a <= 0:
                    continue
                minLx, maxLx = sum_excluding(lhs, X)
                if minLx is None:
                    continue
                # a*mX = RHS - LHS_other
                diff_min = int(minR) - int(maxLx)
                diff_max = int(maxR) - int(minLx)
                lo = (
                    self._ceil_div(diff_min, a)
                    if diff_min >= 0
                    else -((-diff_min) // a)
                )
                hi = diff_max // a
            else:
                b = int(rhs[X])
                if b <= 0:
                    continue
                minRx, maxRx = sum_excluding(rhs, X)
                if minRx is None:
                    continue
                # b*mX = LHS - RHS_other
                diff_min = int(minL) - int(maxRx)
                diff_max = int(maxL) - int(minRx)
                lo = (
                    self._ceil_div(diff_min, b)
                    if diff_min >= 0
                    else -((-diff_min) // b)
                )
                hi = diff_max // b

            entry = mass_index.get(X)
            if entry is None:
                continue

            # prune by mass interval
            kept = keep_between(entry, lo, hi)
            if len(kept) < len(domains.get(X, [])):
                updates[X] = kept

        return updates, False
