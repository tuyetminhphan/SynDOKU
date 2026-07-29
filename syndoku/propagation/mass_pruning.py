"""Implementation helpers for :mod:`syndoku.propagation.mass_pruning`."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
from collections import Counter


from .mass_index import (
    MassIndex,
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

    def __init__(self, *, mass_scale: int, unknown_token: str = "__UNKNOWN__") -> None:
        """
        Initialize the propagator.

        :param mass_scale: Integer mass quantization scale.
        :type mass_scale: int
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        """
        self.mass_scale = int(mass_scale)
        self.unknown_token = str(unknown_token)

    @staticmethod
    def _collapse_terms(terms: Iterable[Any]) -> Dict[str, int]:
        """
        Collapse repeated letters by summing stoichiometric coefficients.

        :param terms: Iterable of reaction terms.
        :type terms: Iterable[Any]
        :return: Mapping from letter to total coefficient.
        :rtype: Dict[str, int]
        """
        d: Dict[str, int] = Counter()
        for t in terms:
            d[str(t.letter)] += int(t.coeff)
        return dict(d)

    @staticmethod
    def _ceil_div(a: int, b: int) -> int:
        """
        Integer ceil division for positive divisor.

        :param a: Numerator.
        :type a: int
        :param b: Positive divisor.
        :type b: int
        :return: ``ceil(a / b)``.
        :rtype: int
        """
        return (a + b - 1) // b

    def prune(  # noqa: C901
        self,
        rxn: Any,
        *,
        domains: Dict[str, List[str]],
        assigned: Mapping[str, str],
        candidate_mass: Mapping[str, Optional[int]],
        mass_index: MassIndex,
    ) -> Tuple[Dict[str, List[str]], bool]:
        """
        Apply mass bound-consistency pruning to a reaction.

        If any required assigned/domain mass is unknown, pruning becomes
        conservative and may skip tightening.

        :param rxn: Reaction object.
        :type rxn: Any
        :param domains: Current working domains.
        :type domains: Dict[str, List[str]]
        :param assigned: Current partial assignment.
        :type assigned: Mapping[str, str]
        :param candidate_mass: Mapping from candidate ID to quantized mass or
            ``None``.
        :type candidate_mass: Mapping[str, Optional[int]]
        :param mass_index: Per-letter mass index.
        :type mass_index: MassIndex
        :return: ``(updates, contradiction)``.
        :rtype: Tuple[Dict[str, List[str]], bool]
        """
        lhs = self._collapse_terms(rxn.lhs)
        rhs = self._collapse_terms(rxn.rhs)
        involved = set(lhs) | set(rhs)
        if not involved:
            return {}, False

        minL, maxL = range_sum_min_max(
            lhs,
            assigned=assigned,
            domains=domains,
            candidate_mass=candidate_mass,
            unknown_token=self.unknown_token,
        )
        minR, maxR = range_sum_min_max(
            rhs,
            assigned=assigned,
            domains=domains,
            candidate_mass=candidate_mass,
            unknown_token=self.unknown_token,
        )
        if minL is None or minR is None:
            return {}, False

        if int(maxL) < int(minR) or int(maxR) < int(minL):
            return {L: [] for L in involved if L in domains}, True

        updates: Dict[str, List[str]] = {}

        def sum_excluding(
            side: Dict[str, int],
            exclude: str,
        ) -> Tuple[Optional[int], Optional[int]]:
            """Perform the sum excluding operation.

            :param side: Value for ``side``.
            :type side: Dict[str, int]
            :param exclude: Value for ``exclude``.
            :type exclude: str
            :return: Result of the operation.
            :rtype: Tuple[Optional[int], Optional[int]]
            """
            side2 = {k: v for k, v in side.items() if k != exclude}
            return range_sum_min_max(
                side2,
                assigned=assigned,
                domains=domains,
                candidate_mass=candidate_mass,
                unknown_token=self.unknown_token,
            )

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

            kept = keep_between(entry, lo, hi)
            if len(kept) < len(domains.get(X, [])):
                updates[X] = kept

        return updates, False
