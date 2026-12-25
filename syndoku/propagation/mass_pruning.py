"""Prune candidate domains using molecular-mass bounds."""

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
      sum_LHS(coeff*mass(entity label)) == sum_RHS(coeff*mass(entity label))

    It uses only per-entity mass ranges induced by current domains and performs:
      - infeasibility check via side interval overlap
      - per-variable tightening via interval algebra

    Notes:
      - Unknown-mass candidates are kept conservatively.
      - If an entity label has no known masses in its domain, the reaction is skipped.
    """

    def __init__(self, *, mass_scale: int, unknown_token: str = "__UNKNOWN__") -> None:
        """
        Initialize the propagator.

        :param mass_scale: Integer mass quantization scale.
        :param unknown_token: Special token representing an unknown entity.
        """
        self.mass_scale = int(mass_scale)
        self.unknown_token = str(unknown_token)

    @staticmethod
    def _collapse_terms(terms: Iterable[Any]) -> Dict[str, int]:
        """
        Collapse repeated entity labels by summing stoichiometric coefficients.

        :param terms: Iterable of reaction terms.
        :return: Mapping from entity label to total coefficient.
        """
        d: Dict[str, int] = Counter()
        for t in terms:
            d[str(t.entity_label)] += int(t.coeff)
        return dict(d)

    @staticmethod
    def _ceil_div(a: int, b: int) -> int:
        """
        Integer ceil division for positive divisor.

        :param a: Numerator.
        :param b: Positive divisor.
        :return: ``ceil(a / b)``.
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
        :param domains: Current working domains.
        :param assigned: Current partial assignment.
        :param candidate_mass: Mapping from candidate ID to quantized mass or
            ``None``.
        :param mass_index: Per-entity label mass index.
        :return: ``(updates, contradiction)``.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.propagation.mass_pruning import MassConstraintPropagator
            >>> from syndoku.chem.reaction import Reaction
            >>> from syndoku.propagation.mass_index import build_mass_index
            >>> reaction = Reaction.parse("2A>>B")
            >>> domains = {"A": ["H2"], "B": ["H2", "H4"]}
            >>> masses = {"H2": 2, "H4": 4}
            >>> index = build_mass_index(domains, masses)
            >>> propagator = MassConstraintPropagator(mass_scale=1)
            >>> propagator.prune(
            ...     reaction, domains=domains, assigned={"A": "H2"},
            ...     candidate_mass=masses, mass_index=index,
            ... )
            ({'B': ['H4']}, False)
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
