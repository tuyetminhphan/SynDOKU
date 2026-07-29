"""Implementation helpers for :mod:`syndoku.validation.atom_balance`."""

from __future__ import annotations

from typing import Mapping, Optional, List, Sequence

from .base import Constraint
from ..chem.reaction import Reaction, ReactionTerm
from ..chem.formula import HillFormula
from ..utils.trace import PruningTrace


class AtomBalance(Constraint):
    """
    Element-wise conservation across each reaction.

    :param name: Name label (default 'AtomBalance').
    :type name: str

    **Example**

    .. code-block:: python

        >>> from syndoku.validation.atom_balance import AtomBalance
        >>> from syndoku.chem.formula import parse_hill
        >>> rxn = Reaction.parse("2A+B >> 2C")
        >>> assignment = {
        ...     "A": parse_hill("H2"),
        ...     "B": parse_hill("O2"),
        ...     "C": parse_hill("H2O"),
        ... }
        >>> ab = AtomBalance()
        >>> ab.check(rxn, assignment)
        True

    """

    name = "AtomBalance"

    def __init__(self) -> None:
        """Initialize the instance.

        :return: Result of the operation.
        :rtype: None
        """
        self.last_traces: List[PruningTrace] = []

    @staticmethod
    def _sum_side(
        side: Sequence[ReactionTerm], assignment: Mapping[str, HillFormula]
    ) -> dict[str, int]:
        """Perform the internal sum side operation.

        :param side: Value for ``side``.
        :type side: Sequence[ReactionTerm]
        :param assignment: Value for ``assignment``.
        :type assignment: Mapping[str, HillFormula]
        :return: Result of the operation.
        :rtype: dict[str, int]
        """
        totals: dict[str, int] = {}
        for t in side:
            f = assignment[t.letter]
            for el, n in f.elements.items():
                totals[el] = totals.get(el, 0) + t.coeff * n
        return totals

    def check(
        self,
        reaction: Reaction,
        assignment: Mapping[str, HillFormula],
        *,
        traces: bool = False,
        depth: Optional[int] = None,
    ) -> bool:
        """Perform the check operation.

        :param reaction: Value for ``reaction``.
        :type reaction: Reaction
        :param assignment: Value for ``assignment``.
        :type assignment: Mapping[str, HillFormula]
        :param traces: Value for ``traces``.
        :type traces: bool
        :param depth: Value for ``depth``.
        :type depth: Optional[int]
        :return: Result of the operation.
        :rtype: bool
        """
        if traces:
            self.last_traces = []

        left = self._sum_side(reaction.lhs, assignment)
        right = self._sum_side(reaction.rhs, assignment)

        # ensure identical keys and counts
        keys = set(left) | set(right)
        result = all(left.get(k, 0) == right.get(k, 0) for k in keys)

        if traces:
            imbalance = {
                k: {
                    "lhs": left.get(k, 0),
                    "rhs": right.get(k, 0),
                    "delta_lhs_minus_rhs": left.get(k, 0) - right.get(k, 0),
                }
                for k in sorted(keys)
                if left.get(k, 0) != right.get(k, 0)
            }

            self.last_traces.append(
                PruningTrace.exact(
                    event="atom_balance_passed" if result else "atom_balance_failed",
                    reaction=reaction,
                    constraint=self.name,
                    assignment={
                        str(letter): str(formula)
                        for letter, formula in assignment.items()
                    },
                    result=result,
                    depth=depth,
                    reason=None if result else "left and right element counts differ",
                    meta={
                        "left": left,
                        "right": right,
                        "imbalance": imbalance,
                    },
                )
            )

        return result
