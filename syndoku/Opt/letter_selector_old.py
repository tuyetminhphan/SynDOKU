import logging
from typing import Dict, Set

from .problem import Problem
from ..Domain.domain import Domain
from collections import Counter


logger = logging.getLogger("syndoku.letter_selector")


class LetterSelector:
    """
    Heuristic for choosing the next letter to assign.

    Priority order:
    1. MRV (smaller domain first)
    2. Reaction convergence (letters appearing as products / single-side)
    3. Reaction frequency
    4. Alphabetical (deterministic)
    """

    def __init__(
        self,
        problem: Problem,
        domain: Domain,
        use_frequency: bool = True,
    ) -> None:
        self._domain = domain
        self._use_frequency = bool(use_frequency)

        # reaction frequency
        self._freq = problem.letter_frequencies(weight_by_coeff=False)


    def next_letter(self, unassigned: Set[str]) -> str:
        """
        Pick the next letter from `unassigned` according to the heuristic.
        """
        if not unassigned:
            raise ValueError("next_letter called with empty unassigned set.")

        scored = []

        for letter in unassigned:
            dom_vals = list(self._domain[letter])
            dom_size = self._domain.letter_size(letter)
            freq = self._freq.get(letter, 0) if self._use_frequency else 0

            key = (dom_size, -freq, letter)
            scored.append((key, letter))

            logger.debug(
                "Letter %s | domain(size=%d, values=%s) | freq=%d | key=%s",
                letter,
                dom_size,
                dom_vals,
                freq,
                key,
            )


        chosen = min(scored, key=lambda x: x[0])[1]

        logger.debug(
            "Selected letter %s among %s",
            chosen,
            sorted(unassigned),
        )

        return chosen
