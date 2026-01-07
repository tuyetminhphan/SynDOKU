from typing import Set

from .problem import Problem
from .domain import Domain


class LetterSelector:
    """
    Heuristic for choosing the next letter to assign.

    Primary key:  domain size (smaller first, MRV).
    Optional:     reaction frequency (higher first) if `use_frequency=True`.
    Last:        alphabetical order (for determinism).
    """

    def __init__(
        self,
        problem: Problem,
        domain: Domain,
        use_frequency: bool = True,
    ) -> None:
        """
        :param problem: SynDOKU problem instance.
        :type problem: Problem
        :param domain: Current domain object.
        :type domain: Domain
        :param use_frequency: If True, use reaction frequency as a tiebreaker.
        :type use_frequency: bool
        """
        self._domain = domain
        self._use_frequency = bool(use_frequency)
        # Precompute frequencies (unweighted by coeff)
        self._freq = problem.letter_frequencies(weight_by_coeff=False)

    def next_letter(self, unassigned: Set[str]) -> str:
        """
        Pick the next letter from `unassigned` according to the heuristic.

        :param unassigned: Letters that are not yet assigned.
        :type unassigned: Set[str]
        :return: Selected letter.
        :rtype: str
        """
        if not unassigned:
            raise ValueError("next_letter called with empty unassigned set.")

        def key(letter: str):
            dom_size = self._domain.letter_size(letter)
            freq = self._freq.get(letter, 0) if self._use_frequency else 0
            # MRV: smaller domain size first
            # frequency (optional): larger freq first -> use negative
            # final tiebreak: alphabetical
            return (dom_size, -freq, letter)

        return min(unassigned, key=key)
