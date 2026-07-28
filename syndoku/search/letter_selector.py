from __future__ import annotations

import logging
from collections import Counter, defaultdict
from typing import Dict, FrozenSet, List, NamedTuple, Set, Tuple

from ..models.problem import Problem
from ..models.domain import Domain
from ..chem.conservation_law import ConservationLaw, ConservationLawFinder

logger = logging.getLogger(__name__)


class _SelectionKey(NamedTuple):
    """Lexicographic key used to rank one unassigned letter."""

    domain_size: int
    neg_completion_gain: int
    neg_io_bonus: int
    letter: str


class _ReactionInfo(NamedTuple):
    """Letter sets needed by the completion-gain heuristic."""

    letters: FrozenSet[str]
    lhs: FrozenSet[str]
    rhs: FrozenSet[str]


class LetterSelector:
    """
    Graph-aware heuristic for choosing the next letter to assign.

    The selector ranks unassigned letters over the complete problem.

    Priority order:

    1. MRV, i.e. smallest domain
    2. reaction completion gain
    3. isomer/oligomer group bonus
    4. alphabetical order

    IO group bonus
    --------------
    Conservation-law isomer and oligomer relations are represented by
    ``IOGroup`` objects.

    Same-level members are isomers. Cross-level members are oligomer-like
    formula-scale relations. This selector gives a bonus to letters that
    participate in these compressed groups.
    """

    def __init__(
        self,
        problem: Problem,
        domain: Domain,
        use_io_bonus: bool = True,
        max_level: int = 12,
    ) -> None:
        """
        Initialize the selector.

        :param problem: Problem instance.
        :type problem: Problem
        :param domain: Current domain object.
        :type domain: Domain
        :param use_io_bonus: Whether to use conservation-law IO-group
            membership as a letter-selection bonus.
        :type use_io_bonus: bool
        :param max_level: Maximum formula-scale level accepted when the
            conservation law must be built lazily.
        :type max_level: int
        """
        self._problem = problem
        self._domain = domain
        self._use_io_bonus = bool(use_io_bonus)
        self._max_level = int(max_level)

        # One-side completion helps partial-information searches prioritize
        # reactions whose known side can immediately drive template inference.
        self._use_side_completion_gain: bool = bool(
            getattr(self._problem, "infer_missing_species", False)
        )

        self._reactions: List[_ReactionInfo] = []
        self._incident: Dict[str, List[int]] = defaultdict(list)
        self._io_bonus: Dict[str, int] = Counter()

        self._build_reaction_index()
        self._build_io_bonus()

        logger.debug(
            "Letter selector initialized | letters=%d reactions=%d "
            "io_bonus_enabled=%s io_bonus_letters=%d "
            "side_completion_enabled=%s",
            len(problem.letters),
            len(self._reactions),
            self._use_io_bonus,
            sum(bool(value) for value in self._io_bonus.values()),
            self._use_side_completion_gain,
        )

    def _build_reaction_index(self) -> None:
        """Build immutable reaction-letter data and the incidence index."""
        for i, rx in enumerate(self._problem.reactions):
            lhs = frozenset(str(term.letter) for term in rx.lhs)
            rhs = frozenset(str(term.letter) for term in rx.rhs)
            involved = lhs | rhs

            self._reactions.append(
                _ReactionInfo(
                    letters=involved,
                    lhs=lhs,
                    rhs=rhs,
                )
            )

            for letter in involved:
                self._incident[letter].append(i)

    def _get_conservation_law(self) -> ConservationLaw:
        """
        Return the conservation law associated with the current problem.

        If ``problem.conservation_law`` already exists, it is reused.
        Otherwise, the law is computed lazily from the reaction network and
        cached back on the problem object when possible.
        """
        law = getattr(self._problem, "conservation_law", None)

        if law is not None:
            return law

        law = ConservationLawFinder.from_problem(
            self._problem,
            max_level=self._max_level,
        )

        try:
            setattr(self._problem, "conservation_law", law)
        except Exception:
            logger.debug(
                "Could not cache conservation law on problem",
                exc_info=True,
            )

        return law

    @staticmethod
    def _group_level_map(group: object) -> Dict[str, int]:
        """
        Build ``letter -> level`` for one IOGroup.
        """
        return {
            str(letter): int(level)
            for level, members in getattr(group, "levels", ())
            for letter in members
        }

    def _build_io_bonus(self) -> None:
        """
        Build reaction-local IO bonuses.

        A reaction contributes IO bonus only to the subset of reaction letters
        that are also members of the same IOGroup.

        Bonus rule:

        - same-level local IO relation: +6
        - cross-level local IO relation: +5
        """
        if not self._use_io_bonus:
            return

        try:
            law = self._get_conservation_law()
        except Exception:
            logger.warning(
                "Could not build conservation-law IO bonuses",
                exc_info=True,
            )
            return

        io_groups = tuple(
            getattr(
                law,
                "io_groups",
                getattr(law, "scale_groups", ()),
            )
        )

        group_level_maps: List[Tuple[FrozenSet[str], Dict[str, int]]] = []
        for group in io_groups:
            level_map = self._group_level_map(group)
            group_level_maps.append((frozenset(level_map), level_map))

        for reaction in self._reactions:
            involved = reaction.letters
            if len(involved) < 2:
                continue

            for group_letters, level_map in group_level_maps:
                overlap = involved & group_letters

                # Only give bonus if at least two letters in this reaction
                # are also in the same IOGroup.
                if len(overlap) < 2:
                    continue

                levels = {
                    int(level_map[letter])
                    for letter in overlap
                }

                # Same level means isomer-like.
                # Different levels means oligomer-like / formula-scale-like.
                bonus = 6 if len(levels) == 1 else 5

                for letter in overlap:
                    self._io_bonus[letter] += bonus

        logger.debug(
            "IO bonuses built | groups=%d bonuses=%s",
            len(io_groups),
            dict(self._io_bonus),
        )

    def _completion_gain(
        self,
        unassigned: Set[str],
        letter: str,
    ) -> int:
        """
        Estimate how useful assigning a letter is for completing reactions.

        Base behavior:

        - reaction becomes fully complete: +3
        - reaction becomes almost complete: +1

        In inference / missing-species mode only:

        - one reaction side becomes complete: +2
        """
        gain_full = 0
        gain_near = 0
        gain_side = 0

        before = {str(value) for value in unassigned}
        after = set(before)
        after.discard(str(letter))

        for ridx in self._incident.get(letter, []):
            reaction = self._reactions[ridx]
            remaining_after = len(reaction.letters & after)

            if remaining_after == 0:
                gain_full += 1
            elif remaining_after == 1:
                gain_near += 1

            if self._use_side_completion_gain:
                lhs_before = len(reaction.lhs & before)
                rhs_before = len(reaction.rhs & before)

                lhs_after = len(reaction.lhs & after)
                rhs_after = len(reaction.rhs & after)

                lhs_became_complete = lhs_before > 0 and lhs_after == 0
                rhs_became_complete = rhs_before > 0 and rhs_after == 0

                # Avoid over-counting if the whole reaction is complete.
                if remaining_after > 0 and (
                    lhs_became_complete or rhs_became_complete
                ):
                    gain_side += 1

        return 3 * gain_full + gain_near + 2 * gain_side

    def next_letter(
        self,
        unassigned: Set[str],
    ) -> str:
        """
        Select the next letter to assign.

        :param unassigned: Set of currently unassigned letters.
        :type unassigned: Set[str]
        :return: Selected letter.
        :rtype: str
        :raises ValueError: If ``unassigned`` is empty.
        """
        if not unassigned:
            raise ValueError("next_letter called with empty unassigned set.")

        remaining = {str(letter) for letter in unassigned}

        logger.debug(
            "Letter selection started | unassigned=%s",
            sorted(remaining),
        )

        scored: List[_SelectionKey] = []
        for letter in sorted(remaining):
            domain_size = int(self._domain.letter_size(letter))
            completion_gain = int(self._completion_gain(remaining, letter))
            io_bonus = int(self._io_bonus.get(letter, 0))
            key = _SelectionKey(
                domain_size=domain_size,
                neg_completion_gain=-completion_gain,
                neg_io_bonus=-io_bonus,
                letter=letter,
            )
            scored.append(key)

            logger.debug(
                "Letter score | key=%s",
                key,
            )

        ranked = sorted(scored)
        chosen_key = ranked[0]
        logger.debug(
            "Letter ranking | chosen=%s chosen_key=%s top=%s",
            chosen_key.letter,
            chosen_key,
            ranked[:10],
        )
        return chosen_key.letter
