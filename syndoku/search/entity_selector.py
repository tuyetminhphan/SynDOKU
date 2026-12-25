"""Select the next abstract entity during backtracking."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from typing import Dict, FrozenSet, List, NamedTuple, Set, Tuple

from ..models.problem import Problem
from ..models.domain import Domain
from ..chem.conservation_law import ConservationLaw, ConservationLawFinder

logger = logging.getLogger(__name__)


class _SelectionKey(NamedTuple):
    """Lexicographic key used to rank one unassigned entity label."""

    domain_size: int
    neg_completion_gain: int
    neg_io_bonus: int
    entity_label: str


class _ReactionInfo(NamedTuple):
    """Entity label sets needed by the completion-gain heuristic."""

    entity_labels: FrozenSet[str]
    lhs: FrozenSet[str]
    rhs: FrozenSet[str]


class EntitySelector:
    """
    Graph-aware heuristic for choosing the next entity label to assign.

    The selector ranks unassigned entity labels over the complete problem.

    Priority order:

    1. MRV, i.e. smallest domain
    2. reaction completion gain
    3. isomer/oligomer group bonus
    4. alphabetical order

    Conservation-law isomer and oligomer relations are represented by
    ``IOGroup`` objects.

    Same-level members are isomers. Cross-level members are oligomer-like
    formula-scale relations. This selector gives a bonus to entity labels that
    participate in these compressed groups.
    """

    def __init__(
        self,
        problem: Problem,
        domain: Domain,
        use_io_bonus: bool = True,
        max_level: int = 12,
        conservation_law: ConservationLaw | None = None,
        use_side_completion_gain: bool = True,
    ) -> None:
        """
        Initialize the selector.

        :param problem: Problem whose reactions and candidate library are used for ranking.
        :param domain: Current candidate domains. Their sizes determine the primary ranking.
        :param use_io_bonus: Whether to use conservation-law IO-group
            membership as an entity-selection bonus.
        :param max_level: Maximum formula-scale level accepted when the
            conservation law must be built lazily.
        :param conservation_law: Previously computed conservation law to reuse for IO groups.
        :param use_side_completion_gain: Reward assignments that complete one
            reaction side, in addition to those that help complete a full reaction.
        """
        self._problem = problem
        self._domain = domain
        self._use_io_bonus = bool(use_io_bonus)
        self._max_level = int(max_level)
        self._conservation_law = conservation_law

        self._use_side_completion_gain = bool(use_side_completion_gain)

        self._reactions: List[_ReactionInfo] = []
        self._incident: Dict[str, List[int]] = defaultdict(list)
        self._io_bonus: Dict[str, int] = Counter()

        self._build_reaction_index()
        self._build_io_bonus()

        logger.debug(
            "Entity label selector initialized | entity_labels=%d reactions=%d "
            "io_bonus_enabled=%s io_bonus_entity_labels=%d "
            "side_completion_enabled=%s",
            len(problem.entities),
            len(self._reactions),
            self._use_io_bonus,
            sum(bool(value) for value in self._io_bonus.values()),
            self._use_side_completion_gain,
        )

    def _build_reaction_index(self) -> None:
        """Build immutable reaction and entity data and the incidence index."""
        for i, rx in enumerate(self._problem.network):
            lhs = frozenset(str(term.entity_label) for term in rx.lhs)
            rhs = frozenset(str(term.entity_label) for term in rx.rhs)
            involved = lhs | rhs

            self._reactions.append(
                _ReactionInfo(
                    entity_labels=involved,
                    lhs=lhs,
                    rhs=rhs,
                )
            )

            for entity_label in involved:
                self._incident[entity_label].append(i)

    def _get_conservation_law(self) -> ConservationLaw:
        """
        Return the conservation law associated with the current problem.

        Reuse the supplied analysis when available; otherwise compute the law
        locally without mutating the problem specification.
        """
        law = self._conservation_law

        if law is not None:
            return law

        law = ConservationLawFinder.from_problem(
            self._problem,
            max_level=self._max_level,
        )

        self._conservation_law = law
        return law

    @staticmethod
    def _group_level_map(group: object) -> Dict[str, int]:
        """
        Build ``entity_label -> level`` for one IOGroup.
        """
        return {
            str(entity_label): int(level)
            for level, members in getattr(group, "levels", ())
            for entity_label in members
        }

    def _build_io_bonus(self) -> None:
        """
        Build reaction-local IO bonuses.

        A reaction contributes IO bonus only to the subset of reaction entity labels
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
            involved = reaction.entity_labels
            if len(involved) < 2:
                continue

            for group_entity_labels, level_map in group_level_maps:
                overlap = involved & group_entity_labels

                # Only give bonus if at least two entity_labels in this reaction
                # are also in the same IOGroup.
                if len(overlap) < 2:
                    continue

                levels = {int(level_map[entity_label]) for entity_label in overlap}

                # Same level means isomer-like.
                # Different levels means oligomer-like / formula-scale-like.
                bonus = 6 if len(levels) == 1 else 5

                for entity_label in overlap:
                    self._io_bonus[entity_label] += bonus

        logger.debug(
            "IO bonuses built | groups=%d bonuses=%s",
            len(io_groups),
            dict(self._io_bonus),
        )

    def _completion_gain(
        self,
        unassigned: Set[str],
        entity_label: str,
    ) -> int:
        """
        Estimate how useful assigning an entity label is for completing reactions.

        Base behavior:

        - reaction becomes fully complete: +3
        - reaction becomes almost complete: +1

        In inference / missing-entities mode only:

        - one reaction side becomes complete: +2
        """
        gain_full = 0
        gain_near = 0
        gain_side = 0

        before = {str(value) for value in unassigned}
        after = set(before)
        after.discard(str(entity_label))

        for ridx in self._incident.get(entity_label, []):
            reaction = self._reactions[ridx]
            remaining_after = len(reaction.entity_labels & after)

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
                if remaining_after > 0 and (lhs_became_complete or rhs_became_complete):
                    gain_side += 1

        return 3 * gain_full + gain_near + 2 * gain_side

    def next_entity_label(
        self,
        unassigned: Set[str],
    ) -> str:
        """
        Select the next entity label to assign.

        :param unassigned: Set of currently unassigned entity labels.
        :return: Selected entity label.
        :raises ValueError: If ``unassigned`` is empty.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models import Domain, ProblemBuilder
            >>> from syndoku.search.entity_selector import EntitySelector
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"], molecular_formulas=["H2", "H4"]
            ... )
            >>> domain = Domain.from_mapping({"A": ["H2", "H4"], "B": ["H4"]})
            >>> selector = EntitySelector(problem, domain)
            >>> selector.next_entity_label({"A", "B"})
            'B'
        """
        if not unassigned:
            raise ValueError("next_entity_label called with empty unassigned set.")

        remaining = {str(entity_label) for entity_label in unassigned}

        logger.debug(
            "Entity label selection started | unassigned=%s",
            sorted(remaining),
        )

        scored: List[_SelectionKey] = []
        for entity_label in sorted(remaining):
            domain_size = int(self._domain.entity_label_size(entity_label))
            completion_gain = int(self._completion_gain(remaining, entity_label))
            io_bonus = int(self._io_bonus.get(entity_label, 0))
            key = _SelectionKey(
                domain_size=domain_size,
                neg_completion_gain=-completion_gain,
                neg_io_bonus=-io_bonus,
                entity_label=entity_label,
            )
            scored.append(key)

            logger.debug(
                "Entity label score | key=%s",
                key,
            )

        ranked = sorted(scored)
        chosen_key = ranked[0]
        logger.debug(
            "Entity label ranking | chosen=%s chosen_key=%s top=%s",
            chosen_key.entity_label,
            chosen_key,
            ranked[:10],
        )
        return chosen_key.entity_label

    next_letter = next_entity_label
