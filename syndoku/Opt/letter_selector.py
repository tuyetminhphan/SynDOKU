from __future__ import annotations

import logging
from collections import Counter, defaultdict
from typing import Dict, List, Mapping, Optional, Set, Tuple

from .problem import Problem
from ..Domain.domain import Domain
from ..Chem.conservation_law import ConservationLaw, ConservationLawFinder

logger = logging.getLogger("syndoku.letter_selector")


class LetterSelector:
    """
    Graph-aware heuristic for choosing the next letter to assign.

    IMPORTANT: disjoint subgraph decomposition is handled in the solver
    BEFORE LetterSelector is called. So this selector assumes the given
    Problem is a single connected component (undirected co-occurrence).

    Priority order:

    1. MRV, i.e. smallest domain
    2. reaction completion gain
    3. isomer/oligomer group bonus
    4. reaction frequency
    5. alphabetical order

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
        use_weighted_degree: bool = True,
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
        :param use_weighted_degree: Whether to use dom/wdeg as the primary score.
            If False, plain MRV domain size is used instead.
        :type use_weighted_degree: bool
        :param max_level: Maximum formula-scale level accepted when the
            conservation law must be built lazily.
        :type max_level: int
        """
        self._problem = problem
        self._domain = domain
        self._use_weighted_degree = bool(use_weighted_degree)
        self._use_io_bonus = bool(use_io_bonus)
        self._max_level = int(max_level)
        self._use_weighted_degree = bool(use_weighted_degree)

        self._letters_all: Set[str] = set(problem.letters)

        # Reaction frequency.
        self._freq: Dict[str, int] = problem.letter_frequencies(
            weight_by_coeff=False
        )

        # Dynamic reaction weights for dom/wdeg.
        # Missing reaction indices default to 1.0.
        self._reaction_weights: Dict[int, float] = {}

        # One-side-completion gain is only used in inference / missing-species mode.
        self._use_side_completion_gain: bool = bool(
            getattr(self._problem, "infer_missing_species", False)
        )

        # Cache: reaction objects, reactions -> letters, incidence index.
        self._rxns: List[object] = []
        self._rx_letters: List[Set[str]] = []
        self._incident: Dict[str, List[int]] = defaultdict(list)

        # Conservation-law IO-group bonus.
        self._io_bonus: Dict[str, int] = Counter()

        self._build_cache()

    def _build_cache(self) -> None:
        """
        Build reaction-incidence and IO-group bonus caches.
        """
        for i, rx in enumerate(self._problem.reactions):
            self._rxns.append(rx)

            involved: Set[str] = {
                str(term.letter)
                for term in rx.lhs
            } | {
                str(term.letter)
                for term in rx.rhs
            }

            self._rx_letters.append(involved)

            for letter in involved:
                self._incident[letter].append(i)

        self._build_io_bonus()

        logger.debug(
            "LetterSelector cache built: |letters|=%d |reactions|=%d "
            "|io_bonus_letters|=%d side_completion_gain=%s",
            len(self._letters_all),
            len(self._rx_letters),
            sum(1 for _, value in self._io_bonus.items() if value),
            self._use_side_completion_gain,
        )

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

        group_level_maps: List[Dict[str, int]] = [
            self._group_level_map(group)
            for group in io_groups
        ]

        for involved in self._rx_letters:
            if len(involved) < 2:
                continue

            for level_map in group_level_maps:
                overlap = involved & set(level_map)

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
            "Reaction-local IO bonuses built: io_groups=%d bonus=%s",
            len(io_groups),
            dict(self._io_bonus),
        )

    def _reaction_weight(self, ridx: int) -> float:
        """
        Return current dynamic weight for one reaction.

        Missing reactions use weight 1.0.
        """
        return float(self._reaction_weights.get(int(ridx), 1.0))

    def bump_reaction_weight(
        self,
        ridx: int,
        amount: float = -0.15,
    ) -> None:
        """
        Increase the dynamic weight of a reaction.

        Call this from the solver when a reaction causes failure,
        contradiction, or a strong pruning event.
        """
        ridx = int(ridx)
        self._reaction_weights[ridx] = (
            self._reaction_weight(ridx) - float(amount)
        )

    def _weighted_degree(
        self,
        unassigned: Set[str],
        letter: str,
    ) -> float:
        """
        Weighted degree of a letter.

        This is the sum of dynamic weights of reactions incident to the letter.
        """
        total = 0.0

        for ridx in self._incident.get(letter, []):
            involved = self._rx_letters[ridx]

            if involved & unassigned:
                total += self._reaction_weight(ridx)

        return total
        
    # ------------------ articulation (Tarjan, no networkx) ------------------

    # def _articulation_strengths(self, nodes: Set[str]) -> Dict[str, int]:
    #     if len(nodes) <= 2:
    #         return {}

    #     disc: Dict[str, int] = {}
    #     low: Dict[str, int] = {}
    #     parent: Dict[str, Optional[str]] = {v: None for v in nodes}
    #     strength: Dict[str, int] = {v: 0 for v in nodes}
    #     time = 0

    #     def neigh(u: str) -> List[str]:
    #         return [v for v in self._und_adj.get(u, ()) if v in nodes]

    #     def dfs(u: str) -> None:
    #         nonlocal time
    #         time += 1
    #         disc[u] = time
    #         low[u] = time
    #         child_count = 0
    #         cut_children = 0

    #         for v in neigh(u):
    #             if v not in disc:
    #                 parent[v] = u
    #                 child_count += 1
    #                 dfs(v)
    #                 low[u] = min(low[u], low[v])

    #                 if parent[u] is not None and low[v] >= disc[u]:
    #                     cut_children += 1
    #             elif v != parent[u]:
    #                 low[u] = min(low[u], disc[v])

    #         if parent[u] is None:
    #             strength[u] = child_count if child_count > 1 else 0
    #         else:
    #             strength[u] = (cut_children + 1) if cut_children > 0 else 0

    #     for start in sorted(nodes):
    #         if start not in disc:
    #             dfs(start)

    #     out = {v: s for v, s in strength.items() if s > 0}
    #     logger.debug("Articulation strengths (unassigned-induced): %s", out)
    #     return out

    # ------------------ flow path focus (BFS shortest path) ------------------

    # def _best_focus_path(
    #     self, unassigned: Set[str]
    # ) -> Tuple[Set[str], Optional[List[str]]]:
    #     nodes = set(self._letters_all)
    #     if len(nodes) <= 1:
    #         return set(), None

    #     indeg = {v: 0 for v in nodes}
    #     outdeg = {v: 0 for v in nodes}
    #     for u in nodes:
    #         outs = [v for v in self._out_adj.get(u, ()) if v in nodes]
    #         outdeg[u] = len(outs)
    #         for v in outs:
    #             indeg[v] += 1

    #     inflows = [v for v in nodes if indeg[v] == 0 and outdeg[v] > 0]
    #     outflows = [v for v in nodes if outdeg[v] == 0 and indeg[v] > 0]

    #     def netflow(v: str) -> int:
    #         return outdeg[v] - indeg[v]

    #     if not inflows or not outflows:
    #         sorted_nodes = sorted(nodes, key=lambda x: (netflow(x), x))
    #         pseudo_out = sorted_nodes[0]
    #         pseudo_in = sorted_nodes[-1]
    #         inflows = inflows or [pseudo_in]
    #         outflows = outflows or [pseudo_out]
    #         logger.debug(
    #             "Flow: using pseudo endpoints pseudo_in=%s(net=%d) pseudo_out=%s(net=%d)",
    #             pseudo_in,
    #             netflow(pseudo_in),
    #             pseudo_out,
    #             netflow(pseudo_out),
    #         )

    #     logger.debug("Flow: inflows=%s outflows=%s", sorted(inflows), sorted(outflows))

    #     best_key: Optional[Tuple[int, int, int, Tuple[str, ...]]] = None
    #     best_path: Optional[List[str]] = None

    #     for s in sorted(inflows):
    #         # BFS from s
    #         q: List[str] = [s]
    #         dist: Dict[str, int] = {s: 0}
    #         parent: Dict[str, str] = {}
    #         qi = 0
    #         while qi < len(q):
    #             u = q[qi]
    #             qi += 1
    #             for v in sorted(self._out_adj.get(u, ())):
    #                 if v not in nodes or v in dist:
    #                     continue
    #                 dist[v] = dist[u] + 1
    #                 parent[v] = u
    #                 q.append(v)

    #         for t in sorted(outflows):
    #             if t not in dist:
    #                 continue

    #             # reconstruct path s->t
    #             path = [t]
    #             cur = t
    #             while cur != s:
    #                 cur = parent[cur]
    #                 path.append(cur)
    #             path.reverse()

    #             hops = dist[t]
    #             unassigned_on_path = sum(1 for v in path if v in unassigned)
    #             freq_sum = sum(int(self._freq.get(v, 0)) for v in path)
    #             key = (unassigned_on_path, hops, -freq_sum, tuple(path))

    #             if best_key is None or key < best_key:
    #                 best_key = key
    #                 best_path = path

    #     if best_path is None:
    #         logger.debug("Flow: no inflow→outflow path found")
    #         return set(), None

    #     focus = set(best_path) & set(unassigned)
    #     logger.debug(
    #         "Flow: best_path unassigned_on_path=%d hops=%d freq_sum=%d path=%s focus=%s",
    #         best_key[0],
    #         best_key[1],
    #         -best_key[2],
    #         best_path,
    #         sorted(focus),
    #     )
    #     return focus, best_path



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

        before = set(str(x) for x in unassigned)
        after = set(before)
        after.discard(str(letter))

        for ridx in self._incident.get(letter, []):
            involved = self._rx_letters[ridx]
            remaining_after = len(involved & after)

            if remaining_after == 0:
                gain_full += 1
            elif remaining_after == 1:
                gain_near += 1

            if self._use_side_completion_gain:
                rx = self._rxns[ridx]

                lhs_letters = {
                    str(term.letter)
                    for term in rx.lhs
                }
                rhs_letters = {
                    str(term.letter)
                    for term in rx.rhs
                }

                lhs_before = len(lhs_letters & before)
                rhs_before = len(rhs_letters & before)

                lhs_after = len(lhs_letters & after)
                rhs_after = len(rhs_letters & after)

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

        remaining = set(str(letter) for letter in unassigned)

        logger.debug(
            "LetterSelector.next_letter | unassigned=%s",
            sorted(remaining),
        )

        # focus, focus_path = self._best_focus_path(U)
        # art = self._articulation_strengths(U)

        scored: List[Tuple[Tuple[float, int, int, str], str]] = []
        for letter in sorted(remaining):
            dom_size = int(self._domain.letter_size(letter))
            if self._use_weighted_degree:
                wdeg = float(self._weighted_degree(remaining, letter))
                dom_score = dom_size / (1.0 + wdeg)
            else:
                wdeg = 0.0
                dom_score = float(dom_size)

            comp = int(self._completion_gain(remaining, letter))
            io_bonus = int(self._io_bonus.get(letter, 0))
            # freq = int(self._freq.get(letter, 0))
            # art_s = int(art.get(L, 0))
            # on_focus = 1 if (focus and L in focus) else 0

            # MRV first, then maximize completion, IO bonus, frequency.
            key = (
                dom_score,
                -comp,
                -io_bonus,
                # -on_focus,
                # -art_s,
                # -freq,
                letter,
            )
            scored.append((key, letter))

            logger.debug(
                "Score L=%s dom=%d use_wdeg=%s wdeg=%.3f dom_score=%.1f "
                "comp=%d io=%d side_gain=%s key=%s",
                letter,
                dom_size,
                self._use_weighted_degree,
                wdeg,
                dom_score,
                comp,
                io_bonus,
                self._use_side_completion_gain,
                key,
            )

        chosen = min(scored, key=lambda x: x[0])[1]
        top = sorted(scored, key=lambda x: x[0])[: min(10, len(scored))]
        
        logger.debug(
            "Ranking top=%s",
            [(letter, key) for key, letter in top],
        )
        # logger.debug("Selected=%s | focus_path=%s", chosen, focus_path)
        return chosen
