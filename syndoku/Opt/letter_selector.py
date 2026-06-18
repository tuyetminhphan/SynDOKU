from __future__ import annotations

import logging
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Set, Tuple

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
        use_frequency: bool = True,
        use_io_bonus: bool = True,
        max_level: int = 12,
    ) -> None:
        """
        Initialize the selector.

        :param problem: Problem instance.
        :type problem: Problem
        :param domain: Current domain object.
        :type domain: Domain
        :param use_frequency: Whether to use reaction frequency as a
            tie-breaker.
        :type use_frequency: bool
        :param use_io_bonus: Whether to use conservation-law IO-group
            membership as a letter-selection bonus.
        :type use_io_bonus: bool
        :param max_level: Maximum formula-scale level accepted when the
            conservation law must be built lazily.
        :type max_level: int
        """
        self._problem = problem
        self._domain = domain
        self._use_frequency = bool(use_frequency)
        self._use_io_bonus = bool(use_io_bonus)
        self._max_level = int(max_level)

        self._letters_all: Set[str] = set(problem.letters)

        # reaction frequency
        self._freq: Dict[str, int] = problem.letter_frequencies(weight_by_coeff=False)

        # cache: reactions -> letters, incidence index
        self._rx_letters: List[Set[str]] = []
        self._incident: Dict[str, List[int]] = defaultdict(list)

        # # cache: undirected + directed adjacency
        # self._und_adj: Dict[str, Set[str]] = {L: set() for L in self._letters_all}
        # self._out_adj: Dict[str, Set[str]] = {L: set() for L in self._letters_all}
        # self._in_adj: Dict[str, Set[str]] = {L: set() for L in self._letters_all}


        self._io_bonus: Dict[str, int] = Counter()

        self._build_cache()

    def _build_cache(self) -> None:
        """
        Build reaction-incidence and IO-group bonus caches.

        :return: None.
        :rtype: None
        """
        for i, rx in enumerate(self._problem.reactions):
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
            "|io_bonus_letters|=%d",
            len(self._letters_all),
            len(self._problem.reactions),
            sum(1 for _, value in self._io_bonus.items() if value),
        )

    def _get_conservation_law(self) -> ConservationLaw:
        """
        Return the conservation law associated with the current problem.

        If ``problem.conservation_law`` already exists, it is reused.
        Otherwise, the law is computed lazily from the reaction network and
        cached back on the problem object when possible.

        :return: Conservation-law summary containing IO groups.
        :rtype: ConservationLaw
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

    def _build_io_bonus(self) -> None:
        """
        Build letter-selection bonuses from compressed IO groups.

        Bonus rule:

        - same-level isomer membership gets ``+6`` if that level has at least
          two members
        - membership in a multi-level IO group gets ``+5``

        This avoids pairwise bonus explosion while still prioritizing letters
        involved in strong isomer/oligomer constraints.

        :return: None.
        :rtype: None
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

        io_groups = tuple(getattr(law, "io_groups", ()))

        for group in io_groups:
            has_cross_level = len(group.levels) > 1

            for _, members in group.levels:
                members_tuple = tuple(str(letter) for letter in members)
                same_level_isomer = len(members_tuple) >= 2

                for letter in members_tuple:
                    if letter not in self._letters_all:
                        continue

                    if same_level_isomer:
                        self._io_bonus[letter] += 6

                    if has_cross_level:
                        self._io_bonus[letter] += 5

        logger.debug(
            "IO bonuses built: io_groups=%d bonus=%s",
            len(io_groups),
            dict(self._io_bonus),
        )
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

        :param unassigned: Currently unassigned letters.
        :type unassigned: Set[str]
        :param letter: Candidate letter.
        :type letter: str
        :return: Completion-gain score.
        :rtype: int
        """
        gain_full = 0
        gain_near = 0

        for ridx in self._incident.get(letter, []):
            involved = self._rx_letters[ridx]
            remaining = len(involved & unassigned)

            if remaining == 1:
                gain_full += 1
            elif remaining == 2:
                gain_near += 1

        return 3 * gain_full + gain_near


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

        scored: List[Tuple[Tuple[int, int, int, int, str], str]] = []
        for letter in sorted(remaining):
            dom_size = int(self._domain.letter_size(letter))
            comp = int(self._completion_gain(remaining, letter))
            io_bonus = int(self._io_bonus.get(letter, 0))
            freq = int(self._freq.get(letter, 0)) if self._use_frequency else 0
            # art_s = int(art.get(L, 0))
            # on_focus = 1 if (focus and L in focus) else 0

            # MRV first, then maximize completion, IO bonus, frequency.
            key = (
                dom_size,
                -comp,
                -io_bonus,
                # -on_focus,
                # -art_s,
                -freq,
                letter,
            )
            scored.append((key, letter))

            logger.debug(
                "Score L=%s dom=%d comp=%d rel=%d freq=%d key=%s",
                letter,
                dom_size,
                comp,
                io_bonus,
                # on_focus,
                # art_s,
                freq,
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
