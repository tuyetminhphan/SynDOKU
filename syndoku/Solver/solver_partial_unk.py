from __future__ import annotations

import logging
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .solver import SolveResult
from ..Constraint.base import Constraint
from ..Domain.domain import Domain
from ..Domain.domain_pruner import DomainPruner
from ..Opt.letter_selector import LetterSelector
from ..Opt.problem import Problem
from ..Topo.hasse import PartialOrderPruner


logger = logging.getLogger("syndoku.partial_unknown")


@dataclass
class PartialAssignment:
    """
    Assignment state for partial / unknown solving.

    This state stores only:

    - ``known``: letter -> pool candidate ID
    - ``unknown``: letter -> unknown token

    :param known: Known assignments mapped to candidate IDs from the pool.
    :type known: Dict[str, str]
    :param unknown: Letters explicitly assigned to the unknown token.
    :type unknown: Dict[str, str]
    """

    known: Dict[str, str]
    unknown: Dict[str, str]

    def __init__(
        self,
        known: Optional[Dict[str, str]] = None,
        unknown: Optional[Dict[str, str]] = None,
    ) -> None:
        self.known = dict(known or {})
        self.unknown = dict(unknown or {})

    def copy(self) -> "PartialAssignment":
        """
        Return a copy of the assignment state.

        :return: Copied assignment state.
        :rtype: PartialAssignment
        """
        return PartialAssignment(
            known=dict(self.known),
            unknown=dict(self.unknown),
        )

    def is_assigned(self, letter: str) -> bool:
        """
        Return whether a letter is assigned in any form.

        :param letter: Species label.
        :type letter: str
        :return: ``True`` if assigned as known or unknown.
        :rtype: bool
        """
        L = str(letter)
        return L in self.known or L in self.unknown

    def assigned_letters(self) -> Set[str]:
        """
        Return the set of assigned letters.

        :return: Set of assigned letters.
        :rtype: Set[str]
        """
        return set(self.known) | set(self.unknown)

    def assign_known(self, letter: str, candidate_id: str) -> None:
        """
        Assign a known pool candidate to a letter.

        :param letter: Species label.
        :type letter: str
        :param candidate_id: Candidate ID from the pool.
        :type candidate_id: str
        """
        L = str(letter)
        self.known[L] = str(candidate_id)
        self.unknown.pop(L, None)

    def assign_unknown(self, letter: str, unknown_token: str) -> None:
        """
        Assign the unknown token to a letter.

        :param letter: Species label.
        :type letter: str
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        """
        L = str(letter)
        self.unknown[L] = str(unknown_token)
        self.known.pop(L, None)

    def as_dict(self) -> Dict[str, str]:
        """
        Return a merged letter-to-value mapping.

        :return: Mapping from letter to candidate ID or unknown token.
        :rtype: Dict[str, str]
        """
        out: Dict[str, str] = {}
        out.update(self.known)
        out.update(self.unknown)
        return out

    def finalize(self, letters: Sequence[str], unknown_token: str) -> Dict[str, str]:
        """
        Return a complete assignment by filling any missing letters with the
        unknown token.

        :param letters: Full ordered letter list.
        :type letters: Sequence[str]
        :param unknown_token: Special token representing an unknown species.
        :type unknown_token: str
        :return: Completed mapping from letter to assigned value.
        :rtype: Dict[str, str]
        """
        out = self.as_dict()
        for L in letters:
            if L not in out:
                out[str(L)] = str(unknown_token)
        return out


@dataclass
class PartialSearchNode:
    """
    Branch-local search node.

    Each node carries both the current assignment state and the current pruned
    domains for this branch.

    :param state: Current partial assignment.
    :type state: PartialAssignment
    :param domains: Branch-local domains.
    :type domains: Dict[str, List[str]]
    """

    state: PartialAssignment
    domains: Dict[str, List[str]]

    def copy(self) -> "PartialSearchNode":
        """
        Return a copy of the search node.

        :return: Copied search node.
        :rtype: PartialSearchNode
        """
        return PartialSearchNode(
            state=self.state.copy(),
            domains={k: list(v) for k, v in self.domains.items()},
        )


class PartialUnknownSolver:
    """
    Solver for partial / unknown assignment mode.

    This solver:

    - allows explicit unknown assignments
    - allows many-to-one mapping
    - does not perform inferred-species generation
    - does not compute confidence
    - uses exact constraints only when a reaction is fully assigned with known
      pool candidates
    - supports branch-local domain pruning
    - supports optional poset pruning

    The solver uses beam-style search over branch-local nodes.
    """

    def __init__(
        self,
        *,
        constraints: Sequence[Constraint],
        beam_width: int = 32,
        max_states: int = 5000,
        max_solutions: int = 100,
        use_mass_pruning: bool = True,
        mass_decimals: int = 5,
        use_frequency: bool = True,
        use_poset_pruning: bool = True,
        poset_max_iters: int = 3,
    ) -> None:
        """
        Initialize the solver.

        :param constraints: Constraint objects used during solving.
        :type constraints: Sequence[Constraint]
        :param beam_width: Maximum number of branch states retained after each
            expansion step.
        :type beam_width: int
        :param max_states: Maximum number of explored search states.
        :type max_states: int
        :param max_solutions: Maximum number of final solutions stored.
        :type max_solutions: int
        :param use_mass_pruning: Whether to use domain pruning with mass support.
        :type use_mass_pruning: bool
        :param mass_decimals: Decimal precision for mass pruning.
        :type mass_decimals: int
        :param use_frequency: Whether to use reaction frequency in letter
            selection.
        :type use_frequency: bool
        :param use_poset_pruning: Whether to use partial-order pruning.
        :type use_poset_pruning: bool
        :param poset_max_iters: Maximum number of poset pruning rounds per call.
        :type poset_max_iters: int
        """
        self.constraints: Tuple[Constraint, ...] = tuple(constraints)
        self.beam_width: int = int(beam_width)
        self.max_states: int = int(max_states)
        self.max_solutions: int = int(max_solutions)
        self.use_mass_pruning: bool = bool(use_mass_pruning)
        self.mass_decimals: int = int(mass_decimals)
        self.use_frequency: bool = bool(use_frequency)
        self.use_poset_pruning: bool = bool(use_poset_pruning)
        self.poset_max_iters: int = int(poset_max_iters)

    @staticmethod
    def _unknown_token(problem: Problem) -> str:
        """
        Return the problem unknown token.

        :param problem: Problem instance.
        :type problem: Problem
        :return: Unknown token.
        :rtype: str
        """
        return str(getattr(problem, "unknown_token", "__UNKNOWN__"))

    @staticmethod
    def _allow_unknown(problem: Problem) -> bool:
        """
        Return whether unknown assignments are allowed.

        :param problem: Problem instance.
        :type problem: Problem
        :return: Boolean flag.
        :rtype: bool
        """
        return bool(getattr(problem, "allow_unknown", True))

    def _initial_domains(self, problem: Problem) -> Dict[str, List[str]]:
        """
        Build initial pruned domains using the domain pruner.

        :param problem: Problem instance.
        :type problem: Problem
        :return: Initial pruned domains.
        :rtype: Dict[str, List[str]]
        """
        pruner = DomainPruner(
            mass_pruning=self.use_mass_pruning,
            mass_decimals=self.mass_decimals,
        )
        return pruner.iterative_prune(problem)

    def _apply_initial_poset_pruning(
        self,
        problem: Problem,
        domains: Dict[str, List[str]],
    ) -> Dict[str, List[str]]:
        """
        Apply initial poset pruning if enabled.

        :param problem: Problem instance.
        :type problem: Problem
        :param domains: Current domains.
        :type domains: Dict[str, List[str]]
        :return: Possibly pruned domains.
        :rtype: Dict[str, List[str]]
        """
        if not self.use_poset_pruning:
            return domains
        if getattr(problem, "mass_poset", None) is None:
            return domains

        poset_pruner = PartialOrderPruner(
            problem.mass_poset,
            mass_decimals=self.mass_decimals,
        )
        return poset_pruner.iterative_prune(
            problem,
            domains=domains,
            assigned=None,
            max_iters=self.poset_max_iters,
        )

    def _selector(
        self,
        problem: Problem,
        domains: Dict[str, List[str]],
    ) -> LetterSelector:
        """
        Build a letter selector for the current domains.

        :param problem: Problem instance.
        :type problem: Problem
        :param domains: Current domains.
        :type domains: Dict[str, List[str]]
        :return: Letter selector.
        :rtype: LetterSelector
        """
        dom_obj = Domain.from_mapping(domains)
        return LetterSelector(problem, dom_obj, use_frequency=self.use_frequency)

    def _next_letter(
        self,
        problem: Problem,
        node: PartialSearchNode,
    ) -> Optional[str]:
        """
        Select the next unassigned letter.

        :param problem: Problem instance.
        :type problem: Problem
        :param node: Current search node.
        :type node: PartialSearchNode
        :return: Next letter, or ``None`` if all letters are assigned.
        :rtype: Optional[str]
        """
        unassigned = [L for L in problem.letters if not node.state.is_assigned(L)]
        if not unassigned:
            return None
        selector = self._selector(problem, node.domains)
        return selector.next_letter(set(unassigned))

    def _candidate_values(
        self,
        problem: Problem,
        node: PartialSearchNode,
        letter: str,
    ) -> List[str]:
        """
        Return candidate values for a letter from branch-local domains.

        :param problem: Problem instance.
        :type problem: Problem
        :param node: Current search node.
        :type node: PartialSearchNode
        :param letter: Target letter.
        :type letter: str
        :return: Candidate IDs for this letter.
        :rtype: List[str]
        """
        unk = self._unknown_token(problem)
        vals = list(node.domains.get(letter, []))

        out: List[str] = []
        for v in vals:
            sv = str(v)
            if sv == unk:
                if self._allow_unknown(problem):
                    out.append(sv)
            else:
                out.append(sv)
        return out

    @staticmethod
    def _reaction_letters(rxn: Any) -> Set[str]:
        """
        Return letters involved in a reaction.

        :param rxn: Reaction object.
        :type rxn: Any
        :return: Set of involved letters.
        :rtype: Set[str]
        """
        return {str(t.letter) for t in rxn.lhs} | {str(t.letter) for t in rxn.rhs}

    def _formula_assignment_for_known(
        self,
        problem: Problem,
        state: PartialAssignment,
        letters: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        """
        Build a formula assignment dictionary for known pool assignments only.

        :param problem: Problem instance.
        :type problem: Problem
        :param state: Current assignment state.
        :type state: PartialAssignment
        :param letters: Optional subset of letters.
        :type letters: Optional[Set[str]]
        :return: Mapping from letter to concrete formula object.
        :rtype: Dict[str, Any]
        """
        out: Dict[str, Any] = {}
        allowed = set(letters) if letters is not None else None

        for L, cid in state.known.items():
            if allowed is not None and L not in allowed:
                continue
            if cid in problem.fpool:
                out[L] = problem.fpool[cid]
        return out

    def _apply_value(
        self,
        problem: Problem,
        node: PartialSearchNode,
        letter: str,
        value: str,
    ) -> PartialSearchNode:
        """
        Apply a value to a copied node.

        This fixes the branch-local domain of ``letter`` to the chosen singleton.

        :param problem: Problem instance.
        :type problem: Problem
        :param node: Current search node.
        :type node: PartialSearchNode
        :param letter: Target letter.
        :type letter: str
        :param value: Candidate ID or unknown token.
        :type value: str
        :return: Updated copied node.
        :rtype: PartialSearchNode
        """
        nxt = node.copy()
        unk = self._unknown_token(problem)

        if str(value) == unk:
            nxt.state.assign_unknown(letter, unk)
        else:
            nxt.state.assign_known(letter, str(value))

        nxt.domains[str(letter)] = [str(value)]
        return nxt

    def _propagate_node(
        self,
        problem: Problem,
        node: PartialSearchNode,
    ) -> Optional[PartialSearchNode]:
        """
        Propagate a node using domain pruning and optional poset pruning.

        Returns ``None`` if propagation leads to a domain wipe-out.

        :param problem: Problem instance.
        :type problem: Problem
        :param node: Node to propagate.
        :type node: PartialSearchNode
        :return: Propagated node, or ``None`` if infeasible.
        :rtype: Optional[PartialSearchNode]
        """
        pruner = DomainPruner(
            mass_pruning=self.use_mass_pruning,
            mass_decimals=self.mass_decimals,
        )

        assigned_map = node.state.as_dict()

        pruned_domains = pruner.iterative_prune(
            problem,
            domains=node.domains,
            assigned=assigned_map,
            max_iters=5,
        )

        if self.use_poset_pruning and getattr(problem, "mass_poset", None) is not None:
            poset_pruner = PartialOrderPruner(
                problem.mass_poset,
                mass_decimals=self.mass_decimals,
            )
            pruned_domains = poset_pruner.iterative_prune(
                problem,
                domains=pruned_domains,
                assigned=assigned_map,
                max_iters=self.poset_max_iters,
            )

        for L in problem.letters:
            if not node.state.is_assigned(L) and not pruned_domains.get(L, []):
                return None

        for L, v in assigned_map.items():
            pruned_domains[str(L)] = [str(v)]

        node.domains = {k: list(v) for k, v in pruned_domains.items()}
        return node

    def _check_exact_constraints(
        self,
        problem: Problem,
        state: PartialAssignment,
    ) -> bool:
        """
        Check exact constraints on reactions that are fully assigned by known
        pool candidates.

        Reactions involving unknown letters are skipped.

        :param problem: Problem instance.
        :type problem: Problem
        :param state: Current assignment state.
        :type state: PartialAssignment
        :return: ``True`` if all applicable exact checks pass.
        :rtype: bool
        """
        for rx in problem.reactions:
            letters_in_rx = self._reaction_letters(rx)

            if not all(L in state.known for L in letters_in_rx):
                continue

            formula_assignment = self._formula_assignment_for_known(
                problem,
                state,
                letters=letters_in_rx,
            )

            for cons in self.constraints:
                try:
                    ok = bool(cons.check(rx, formula_assignment))
                except Exception:
                    ok = True
                if not ok:
                    return False

        return True

    def _state_score(
        self,
        problem: Problem,
        state: PartialAssignment,
    ) -> Tuple[int, int, int, Tuple[Tuple[str, str], ...]]:
        """
        Return a ranking key for beam search.

        Preference order:

        1. more known assignments
        2. fewer unknown assignments
        3. more total assigned letters
        4. deterministic alphabetical tie-break

        :param problem: Problem instance.
        :type problem: Problem
        :param state: Current assignment state.
        :type state: PartialAssignment
        :return: Sort key suitable for reverse ranking.
        :rtype: Tuple[int, int, int, Tuple[Tuple[str, str], ...]]
        """
        known_n = len(state.known)
        unknown_n = len(state.unknown)
        assigned_n = len(state.assigned_letters())
        alpha = tuple(sorted(state.as_dict().items()))
        return (known_n, -unknown_n, assigned_n, alpha)

    def solve(
        self,
        problem: Problem,
        stop_at_first: bool = False,
    ) -> SolveResult:
        """
        Solve a problem in partial / unknown mode.

        This solver allows many-to-one reuse and does not enforce all-different.
        It uses branch-local domain propagation and optional poset pruning.

        :param problem: Problem instance.
        :type problem: Problem
        :param stop_at_first: Whether to stop after the first complete solution.
        :type stop_at_first: bool
        :return: Solve result containing complete assignments.
        :rtype: SolveResult
        """
        start = perf_counter()

        domains = self._initial_domains(problem)
        domains = self._apply_initial_poset_pruning(problem, domains)

        frontier: List[PartialSearchNode] = [
            PartialSearchNode(
                state=PartialAssignment(),
                domains={k: list(v) for k, v in domains.items()},
            )
        ]
        solutions: List[Dict[str, str]] = []
        explored = 0
        unk = self._unknown_token(problem)

        logger.info(
            "Starting PartialUnknownSolver | letters=%d reactions=%d beam=%d max_states=%d poset=%s",
            len(problem.letters),
            len(problem.reactions),
            self.beam_width,
            self.max_states,
            self.use_poset_pruning,
        )

        while frontier and explored < self.max_states:
            frontier.sort(
                key=lambda n: self._state_score(problem, n.state),
                reverse=True,
            )
            node = frontier.pop(0)
            explored += 1

            letter = self._next_letter(problem, node)
            if letter is None:
                sol = node.state.finalize(problem.letters, unk)
                solutions.append(sol)
                if len(solutions) > self.max_solutions:
                    solutions = solutions[: self.max_solutions]
                if stop_at_first:
                    break
                continue

            branch_nodes: List[PartialSearchNode] = []

            for value in self._candidate_values(problem, node, letter):
                nxt = self._apply_value(problem, node, letter, value)
                nxt = self._propagate_node(problem, nxt)
                if nxt is None:
                    continue

                if not self._check_exact_constraints(problem, nxt.state):
                    continue

                branch_nodes.append(nxt)

            if not branch_nodes:
                continue

            branch_nodes.sort(
                key=lambda n: self._state_score(problem, n.state),
                reverse=True,
            )
            frontier.extend(branch_nodes[: self.beam_width])

        solutions.sort(
            key=lambda sol: (
                sum(1 for v in sol.values() if v != unk),
                -sum(1 for v in sol.values() if v == unk),
                tuple(sorted(sol.items())),
            ),
            reverse=True,
        )

        elapsed = perf_counter() - start

        info: Dict[str, Any] = {
            "solution_count": len(solutions),
            "states_explored": explored,
            "beam_width": self.beam_width,
            "max_states": self.max_states,
            "max_solutions": self.max_solutions,
            "allow_unknown": self._allow_unknown(problem),
            "allow_reuse": bool(getattr(problem, "allow_reuse", True)),
            "mode": "partial_unknown_no_inference_no_confidence",
            "poset_pruning": bool(
                self.use_poset_pruning and getattr(problem, "mass_poset", None) is not None
            ),
            "poset_lt_edges": (
                len(problem.mass_poset.lt_edges)
                if getattr(problem, "mass_poset", None) is not None
                else 0
            ),
            "poset_eq_classes": (
                len(problem.mass_poset.eq_classes)
                if getattr(problem, "mass_poset", None) is not None
                else 0
            ),
        }

        logger.info(
            "Finished PartialUnknownSolver: %d solution(s) in %.3f s",
            len(solutions),
            elapsed,
        )

        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="partial_unknown",
            info=info,
        )