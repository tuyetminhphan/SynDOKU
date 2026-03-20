from __future__ import annotations

import logging
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .solver import SolveResult, PartialAssignment
from ..Constraint.base import Constraint
from ..Domain.domain import Domain
from ..Domain.domain_pruner import DomainPruner
from ..Opt.letter_selector import LetterSelector
from ..Opt.problem import Problem
from ..Topo.hasse import PartialOrderPruner


logger = logging.getLogger("syndoku.partial_unknown")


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

    The solver uses beam-style search over pairs:

    - ``state``: current partial assignment
    - ``domains``: branch-local domains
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

    def _log_domains(
        self,
        domains: Dict[str, List[str]],
        title: str = "Domains after pruning",
    ) -> None:
        """
        Log domains for each letter.

        :param domains: Domain mapping.
        :type domains: Dict[str, List[str]]
        :param title: Header text for the log block.
        :type title: str
        """
        logger.info(title)
        for letter in sorted(domains):
            logger.info("  %s: %s", letter, domains[letter])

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
        state: PartialAssignment,
        domains: Dict[str, List[str]],
    ) -> Optional[str]:
        """
        Select the next unassigned letter.

        :param problem: Problem instance.
        :type problem: Problem
        :param state: Current assignment state.
        :type state: PartialAssignment
        :param domains: Current branch-local domains.
        :type domains: Dict[str, List[str]]
        :return: Next letter, or ``None`` if all letters are assigned.
        :rtype: Optional[str]
        """
        unassigned = [L for L in problem.letters if not state.is_assigned(L)]
        if not unassigned:
            return None
        selector = self._selector(problem, domains)
        return selector.next_letter(set(unassigned))

    def _candidate_values(
        self,
        problem: Problem,
        letter: str,
        domains: Dict[str, List[str]],
    ) -> List[str]:
        """
        Return candidate values for a letter from branch-local domains.

        :param problem: Problem instance.
        :type problem: Problem
        :param letter: Target letter.
        :type letter: str
        :param domains: Current branch-local domains.
        :type domains: Dict[str, List[str]]
        :return: Candidate IDs for this letter.
        :rtype: List[str]
        """
        unk = self._unknown_token(problem)
        vals = list(domains.get(letter, []))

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
        state: PartialAssignment,
        domains: Dict[str, List[str]],
        letter: str,
        value: str,
    ) -> Tuple[PartialAssignment, Dict[str, List[str]]]:
        """
        Apply a value to copied state and copied branch-local domains.

        This fixes the branch-local domain of ``letter`` to the chosen singleton.

        :param problem: Problem instance.
        :type problem: Problem
        :param state: Current assignment state.
        :type state: PartialAssignment
        :param domains: Current branch-local domains.
        :type domains: Dict[str, List[str]]
        :param letter: Target letter.
        :type letter: str
        :param value: Candidate ID or unknown token.
        :type value: str
        :return: ``(new_state, new_domains)``.
        :rtype: Tuple[PartialAssignment, Dict[str, List[str]]]
        """
        new_state = state.copy()
        new_domains = {k: list(v) for k, v in domains.items()}
        unk = self._unknown_token(problem)

        if str(value) == unk:
            new_state.assign_unknown(letter, unk)
        else:
            new_state.assign_known(letter, str(value))

        new_domains[str(letter)] = [str(value)]
        return new_state, new_domains

    def _propagate(
        self,
        problem: Problem,
        state: PartialAssignment,
        domains: Dict[str, List[str]],
    ) -> Optional[Dict[str, List[str]]]:
        """
        Propagate branch-local domains using domain pruning and optional poset
        pruning.

        Returns ``None`` if propagation leads to a domain wipe-out.

        :param problem: Problem instance.
        :type problem: Problem
        :param state: Current assignment state.
        :type state: PartialAssignment
        :param domains: Current branch-local domains.
        :type domains: Dict[str, List[str]]
        :return: Propagated domains, or ``None`` if infeasible.
        :rtype: Optional[Dict[str, List[str]]]
        """
        pruner = DomainPruner(
            mass_pruning=self.use_mass_pruning,
            mass_decimals=self.mass_decimals,
        )

        assigned_map = state.as_dict()

        pruned_domains = pruner.iterative_prune(
            problem,
            domains=domains,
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
            if not state.is_assigned(L) and not pruned_domains.get(L, []):
                return None

        for L, v in assigned_map.items():
            pruned_domains[str(L)] = [str(v)]

        final_domains = {k: list(v) for k, v in pruned_domains.items()}
        self._log_domains(final_domains, title="Branch-local domains after pruning")
        
        return final_domains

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
        state: PartialAssignment,
    ) -> Tuple[int, int, int, Tuple[Tuple[str, str], ...]]:
        """
        Return a ranking key for beam search.

        Preference order:

        1. more known assignments
        2. fewer unknown assignments
        3. more total assigned letters
        4. deterministic alphabetical tie-break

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

        init_domains = self._initial_domains(problem)
        init_domains = self._apply_initial_poset_pruning(problem, init_domains)
        self._log_domains(init_domains, title="Initial domains after pruning")

        frontier: List[Tuple[PartialAssignment, Dict[str, List[str]]]] = [
            (PartialAssignment(), {k: list(v) for k, v in init_domains.items()})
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
                key=lambda item: self._state_score(item[0]),
                reverse=True,
            )
            state, domains = frontier.pop(0)
            explored += 1

            letter = self._next_letter(problem, state, domains)
            if letter is None:
                sol = state.finalize(problem.letters, unk)
                solutions.append(sol)
                if len(solutions) > self.max_solutions:
                    solutions = solutions[: self.max_solutions]
                if stop_at_first:
                    break
                continue

            branch_items: List[Tuple[PartialAssignment, Dict[str, List[str]]]] = []

            for value in self._candidate_values(problem, letter, domains):
                new_state, new_domains = self._apply_value(
                    problem,
                    state,
                    domains,
                    letter,
                    value,
                )

                propagated_domains = self._propagate(
                    problem,
                    new_state,
                    new_domains,
                )
                if propagated_domains is None:
                    continue

                if not self._check_exact_constraints(problem, new_state):
                    continue

                branch_items.append((new_state, propagated_domains))

            if not branch_items:
                continue

            branch_items.sort(
                key=lambda item: self._state_score(item[0]),
                reverse=True,
            )
            frontier.extend(branch_items[: self.beam_width])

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