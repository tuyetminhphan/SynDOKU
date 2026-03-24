from __future__ import annotations

import logging
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .solver import SolveResult, PartialAssignment, PartialUnknownSolveResult
from ..Constraint.base import Constraint
from ..Domain.domain import Domain
from ..Domain.domain_pruner import DomainPruner
from ..Opt.letter_selector import LetterSelector
from ..Opt.problem import Problem
from ..Topo.hasse import PartialOrderPruner
from ..Chem.template import rxn2temp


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
        allow_reuse: bool = True,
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
        :param allow_reuse: Whether many-to-one assignments are allowed. If
            ``False``, known assignments must satisfy all-different.
        :type allow_reuse: bool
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
        self.allow_reuse: bool = bool(allow_reuse)

        self._rxn2temp_cache: Optional[Mapping[Any, Any]] = None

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

    @staticmethod
    def _state_repr(state: PartialAssignment) -> str:
        """
        Return a compact string representation of a partial assignment.

        :param state: Partial assignment.
        :type state: PartialAssignment
        :return: Compact representation.
        :rtype: str
        """
        known = dict(sorted(state.known.items()))
        unknown = dict(sorted(state.unknown.items()))
        return f"known={known}, unknown={unknown}"

    @staticmethod
    def _solution_repr(solution: Mapping[str, str]) -> str:
        """
        Return a compact deterministic string for a complete solution.

        :param solution: Final solution mapping.
        :type solution: Mapping[str, str]
        :return: Compact representation.
        :rtype: str
        """
        items = ", ".join(f"{k}={v}" for k, v in sorted(solution.items()))
        return "{" + items + "}"

    @staticmethod
    def _domains_summary(domains: Dict[str, List[str]]) -> str:
        """
        Return a short summary of domain sizes per letter.

        :param domains: Domain mapping.
        :type domains: Dict[str, List[str]]
        :return: Summary string.
        :rtype: str
        """
        return ", ".join(
            f"{letter}:{len(values)}"
            for letter, values in sorted(domains.items())
        )

    def _violates_reuse_policy(
        self,
        problem: Problem,
        state: PartialAssignment,
        letter: str,
        value: str,
    ) -> bool:
        """
        Return whether assigning ``value`` to ``letter`` violates the reuse policy.

        If ``allow_reuse=True``, many-to-one assignments are permitted.
        If ``allow_reuse=False``, known values must be all-different across letters.

        Unknown assignments are never treated as value reuse conflicts.

        :param problem: Problem instance.
        :type problem: Problem
        :param state: Current assignment state.
        :type state: PartialAssignment
        :param letter: Target letter.
        :type letter: str
        :param value: Candidate ID or unknown token.
        :type value: str
        :return: ``True`` if the assignment should be rejected.
        :rtype: bool
        """
        if self.allow_reuse:
            return False

        unk = self._unknown_token(problem)
        sval = str(value)

        if sval == unk:
            return False

        for other_letter, other_value in state.known.items():
            if str(other_letter) == str(letter):
                continue
            if str(other_value) == sval:
                logger.debug(
                    "Reject value by reuse policy: %s=%s conflicts with %s=%s",
                    letter,
                    sval,
                    other_letter,
                    other_value,
                )
                return True

        return False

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
        logger.info("%s", title)
        logger.info("Domain sizes: %s", self._domains_summary(domains))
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
        pruned = poset_pruner.iterative_prune(
            problem,
            domains=domains,
            assigned=None,
            max_iters=self.poset_max_iters,
        )
        logger.info(
            "Applied initial poset pruning | domain sizes: %s",
            self._domains_summary(pruned),
        )
        return pruned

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
        chosen = selector.next_letter(set(unassigned))
        logger.debug(
            "Selected next letter: %s | unassigned=%s",
            chosen,
            sorted(unassigned),
        )
        return chosen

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

        logger.debug("Candidates for %s: %s", letter, out)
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

    def _temp_assignment_for_known(
        self,
        state: PartialAssignment,
        letters: Optional[Set[str]] = None,
    ) -> Dict[str, str]:
        """
        Build a candidate-ID assignment dictionary for known assignments only.

        This mapping is used by template constraints, which expect the assigned
        pool identifiers / SMILES strings directly.

        :param state: Current assignment state.
        :type state: PartialAssignment
        :param letters: Optional subset of letters.
        :type letters: Optional[Set[str]]
        :return: Mapping from letter to candidate ID / SMILES.
        :rtype: Dict[str, str]
        """
        out: Dict[str, str] = {}
        allowed = set(letters) if letters is not None else None

        for L, cid in state.known.items():
            if allowed is not None and L not in allowed:
                continue
            out[str(L)] = str(cid)
        return out

    @staticmethod
    def _is_template_constraint(cons: Constraint) -> bool:
        """
        Return whether a constraint should be treated as a template constraint.

        :param cons: Constraint instance.
        :type cons: Constraint
        :return: Boolean flag.
        :rtype: bool
        """
        name = str(getattr(cons, "name", "")).lower()
        return "temp" in name

    def _get_rxn2temp(self, problem: Problem) -> Optional[Mapping[Any, Any]]:
        """
        Lazily build and cache the reaction-to-template mapping.

        :param problem: Problem instance.
        :type problem: Problem
        :return: Mapping from reaction to candidate templates, or ``None`` if
            unavailable.
        :rtype: Optional[Mapping[Any, Any]]
        """
        if not getattr(problem, "tpool", None):
            return None

        if self._rxn2temp_cache is None:
            self._rxn2temp_cache = rxn2temp(problem.reactions, problem.tpool)
            logger.info(
                "Built rxn2temp cache for %d reactions and %d templates",
                len(problem.reactions),
                len(problem.tpool),
            )

        return self._rxn2temp_cache

    def _check_exact_constraints(
        self,
        problem: Problem,
        state: PartialAssignment,
    ) -> bool:
        """
        Check exact constraints on reactions that are fully assigned by known
        pool candidates.

        Reactions involving unknown letters are skipped.

        Non-template constraints receive a formula-object assignment.
        Template constraints receive a candidate-ID / SMILES assignment plus
        ``rxn2temp``.

        :param problem: Problem instance.
        :type problem: Problem
        :param state: Current assignment state.
        :type state: PartialAssignment
        :return: ``True`` if all applicable exact checks pass.
        :rtype: bool
        """
        map_rxn2temp = None

        for rx in problem.reactions:
            letters_in_rx = self._reaction_letters(rx)

            if not all(L in state.known for L in letters_in_rx):
                continue

            formula_assignment = self._formula_assignment_for_known(
                problem,
                state,
                letters=letters_in_rx,
            )

            temp_assignment: Dict[str, str] = {
                str(L): str(state.known[L])
                for L in letters_in_rx
                if L in state.known
            }

            for cons in self.constraints:
                cons_name = getattr(cons, "name", cons.__class__.__name__)
                try:
                    is_temp = "temp" in str(cons_name).lower()

                    if is_temp:
                        if not getattr(problem, "tpool", None):
                            continue

                        if map_rxn2temp is None:
                            map_rxn2temp = self._get_rxn2temp(problem)

                        if map_rxn2temp is None:
                            logger.debug(
                                "Template constraint %s failed: rxn2temp unavailable",
                                cons_name,
                            )
                            return False

                        ok = bool(
                            cons.check(
                                rx,
                                temp_assignment,
                                rxn2temp=map_rxn2temp,
                            )
                        )
                    else:
                        ok = bool(cons.check(rx, formula_assignment))

                except Exception as exc:
                    logger.debug(
                        "Constraint %s raised %r on reaction %r; treated as pass",
                        cons_name,
                        exc,
                        rx,
                    )
                    ok = True

                if not ok:
                    logger.debug(
                        "Exact constraint failed | constraint=%s | reaction=%r | state=%s",
                        cons_name,
                        rx,
                        self._state_repr(state),
                    )
                    return False

        return True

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

        logger.debug(
            "Applied value | %s=%s | new state: %s",
            letter,
            value,
            self._state_repr(new_state),
        )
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
                logger.debug(
                    "Propagation wipe-out at letter %s | state=%s",
                    L,
                    self._state_repr(state),
                )
                return None

        for L, v in assigned_map.items():
            pruned_domains[str(L)] = [str(v)]

        final_domains = {k: list(v) for k, v in pruned_domains.items()}
        self._log_domains(final_domains, title="Branch-local domains after pruning")
        return final_domains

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

    def _log_result_info(
        self,
        info: Dict[str, Any],
        solutions: Sequence[Mapping[str, str]],
    ) -> None:
        """
        Log final solver info and solutions.

        :param info: Result info dictionary.
        :type info: Dict[str, Any]
        :param solutions: Final solutions.
        :type solutions: Sequence[Mapping[str, str]]
        """
        logger.info("Solver result info:")
        for key in sorted(info):
            logger.info("  %s: %r", key, info[key])

        logger.info("Final solutions (%d):", len(solutions))
        for idx, sol in enumerate(solutions, start=1):
            logger.info("  [%d] %s", idx, self._solution_repr(sol))

    def _log_partial_unknown_result(
        self,
        result: PartialUnknownSolveResult,
    ) -> None:
        """
        Log derived fields stored in PartialUnknownSolveResult.

        :param result: Final partial-unknown solve result.
        :type result: PartialUnknownSolveResult
        """
        logger.info("PartialUnknownSolveResult derived data:")

        logger.info(
            "  collapsed_support (%d letters):",
            len(result.collapsed_support),
        )
        for letter in sorted(result.collapsed_support):
            logger.info(
                "    %s: %s",
                letter,
                result.collapsed_support[letter],
            )

        logger.info(
            "  candidate_count_map (%d letters): %s",
            len(result.candidate_count_map),
            dict(sorted(result.candidate_count_map.items())),
        )

        logger.info(
            "  fixed_letter_map (%d letters): %s",
            len(result.fixed_letter_map),
            dict(sorted(result.fixed_letter_map.items())),
        )

        logger.info(
            "  ambiguous_letter_map (%d letters):",
            len(result.ambiguous_letter_map),
        )
        for letter in sorted(result.ambiguous_letter_map):
            logger.info(
                "    %s: %s",
                letter,
                result.ambiguous_letter_map[letter],
            )
            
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

        logger.info(
            (
                "Starting PartialUnknownSolver | letters=%d reactions=%d "
                "beam=%d max_states=%d max_solutions=%d "
                "mass_pruning=%s poset=%s allow_unknown=%s allow_reuse=%s"
            ),
            len(problem.letters),
            len(problem.reactions),
            self.beam_width,
            self.max_states,
            self.max_solutions,
            self.use_mass_pruning,
            self.use_poset_pruning,
            self._allow_unknown(problem),
            self.allow_reuse,
        )

        init_domains = self._initial_domains(problem)
        init_domains = self._apply_initial_poset_pruning(problem, init_domains)
        self._log_domains(init_domains, title="Initial domains after pruning")

        frontier: List[Tuple[PartialAssignment, Dict[str, List[str]]]] = [
            (PartialAssignment(), {k: list(v) for k, v in init_domains.items()})
        ]
        solutions: List[Dict[str, str]] = []
        explored = 0
        unk = self._unknown_token(problem)

        logger.info("Initial frontier size: %d", len(frontier))

        while frontier and explored < self.max_states:
            frontier.sort(
                key=lambda item: self._state_score(item[0]),
                reverse=True,
            )
            state, domains = frontier.pop(0)
            explored += 1

            logger.debug(
                "Explore state #%d | frontier_after_pop=%d | %s",
                explored,
                len(frontier),
                self._state_repr(state),
            )
            logger.debug(
                "Current domain sizes: %s",
                self._domains_summary(domains),
            )

            letter = self._next_letter(problem, state, domains)
            if letter is None:
                sol = state.finalize(problem.letters, unk)
                solutions.append(sol)

                logger.info(
                    "Found solution #%d at explored state %d: %s",
                    len(solutions),
                    explored,
                    self._solution_repr(sol),
                )

                if len(solutions) > self.max_solutions:
                    logger.info(
                        "Solution list exceeded max_solutions=%d; truncating stored solutions",
                        self.max_solutions,
                    )
                    solutions = solutions[: self.max_solutions]

                if stop_at_first:
                    logger.info("Stopping at first solution as requested")
                    break
                continue

            candidate_values = self._candidate_values(problem, letter, domains)
            logger.debug(
                "Branching on letter %s with %d candidate(s)",
                letter,
                len(candidate_values),
            )

            branch_items: List[Tuple[PartialAssignment, Dict[str, List[str]]]] = []

            for value in candidate_values:
                logger.debug("Trying assignment %s=%s", letter, value)

                if self._violates_reuse_policy(problem, state, letter, value):
                    logger.debug("Rejected %s=%s by reuse policy", letter, value)
                    continue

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
                    logger.debug(
                        "Rejected %s=%s due to propagation failure",
                        letter,
                        value,
                    )
                    continue

                if not self._check_exact_constraints(problem, new_state):
                    logger.debug(
                        "Rejected %s=%s due to exact constraint failure",
                        letter,
                        value,
                    )
                    continue

                logger.debug(
                    "Accepted branch %s=%s | resulting state: %s",
                    letter,
                    value,
                    self._state_repr(new_state),
                )
                branch_items.append((new_state, propagated_domains))

            if not branch_items:
                logger.debug(
                    "Dead end at state #%d while branching on %s | state=%s",
                    explored,
                    letter,
                    self._state_repr(state),
                )
                continue

            branch_items.sort(
                key=lambda item: self._state_score(item[0]),
                reverse=True,
            )
            kept = branch_items[: self.beam_width]
            frontier.extend(kept)

            logger.debug(
                "Expanded %s into %d valid branch(es); kept %d; frontier_now=%d",
                letter,
                len(branch_items),
                len(kept),
                len(frontier),
            )

        if explored >= self.max_states and frontier:
            logger.info(
                "Search stopped because max_states=%d was reached with %d state(s) still in frontier",
                self.max_states,
                len(frontier),
            )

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
            "allow_reuse": self.allow_reuse,
            "mode": "partial_unknown",
            "stop_at_first": bool(stop_at_first),
            "mass_pruning": self.use_mass_pruning,
            "mass_decimals": self.mass_decimals,
            "use_frequency": self.use_frequency,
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
            "frontier_remaining": len(frontier),
            "elapsed_sec": elapsed,
        }

        logger.info(
            "Finished PartialUnknownSolver: %d solution(s) in %.3f s after exploring %d state(s)",
            len(solutions),
            elapsed,
            explored,
        )
        self._log_result_info(info, solutions)

        base = SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="partial_unknown",
            info=info,
        )
        result = PartialUnknownSolveResult.from_base(base)

        self._log_result_info(result.info, result.solutions)
        self._log_partial_unknown_result(result)

        return result