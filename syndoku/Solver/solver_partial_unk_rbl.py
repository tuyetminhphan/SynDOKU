from __future__ import annotations

import logging
from collections import defaultdict, deque
from time import perf_counter
from typing import Any, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .solver import SolveResult, PartialAssignment, PartialUnknownSolveResult
from ..Utils.log_helpers import (
    domains_summary,
    log_domains,
    log_finish_solver,
    log_partial_unknown_result,
    log_result_info,
    solution_repr,
    state_repr,
)
from ..Constraint.base import Constraint
from ..Domain.domain import Domain
from ..Domain.domain_pruner import DomainPruner
from ..Domain.partial_unknown_pruner import PartialUnknownPruner
from ..Domain.partial_unknown_inference import PartialUnknownRBLInferenceEngine
from ..Opt.letter_selector import LetterSelector
from ..Opt.problem import Problem
from ..PartialOrder.partial_order import PartialOrderPruner
from ..Chem.template import rxn2temp
from ..Chem.formula import HillFormula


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

    Optional policy flags:

    - ``allow_reuse=False`` enforces all-different on known assignments
    - ``require_all_pool_used=True`` requires every molecule in ``problem.fpool``
      to be used at least once in the final solution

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
        require_all_pool_used: bool = False,
        use_rbl_structure_inference: bool = True,
        rbl_implicit_temp: bool = False,
        max_rbl_inference_branches: int = 200,
        search_mode: str = "bfs",
        infer_all_unknown: bool = False,
        allow_reverse_inference: bool = True,
        use_symmetry_breaking: bool = True,
        domain_prune_max_iters: int = 5,
        partial_unknown_prune_max_iters: int = 3,
        enable_caching: bool = True,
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
        :param require_all_pool_used: Whether every molecule in ``problem.fpool``
            must be used at least once in a valid final solution.
        :type require_all_pool_used: bool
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
        self.require_all_pool_used: bool = bool(require_all_pool_used)
        self.use_rbl_structure_inference: bool = bool(use_rbl_structure_inference)
        self.rbl_implicit_temp: bool = bool(rbl_implicit_temp)
        self.max_rbl_inference_branches: int = int(max_rbl_inference_branches)
        self.search_mode: str = self._normalize_search_mode(search_mode)
        self.infer_all_unknown: bool = bool(infer_all_unknown)
        self.allow_reverse_inference: bool = bool(allow_reverse_inference)
        self.use_symmetry_breaking: bool = bool(use_symmetry_breaking)
        self.domain_prune_max_iters: int = int(domain_prune_max_iters)
        self.partial_unknown_prune_max_iters: int = int(partial_unknown_prune_max_iters)
        self.enable_caching: bool = bool(enable_caching)

        self._rxn2temp_cache: Optional[Mapping[Any, Any]] = None
        self._exact_check_cache: Dict[Tuple[Any, ...], bool] = {}
        self._final_exact_cache: Dict[Tuple[Tuple[str, str], ...], bool] = {}
        self._pool_order_cache: Dict[int, Dict[str, int]] = {}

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
    def _normalize_search_mode(search_mode: str) -> str:
        """Normalize the frontier policy name."""
        mode = str(search_mode or "bfs").strip().lower().replace("-", "_")
        aliases = {
            "breadth_first": "bfs",
            "queue": "bfs",
            "depth_first": "dfs",
            "stack": "dfs",
            "best": "beam",
            "best_first": "beam",
        }
        mode = aliases.get(mode, mode)
        if mode not in {"bfs", "dfs", "beam"}:
            raise ValueError("search_mode must be one of: 'bfs', 'dfs', or 'beam'")
        return mode

    def _pool_ids(self, problem: Problem) -> Set[str]:
        """
        Return the set of all pool candidate identifiers.

        :param problem: Problem instance.
        :type problem: Problem
        :return: Set of pool IDs.
        :rtype: Set[str]
        """
        return {str(k) for k in problem.fpool.keys()}

    def _used_pool_ids(
        self,
        problem: Problem,
        state: PartialAssignment,
    ) -> Set[str]:
        """
        Return the set of pool IDs currently used by known assignments.

        Unknown assignments are ignored.

        :param problem: Problem instance.
        :type problem: Problem
        :param state: Current assignment state.
        :type state: PartialAssignment
        :return: Set of used pool IDs.
        :rtype: Set[str]
        """
        pool_ids = self._pool_ids(problem)
        return {str(v) for v in state.known.values() if str(v) in pool_ids}

    def _unused_pool_ids(
        self,
        problem: Problem,
        state: PartialAssignment,
    ) -> Set[str]:
        """
        Return the set of pool IDs not yet used by known assignments.

        :param problem: Problem instance.
        :type problem: Problem
        :param state: Current assignment state.
        :type state: PartialAssignment
        :return: Set of unused pool IDs.
        :rtype: Set[str]
        """
        return self._pool_ids(problem) - self._used_pool_ids(problem, state)

    def _pool_usage_possible(
        self,
        problem: Problem,
        state: PartialAssignment,
    ) -> bool:
        """
        Return whether full pool coverage is still achievable from the current state.

        This is only relevant when ``require_all_pool_used=True``.
        A necessary condition is that the number of remaining unassigned letters is
        at least the number of pool IDs that have not yet been used.

        :param problem: Problem instance.
        :type problem: Problem
        :param state: Current assignment state.
        :type state: PartialAssignment
        :return: ``True`` if full pool coverage is still possible.
        :rtype: bool
        """
        if not self.require_all_pool_used:
            return True

        unused = self._unused_pool_ids(problem, state)
        remaining_letters = sum(
            1 for L in problem.letters if not state.is_assigned(L)
        )

        if len(unused) > remaining_letters:
            logger.debug(
                (
                    "Pool-coverage prune: %d unused pool molecule(s) remain but only "
                    "%d unassigned letter(s) are left | state=%s | unused=%s"
                ),
                len(unused),
                remaining_letters,
                state_repr(state),
                sorted(unused),
            )
            return False

        return True

    def _final_solution_uses_all_pool(
        self,
        problem: Problem,
        solution: Mapping[str, str],
    ) -> bool:
        """
        Return whether a complete solution uses all molecules in the pool
        at least once.

        Unknown tokens and non-pool values are ignored.

        :param problem: Problem instance.
        :type problem: Problem
        :param solution: Final complete assignment.
        :type solution: Mapping[str, str]
        :return: ``True`` if every pool ID appears at least once.
        :rtype: bool
        """
        if not self.require_all_pool_used:
            return True

        pool_ids = self._pool_ids(problem)
        used = {str(v) for v in solution.values() if str(v) in pool_ids}
        missing = sorted(pool_ids - used)

        if missing:
            logger.debug(
                "Rejected complete solution by pool-coverage policy | missing=%s | solution=%s",
                missing,
                solution_repr(dict(solution)),
            )
            return False

        return True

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
            domains_summary(pruned),
        )
        return pruned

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

        dom_obj = Domain.from_mapping(domains)
        selector = LetterSelector(problem, dom_obj, use_frequency=self.use_frequency)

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
            sL = str(L)
            scid = str(cid)
            if allowed is not None and sL not in allowed:
                continue
            if scid in problem.fpool:
                out[sL] = problem.fpool[scid]
                continue
            # SynRBL-inferred structures are concrete SMILES that may not be
            # present in the original formula pool. Parse them on demand so
            # exact formula constraints can still validate inferred branches.
            try:
                out[sL] = HillFormula.from_smiles(scid, sum_comp=True)
            except Exception:
                pass
        return out

    def _formula_assignment_with_hints(
        self,
        problem: Problem,
        state: PartialAssignment,
        *,
        letters: Optional[Set[str]] = None,
        formula_hints: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        out = self._formula_assignment_for_known(problem, state, letters=letters)
        allowed = set(letters) if letters is not None else None
        for L, form in dict(formula_hints or {}).items():
            sL = str(L)
            if allowed is not None and sL not in allowed:
                continue
            if sL not in out and form is not None:
                out[sL] = form
        return out

    def _temp_assignment_with_hints(
        self,
        state: PartialAssignment,
        *,
        letters: Set[str],
        structure_hints: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, str]:
        out: Dict[str, str] = {
            str(L): str(state.known[L])
            for L in letters
            if L in state.known
        }
        for L, struct in dict(structure_hints or {}).items():
            sL = str(L)
            if sL in letters and sL not in out and struct is not None:
                out[sL] = str(struct)
        return out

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
        domains: Optional[Dict[str, List[str]]] = None,
    ) -> bool:
        """
        Check exact constraints on reactions that are fully determined by known
        assignments or by branch-local inferred unknown structures/formulas.

        Reactions involving unresolved unknown letters are skipped unless the
        partial-unknown pruner can infer a concrete structure/formula hint.
        """
        map_rxn2temp = None
        inferred_formula_hints: Dict[str, Any] = {}
        inferred_structure_hints: Dict[str, str] = {}

        if domains is not None:
            partial_pruner = PartialUnknownPruner(
                unknown_token=self._unknown_token(problem),
                use_rbl_structure_inference=self.use_rbl_structure_inference,
                rbl_implicit_temp=self.rbl_implicit_temp,
                allow_reuse=self.allow_reuse,
                allow_reverse_inference=self.allow_reverse_inference,
            )
            if getattr(problem, "tpool", None):
                map_rxn2temp = self._get_rxn2temp(problem)
            _, contradiction = partial_pruner.iterative_prune(
                problem,
                domains=domains,
                assigned=state.as_dict(),
                max_iters=3,
                rxn2temp_map=map_rxn2temp,
            )
            if contradiction:
                logger.debug(
                    "Exact-check prepass contradiction from partial-unknown pruner | state=%s | detail=%s",
                    state_repr(state),
                    partial_pruner.last_contradiction,
                )
                return False

            inferred_formula_hints = {
                str(L): payload.get("hill_formula")
                for L, payload in dict(partial_pruner.last_unknown_formula_hints).items()
                if payload.get("hill_formula") is not None
            }
            inferred_structure_hints = {
                str(L): str(payload.get("structure"))
                for L, payload in dict(partial_pruner.last_unknown_structure_hints).items()
                if payload.get("structure") is not None
            }

        for rx in problem.reactions:
            letters_in_rx = self._reaction_letters(rx)

            formula_assignment = self._formula_assignment_with_hints(
                problem,
                state,
                letters=letters_in_rx,
                formula_hints=inferred_formula_hints,
            )
            temp_assignment = self._temp_assignment_with_hints(
                state,
                letters=letters_in_rx,
                structure_hints=inferred_structure_hints,
            )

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

                        if not all(L in temp_assignment for L in letters_in_rx):
                            continue

                        ok = bool(
                            cons.check(
                                rx,
                                temp_assignment,
                                rxn2temp=map_rxn2temp,
                            )
                        )
                    else:
                        if not all(L in formula_assignment for L in letters_in_rx):
                            continue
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
                        "Exact constraint failed | constraint=%s | reaction=%r | state=%s | inferred_structures=%s",
                        cons_name,
                        rx,
                        state_repr(state),
                        inferred_structure_hints,
                    )
                    return False

        return True

    def _assignment_signature(self, state: PartialAssignment) -> Tuple[Tuple[str, str], ...]:
        return tuple(sorted((str(k), str(v)) for k, v in state.as_dict().items()))

    @staticmethod
    def _domains_signature(
        domains: Optional[Mapping[str, Sequence[str]]],
    ) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
        if domains is None:
            return tuple()
        return tuple(
            sorted(
                (str(k), tuple(str(v) for v in vals))
                for k, vals in dict(domains).items()
            )
        )

    def _pool_value_rank(self, problem: Problem) -> Dict[str, int]:
        key = id(problem)
        cached = self._pool_order_cache.get(key)
        if cached is not None:
            return cached
        rank: Dict[str, int] = {}
        for idx, value in enumerate(str(k) for k in getattr(problem, "fpool", {}).keys()):
            rank[value] = idx
        rank[self._unknown_token(problem)] = len(rank)
        self._pool_order_cache[key] = rank
        return rank

    def _value_rank(self, problem: Problem, value: str) -> Tuple[int, str]:
        sval = str(value)
        rank = self._pool_value_rank(problem)
        if sval in rank:
            return (rank[sval], sval)
        return (len(rank) + 1, sval)

    def _violates_symmetry_policy(
        self,
        problem: Problem,
        state: PartialAssignment,
        letter: str,
        value: str,
    ) -> bool:
        """Conservative orbit symmetry breaker shared by BFS and DFS."""
        if not self.use_symmetry_breaking:
            return False

        sletter = str(letter)
        current_rank = self._value_rank(problem, str(value))
        assigned = state.as_dict()

        for orbit in getattr(problem, "symmetry_orbits", tuple()) or tuple():
            members = tuple(sorted(str(x) for x in orbit))
            if sletter not in members or len(members) < 2:
                continue
            pos = members.index(sletter)

            for prev in members[:pos]:
                if prev in assigned and self._value_rank(problem, assigned[prev]) > current_rank:
                    logger.debug(
                        "Reject %s=%s by orbit breaker: previous %s=%s has larger rank",
                        sletter,
                        value,
                        prev,
                        assigned[prev],
                    )
                    return True

            for nxt in members[pos + 1:]:
                if nxt in assigned and current_rank > self._value_rank(problem, assigned[nxt]):
                    logger.debug(
                        "Reject %s=%s by orbit breaker: next %s=%s has smaller rank",
                        sletter,
                        value,
                        nxt,
                        assigned[nxt],
                    )
                    return True

        return False

    def _ordered_candidate_values(
        self,
        problem: Problem,
        letter: str,
        domains: Dict[str, List[str]],
        state: PartialAssignment,
    ) -> List[str]:
        vals = self._candidate_values(problem, letter, domains)
        unused = self._unused_pool_ids(problem, state) if self.require_all_pool_used else set()
        unk = self._unknown_token(problem)

        def key(v: str) -> Tuple[int, int, Tuple[int, str]]:
            sv = str(v)
            unused_priority = 0 if sv in unused else 1
            unknown_priority = 1 if (sv == unk and self.infer_all_unknown) else 0
            return (unused_priority, unknown_priority, self._value_rank(problem, sv))

        return sorted(vals, key=key)

    def _check_exact_constraints_cached(
        self,
        problem: Problem,
        state: PartialAssignment,
        domains: Optional[Dict[str, List[str]]] = None,
    ) -> bool:
        if not self.enable_caching:
            return self._check_exact_constraints(problem, state, domains)
        key = (self._assignment_signature(state), self._domains_signature(domains))
        cached = self._exact_check_cache.get(key)
        if cached is not None:
            return cached
        ok = self._check_exact_constraints(problem, state, domains)
        self._exact_check_cache[key] = ok
        return ok

    def _check_solution_mapping_exact_constraints_cached(
        self,
        problem: Problem,
        solution: Mapping[str, str],
    ) -> bool:
        if not self.enable_caching:
            return self._check_solution_mapping_exact_constraints(problem, solution)
        key = tuple(sorted((str(k), str(v)) for k, v in solution.items()))
        cached = self._final_exact_cache.get(key)
        if cached is not None:
            return cached
        ok = self._check_solution_mapping_exact_constraints(problem, solution)
        self._final_exact_cache[key] = ok
        return ok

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
            state_repr(new_state),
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
            max_iters=self.domain_prune_max_iters,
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

        partial_pruner = PartialUnknownPruner(
            unknown_token=self._unknown_token(problem),
            use_rbl_structure_inference=self.use_rbl_structure_inference,
            rbl_implicit_temp=self.rbl_implicit_temp,
            allow_reuse=self.allow_reuse,
            allow_reverse_inference=self.allow_reverse_inference,
        )
        pruned_domains, contradiction = partial_pruner.iterative_prune(
            problem,
            domains=pruned_domains,
            assigned=assigned_map,
            max_iters=self.partial_unknown_prune_max_iters,
            rxn2temp_map=self._get_rxn2temp(problem) if getattr(problem, "tpool", None) else None,
        )
        if contradiction:
            logger.debug(
                "Propagation contradiction in partial-unknown pruner | state=%s | detail=%s",
                state_repr(state),
                partial_pruner.last_contradiction,
            )
            return None

        for L in problem.letters:
            if not pruned_domains.get(L, []):
                logger.debug(
                    "Propagation wipe-out at letter %s | state=%s",
                    L,
                    state_repr(state),
                )
                return None

        for L, v in assigned_map.items():
            if not pruned_domains.get(str(L), []):
                logger.debug(
                    "Assigned letter %s lost all candidates after propagation | state=%s",
                    L,
                    state_repr(state),
                )
                return None
            pruned_domains[str(L)] = [str(v)]

        final_domains = {k: list(v) for k, v in pruned_domains.items()}
        log_domains(logger, final_domains, title="Branch-local domains after pruning")
        return final_domains

    def _state_score(
        self,
        problem: Problem,
        state: PartialAssignment,
    ) -> Tuple[int, int, int, int, Tuple[Tuple[str, str], ...]]:
        """
        Return a ranking key for beam search.

        Partial-unknown mode must not blindly penalize ``__UNKNOWN__`` branches:
        when ``require_all_pool_used=True`` and there are more letters than pool
        molecules, some unknown/latent species are expected and may later be
        resolved by SynRBL.  The previous score preferred known pool assignments
        first, which can drop the only recoverable branch under a finite beam.

        Preference order:

        1. more assigned letters;
        2. unknown count up to the expected latent-species budget;
        3. more distinct used pool values;
        4. fewer unknowns beyond that budget;
        5. deterministic alphabetical tie-break.
        """
        assigned_n = len(state.assigned_letters())
        unknown_n = len(state.unknown)
        used_pool_n = len(self._used_pool_ids(problem, state))
        target_unknown_n = (
            max(0, len(problem.letters) - len(problem.fpool))
            if self.require_all_pool_used
            else 0
        )
        useful_unknown_n = min(unknown_n, target_unknown_n)
        excess_unknown_n = max(0, unknown_n - target_unknown_n)
        alpha = tuple(sorted(state.as_dict().items()))
        return (assigned_n, useful_unknown_n, used_pool_n, -excess_unknown_n, alpha)

    @staticmethod
    def _solution_sort_key(
        solution: Mapping[str, str],
        *,
        unknown_token: str,
    ) -> Tuple[int, int, Tuple[Tuple[str, str], ...]]:
        known_n = sum(1 for v in solution.values() if str(v) != str(unknown_token))
        unknown_n = sum(1 for v in solution.values() if str(v) == str(unknown_token))
        alpha = tuple(sorted((str(k), str(v)) for k, v in solution.items()))
        return (known_n, -unknown_n, alpha)

    @staticmethod
    def _sorted_solution_dict(solution: Mapping[str, str]) -> Dict[str, str]:
        return {str(k): str(v) for k, v in sorted(((str(k), str(v)) for k, v in solution.items()), key=lambda x: x[0])}


    @staticmethod
    def _canonical_solution_signature(
        problem: Problem,
        solution: Mapping[str, str],
    ) -> Tuple[Any, ...]:
        """
        Canonicalize a solution modulo problem symmetry orbits.

        Values inside each orbit are treated as an unordered multiset, so A/B
        swaps in the same symmetry orbit collapse to the same signature.
        """
        orbit_entries: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = []
        covered: Set[str] = set()

        for orb in getattr(problem, "symmetry_orbits", tuple()) or tuple():
            letters = tuple(sorted(str(x) for x in orb))
            values = tuple(sorted(str(solution.get(L, "")) for L in letters))
            orbit_entries.append((letters, values))
            covered.update(letters)

        singleton_entries = tuple(
            sorted(
                (str(L), str(solution.get(L, "")))
                for L in problem.letters
                if str(L) not in covered
            )
        )

        return tuple(sorted(orbit_entries)) + ("__SINGLES__", singleton_entries)

    def _collapse_solutions_by_orbit(
        self,
        problem: Problem,
        solutions: Sequence[Mapping[str, str]],
    ) -> List[Dict[str, Any]]:
        if not solutions:
            return []

        buckets: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        for idx, sol in enumerate(solutions):
            sorted_sol = self._sorted_solution_dict(sol)
            signature = self._canonical_solution_signature(problem, sorted_sol)
            if signature not in buckets:
                buckets[signature] = {
                    "solution_indices": [],
                    "representative_solution": dict(sorted_sol),
                    "all_solutions": [],
                }
            buckets[signature]["solution_indices"].append(int(idx))
            buckets[signature]["all_solutions"].append(dict(sorted_sol))

            current_rep = buckets[signature]["representative_solution"]
            if self._solution_sort_key(sorted_sol, unknown_token=self._unknown_token(problem)) > self._solution_sort_key(
                current_rep,
                unknown_token=self._unknown_token(problem),
            ):
                buckets[signature]["representative_solution"] = dict(sorted_sol)

        groups = list(buckets.values())
        for g in groups:
            g["representative_solution"] = self._sorted_solution_dict(g["representative_solution"])
            g["all_solutions"] = [self._sorted_solution_dict(sol) for sol in g["all_solutions"]]
            g["all_solutions"].sort(
                key=lambda sol: self._solution_sort_key(sol, unknown_token=self._unknown_token(problem)),
                reverse=True,
            )
        groups.sort(
            key=lambda g: self._solution_sort_key(
                g["representative_solution"],
                unknown_token=self._unknown_token(problem),
            ),
            reverse=True,
        )
        return groups

    @staticmethod
    def _collapsed_support(
        problem: Problem,
        grouped_solutions: Sequence[Mapping[str, Any]],
    ) -> Dict[str, List[str]]:
        support: Dict[str, Set[str]] = {str(L): set() for L in problem.letters}
        for group in grouped_solutions:
            rep = dict(group.get("representative_solution", {}))
            for L in problem.letters:
                if str(L) in rep:
                    support[str(L)].add(str(rep[str(L)]))
        return {L: sorted(vals) for L, vals in support.items()}

    def _annotate_missing_species_suggestions(
        self,
        problem: Problem,
        grouped_solutions: Sequence[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        annotated: List[Dict[str, Any]] = []
        for group in grouped_solutions:
            item = dict(group)
            rep = dict(item.get("representative_solution", {}))
            sugg = PartialUnknownPruner(
                unknown_token=self._unknown_token(problem),
                use_rbl_structure_inference=self.use_rbl_structure_inference,
                rbl_implicit_temp=self.rbl_implicit_temp,
                allow_reuse=self.allow_reuse,
                allow_reverse_inference=self.allow_reverse_inference,
            ).infer_missing_species(
                problem,
                rep,
                rxn2temp_map=self._get_rxn2temp(problem) if getattr(problem, "tpool", None) else None,
            )
            item["missing_species_suggestions"] = sugg
            annotated.append(item)
        return annotated

    @staticmethod
    def _collect_inferred_structure_suggestions(
        grouped_solutions: Sequence[Mapping[str, Any]],
    ) -> Dict[str, List[str]]:
        support: Dict[str, Set[str]] = {}
        for group in grouped_solutions:
            sugg = dict(group.get("missing_species_suggestions", {}))
            per_letter = dict(sugg.get("per_letter", {}))
            for L, payload in per_letter.items():
                vals = []
                if payload.get("structure") is not None:
                    vals.append(str(payload.get("structure")))
                vals.extend(str(x) for x in payload.get("structures", []) if x is not None)
                if not vals:
                    continue
                support.setdefault(str(L), set()).update(vals)
        return {str(L): sorted(vs) for L, vs in sorted(support.items())}


    def _check_solution_mapping_exact_constraints(
        self,
        problem: Problem,
        solution: Mapping[str, str],
    ) -> bool:
        """Check exact constraints on a concrete/partially concrete solution map.

        Unlike ``_check_exact_constraints``, this helper accepts final SynRBL
        inference branches whose values may be concrete SMILES absent from the
        original pool.  Formula constraints parse those SMILES on demand through
        ``HillFormula.from_smiles(value, sum_comp=True)``; template constraints
        receive the SMILES directly.
        """
        unk = self._unknown_token(problem)
        map_rxn2temp = self._get_rxn2temp(problem) if getattr(problem, "tpool", None) else None

        for rx in problem.reactions:
            letters_in_rx = self._reaction_letters(rx)
            formula_assignment: Dict[str, Any] = {}
            temp_assignment: Dict[str, str] = {}

            for L in letters_in_rx:
                val = str(solution.get(str(L), unk))
                if val == unk:
                    continue
                temp_assignment[str(L)] = val
                if val in problem.fpool:
                    formula_assignment[str(L)] = problem.fpool[val]
                else:
                    try:
                        formula_assignment[str(L)] = HillFormula.from_smiles(val, sum_comp=True)
                    except Exception:
                        pass

            for cons in self.constraints:
                cons_name = getattr(cons, "name", cons.__class__.__name__)
                try:
                    is_temp = "temp" in str(cons_name).lower()
                    if is_temp:
                        if not getattr(problem, "tpool", None):
                            continue
                        if map_rxn2temp is None:
                            return False
                        if not all(L in temp_assignment for L in letters_in_rx):
                            continue
                        ok = bool(cons.check(rx, temp_assignment, rxn2temp=map_rxn2temp))
                    else:
                        if not all(L in formula_assignment for L in letters_in_rx):
                            continue
                        ok = bool(cons.check(rx, formula_assignment))
                except Exception as exc:
                    logger.debug(
                        "Constraint %s raised %r during inferred-solution validation; treated as pass",
                        cons_name,
                        exc,
                    )
                    ok = True
                if not ok:
                    logger.debug(
                        "Exact constraint failed for inferred solution | constraint=%s | reaction=%r | solution=%s",
                        cons_name,
                        rx,
                        solution_repr(dict(solution)),
                    )
                    return False
        return True

    def _expand_solution_by_rbl_inference(
        self,
        problem: Problem,
        solution: Mapping[str, str],
        domains: Optional[Mapping[str, Sequence[str]]] = None,
    ) -> List[Dict[str, Any]]:
        """Run finalization-time SynRBL unknown inference and return certificates."""
        unk = self._unknown_token(problem)
        if not self.use_rbl_structure_inference or not any(str(v) == unk for v in solution.values()):
            return [{
                "raw_assignment": self._sorted_solution_dict(solution),
                "final_assignment": self._sorted_solution_dict(solution),
                "inferred_smiles": {},
                "inference_candidates": {},
                "inferable_unknowns": [],
                "uninferable_unknowns": [str(k) for k, v in solution.items() if str(v) == unk],
                "unreachable_unknowns": [],
                "unknown_diagnostics": {},
                "steps": [],
                "exact_constraints_ok": self._check_solution_mapping_exact_constraints_cached(problem, solution),
                "truncated": False,
            }]

        engine = PartialUnknownRBLInferenceEngine(
            unknown_token=unk,
            allow_reuse=self.allow_reuse,
            implicit_temp=self.rbl_implicit_temp,
            remove_aam=True,
            max_branches=self.max_rbl_inference_branches,
            exact_checker=lambda sol: self._check_solution_mapping_exact_constraints_cached(problem, sol),
            search_mode=self.search_mode,
            allow_reverse_inference=self.allow_reverse_inference,
        )
        return engine.expand_assignment(
            problem,
            solution,
            domains=domains,
            rxn2temp_map=self._get_rxn2temp(problem) if getattr(problem, "tpool", None) else None,
        )


    def _empty_result(
        self,
        *,
        start: float,
        info: Dict[str, Any],
        backend: str = "partial_unknown",
    ) -> PartialUnknownSolveResult:
        elapsed = perf_counter() - start
        base = SolveResult(
            solutions=[],
            elapsed_sec=elapsed,
            backend=backend,
            info=info,
        )
        result = PartialUnknownSolveResult.from_base(base)
        log_result_info(logger, result.info, result.solutions)
        log_partial_unknown_result(logger, result)
        return result

    def _initial_domains(self, problem: Problem) -> Optional[Dict[str, List[str]]]:
        init_domains = DomainPruner(
            mass_pruning=self.use_mass_pruning,
            mass_decimals=self.mass_decimals,
        ).iterative_prune(problem, max_iters=self.domain_prune_max_iters)

        init_domains = self._apply_initial_poset_pruning(problem, init_domains)

        init_partial_pruner = PartialUnknownPruner(
            unknown_token=self._unknown_token(problem),
            use_rbl_structure_inference=self.use_rbl_structure_inference,
            rbl_implicit_temp=self.rbl_implicit_temp,
            allow_reuse=self.allow_reuse,
            allow_reverse_inference=self.allow_reverse_inference,
        )
        init_domains, init_contradiction = init_partial_pruner.iterative_prune(
            problem,
            domains=init_domains,
            assigned=None,
            max_iters=self.partial_unknown_prune_max_iters,
            rxn2temp_map=self._get_rxn2temp(problem) if getattr(problem, "tpool", None) else None,
        )
        if init_contradiction:
            logger.info(
                "Initial partial-unknown pruning found a contradiction: %s",
                init_partial_pruner.last_contradiction,
            )
            return None

        for L in problem.letters:
            if not init_domains.get(str(L), []):
                logger.info("Initial pruning produced an empty domain for %s", L)
                return None

        log_domains(logger, init_domains, title="Initial domains after pruning")
        return {str(k): list(v) for k, v in init_domains.items()}

    def _expand_branch(
        self,
        problem: Problem,
        state: PartialAssignment,
        domains: Dict[str, List[str]],
        letter: str,
    ) -> List[Tuple[PartialAssignment, Dict[str, List[str]]]]:
        candidate_values = self._ordered_candidate_values(problem, letter, domains, state)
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

            if self._violates_symmetry_policy(problem, state, letter, value):
                logger.debug("Rejected %s=%s by symmetry-breaking policy", letter, value)
                continue

            new_state, new_domains = self._apply_value(
                problem,
                state,
                domains,
                letter,
                value,
            )

            if not self._pool_usage_possible(problem, new_state):
                logger.debug(
                    "Rejected %s=%s by pool-coverage feasibility check",
                    letter,
                    value,
                )
                continue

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

            if not self._check_exact_constraints_cached(problem, new_state, propagated_domains):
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
                state_repr(new_state),
            )
            branch_items.append((new_state, propagated_domains))

        branch_items.sort(
            key=lambda item: self._state_score(problem, item[0]),
            reverse=True,
        )
        if self.beam_width > 0:
            branch_items = branch_items[: self.beam_width]
        return branch_items

    def _push_frontier(
        self,
        frontier: Deque[Tuple[PartialAssignment, Dict[str, List[str]]]],
        items: Sequence[Tuple[PartialAssignment, Dict[str, List[str]]]],
    ) -> None:
        if self.search_mode == "dfs":
            # Items are sorted best-first. Reverse them before pushing so the best
            # item is popped first from the stack.
            for item in reversed(list(items)):
                frontier.append(item)
        else:
            for item in items:
                frontier.append(item)

    def _pop_frontier(
        self,
        problem: Problem,
        frontier: Deque[Tuple[PartialAssignment, Dict[str, List[str]]]],
    ) -> Tuple[PartialAssignment, Dict[str, List[str]]]:
        if self.search_mode == "dfs":
            return frontier.pop()
        if self.search_mode == "beam":
            best_idx = 0
            best_score = None
            for idx, (state, _) in enumerate(frontier):
                score = self._state_score(problem, state)
                if best_score is None or score > best_score:
                    best_idx = idx
                    best_score = score
            frontier.rotate(-best_idx)
            item = frontier.popleft()
            frontier.rotate(best_idx)
            return item
        return frontier.popleft()

    def solve(
        self,
        problem: Problem,
        stop_at_first: bool = False,
    ) -> SolveResult:
        """
        Solve a partial-unknown instance with a shared propagation core and a
        selectable frontier policy.

        ``search_mode='bfs'`` uses queue expansion, ``search_mode='dfs'`` uses
        stack/backtracking expansion, and ``search_mode='beam'`` keeps the older
        score-prioritized frontier behavior.  All modes use the same exact checks,
        mass/poset pruning, partial-unknown residual pruning, orbit symmetry
        breaker, and SynRBL/SynReactor final inference path.
        """
        start = perf_counter()
        self._rxn2temp_cache = None
        self._exact_check_cache = {}
        self._final_exact_cache = {}
        self._pool_order_cache = {}

        logger.info(
            (
                "Starting PartialUnknownSolver | letters=%d reactions=%d "
                "search_mode=%s beam_width=%d max_states=%d max_solutions=%d "
                "mass_pruning=%s poset=%s symmetry_breaking=%s allow_unknown=%s "
                "allow_reuse=%s require_all_pool_used=%s infer_all_unknown=%s "
                "rbl=%s reverse_inference=%s"
            ),
            len(problem.letters),
            len(problem.reactions),
            self.search_mode,
            self.beam_width,
            self.max_states,
            self.max_solutions,
            self.use_mass_pruning,
            self.use_poset_pruning,
            self.use_symmetry_breaking,
            self._allow_unknown(problem),
            self.allow_reuse,
            self.require_all_pool_used,
            self.infer_all_unknown,
            self.use_rbl_structure_inference,
            self.allow_reverse_inference,
        )

        if self.require_all_pool_used and len(problem.fpool) > len(problem.letters):
            logger.info(
                (
                    "Full pool coverage is impossible: pool has %d molecule(s) but "
                    "problem has only %d letter(s)"
                ),
                len(problem.fpool),
                len(problem.letters),
            )
            return self._empty_result(
                start=start,
                info={
                    "solution_count": 0,
                    "states_explored": 0,
                    "frontier_remaining": 0,
                    "search_mode": self.search_mode,
                    "require_all_pool_used": True,
                    "pool_coverage_impossible": True,
                    "pool_size": len(problem.fpool),
                    "letter_count": len(problem.letters),
                },
            )

        init_domains = self._initial_domains(problem)
        if init_domains is None:
            return self._empty_result(
                start=start,
                info={
                    "solution_count": 0,
                    "states_explored": 0,
                    "frontier_remaining": 0,
                    "search_mode": self.search_mode,
                    "initial_contradiction": True,
                    "allow_reuse": self.allow_reuse,
                    "require_all_pool_used": self.require_all_pool_used,
                },
            )

        frontier: Deque[Tuple[PartialAssignment, Dict[str, List[str]]]] = deque([
            (PartialAssignment(), {k: list(v) for k, v in init_domains.items()})
        ])
        solutions: List[Dict[str, str]] = []
        solution_signatures: Set[Tuple[Tuple[str, str], ...]] = set()
        unknown_inference_certificates: List[Dict[str, Any]] = []
        rbl_rejected_inference_certificates: List[Dict[str, Any]] = []
        explored = 0
        rejected_by_pool_coverage = 0
        rejected_by_unresolved_unknown = 0
        unk = self._unknown_token(problem)

        logger.info("Initial frontier size: %d", len(frontier))

        while frontier and explored < self.max_states:
            state, domains = self._pop_frontier(problem, frontier)
            explored += 1

            logger.debug(
                "Explore state #%d | frontier_after_pop=%d | mode=%s | %s",
                explored,
                len(frontier),
                self.search_mode,
                state_repr(state),
            )
            logger.debug("Current domain sizes: %s", domains_summary(domains))

            if not self._pool_usage_possible(problem, state):
                continue

            letter = self._next_letter(problem, state, domains)
            if letter is None:
                raw_sol = state.finalize(problem.letters, unk)
                inference_certs = self._expand_solution_by_rbl_inference(
                    problem,
                    raw_sol,
                    domains=domains,
                )

                accepted_any = False
                for cert in inference_certs:
                    final_assignment = dict(cert.get("final_assignment", raw_sol))
                    has_unknown = any(str(v) == unk for v in final_assignment.values())

                    if self.infer_all_unknown and has_unknown:
                        rejected_by_unresolved_unknown += 1
                        rbl_rejected_inference_certificates.append(dict(cert))
                        continue

                    if not bool(cert.get("exact_constraints_ok", True)):
                        rbl_rejected_inference_certificates.append(dict(cert))
                        continue

                    sol = self._sorted_solution_dict(final_assignment)

                    if not self._final_solution_uses_all_pool(problem, sol):
                        rejected_by_pool_coverage += 1
                        continue

                    sig = tuple(sorted(sol.items()))
                    if sig not in solution_signatures:
                        solution_signatures.add(sig)
                        solutions.append(sol)
                        unknown_inference_certificates.append(dict(cert))
                        accepted_any = True
                        logger.info(
                            "Found solution #%d at explored state %d: %s",
                            len(solutions),
                            explored,
                            solution_repr(sol),
                        )

                    if len(solutions) >= self.max_solutions:
                        logger.info(
                            "Reached max_solutions=%d; truncating search output",
                            self.max_solutions,
                        )
                        break

                if stop_at_first and accepted_any:
                    logger.info("Stopping at first solution as requested")
                    break
                if len(solutions) >= self.max_solutions:
                    break
                continue

            branch_items = self._expand_branch(problem, state, domains, letter)
            if not branch_items:
                logger.debug(
                    "Dead end at state #%d while branching on %s | state=%s",
                    explored,
                    letter,
                    state_repr(state),
                )
                continue

            self._push_frontier(frontier, branch_items)
            logger.debug(
                "Expanded %s into %d valid branch(es); frontier_now=%d",
                letter,
                len(branch_items),
                len(frontier),
            )

        if explored >= self.max_states and frontier:
            logger.info(
                "Search stopped because max_states=%d was reached with %d state(s) still in frontier",
                self.max_states,
                len(frontier),
            )

        raw_solutions = [dict(sol) for sol in solutions]
        raw_solutions.sort(
            key=lambda sol: self._solution_sort_key(sol, unknown_token=unk),
            reverse=True,
        )

        orbit_groups = self._collapse_solutions_by_orbit(problem, raw_solutions)
        orbit_groups = self._annotate_missing_species_suggestions(problem, orbit_groups)
        collapsed_support = self._collapsed_support(problem, orbit_groups)
        representative_solutions = [
            self._sorted_solution_dict(group["representative_solution"]) for group in orbit_groups
        ]
        inferred_structure_suggestions = self._collect_inferred_structure_suggestions(orbit_groups)

        inferable_unknown_letters = sorted({
            str(L)
            for cert in unknown_inference_certificates
            for L in dict(cert.get("inferred_smiles", {})).keys()
        })
        uninferable_unknown_letters = sorted({
            str(L)
            for cert in unknown_inference_certificates + rbl_rejected_inference_certificates
            for L in cert.get("uninferable_unknowns", [])
        })
        unreachable_unknown_letters = sorted({
            str(L)
            for cert in unknown_inference_certificates + rbl_rejected_inference_certificates
            for L in cert.get("unreachable_unknowns", [])
        })
        elapsed = perf_counter() - start

        info: Dict[str, Any] = {
            "solution_count": len(representative_solutions),
            "raw_solution_count": len(raw_solutions),
            "states_explored": explored,
            "frontier_remaining": len(frontier),
            "search_mode": self.search_mode,
            "beam_width": self.beam_width,
            "allow_reuse": self.allow_reuse,
            "require_all_pool_used": self.require_all_pool_used,
            "infer_all_unknown": self.infer_all_unknown,
            "allow_reverse_inference": self.allow_reverse_inference,
            "use_symmetry_breaking": self.use_symmetry_breaking,
            "pool_size": len(problem.fpool),
            "used_pool_count_in_best_solution": (
                len({v for v in representative_solutions[0].values() if v in problem.fpool})
                if representative_solutions
                else 0
            ),
            "rejected_complete_solutions_by_pool_coverage": rejected_by_pool_coverage,
            "rejected_complete_solutions_by_unresolved_unknown": rejected_by_unresolved_unknown,
            "orbit_collapsed_solution_count": len(orbit_groups),
            "orbit_solution_classes": orbit_groups,
            "collapsed_support": collapsed_support,
            "inferred_structure_suggestions": inferred_structure_suggestions,
            "unknown_inference_certificates": unknown_inference_certificates,
            "rbl_rejected_inference_certificates": rbl_rejected_inference_certificates,
            "inferable_unknown_letters": inferable_unknown_letters,
            "uninferable_unknown_letters": uninferable_unknown_letters,
            "unreachable_unknown_letters": unreachable_unknown_letters,
            "max_rbl_inference_branches": self.max_rbl_inference_branches,
            "exact_check_cache_size": len(self._exact_check_cache),
            "final_exact_check_cache_size": len(self._final_exact_cache),
            "partial_unknown_suggestion_model": "exact_residual_formula_plus_rbl_rebalance",
        }
        if self.use_poset_pruning and getattr(problem, "mass_poset", None):
            info["poset_pruning"] = True
            info["poset_lt_edges"] = (
                len(problem.mass_poset.lt_edges)
                if problem.mass_poset is not None
                else 0
            )
            info["poset_eq_classes"] = (
                len(problem.mass_poset.eq_classes)
                if problem.mass_poset is not None
                else 0
            )

        log_finish_solver(
            logger,
            solver_name="PartialUnknownSolver",
            solutions_n=len(representative_solutions),
            elapsed=elapsed,
            explored=explored,
        )

        base = SolveResult(
            solutions=representative_solutions,
            elapsed_sec=elapsed,
            backend="partial_unknown",
            info=info,
        )
        result = PartialUnknownSolveResult.from_base(base)

        log_result_info(logger, result.info, result.solutions)
        log_partial_unknown_result(logger, result)
        return result
