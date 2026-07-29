"""Implementation helpers for :mod:`syndoku.solvers.backtrack`."""

from __future__ import annotations

import logging
from inspect import Parameter, signature
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from collections import Counter, defaultdict

from ..models.result import SolveResult
from ..models.domain import Domain
from ..propagation.domain_pruner import DomainPruner
from ..search.letter_selector import LetterSelector
from ..models.problem import Problem
from ..models.problem_analysis import ProblemAnalysis, ProblemAnalyzer
from ..models.search_state import SearchState
from ..chem.reaction import Reaction
from ..templates.applicability import (
    TemplateExecutionCache,
    TemplateUseIndex,
    rxn2temp,
)
from ..templates.backend import (
    CompositeReactionBackend,
    ReactionBackend,
    SynReactorBackend,
)
from ..validation.base import Constraint
from ..search.tuple_constraint import TupleConstraint
from ..symmetry import SymmetryBreaking
from ..utils.trace import PruningTrace
from ..utils.log_helpers import log_pruning_traces


logger = logging.getLogger(__name__)


class BacktrackSolver:
    """
    Constraint-solving backtracker with domain propagation.

    The complete problem is solved in one search so all-different and
    propagation state remain global.

    Domain pruning behavior
    -----------------------

    Initial pruning is always global.

    Recursive pruning can be either:

    - frontier-based, when ``frontier=True``
    - global at every recursive branch, when ``frontier=False``

    In frontier mode, after assigning a letter ``L``, only reactions touched by
    ``L`` and other newly changed letters are reconsidered by
    :class:`DomainPruner`.
    """

    def __init__(
        self,
        *,
        atom: Optional[Constraint] = None,
        temp: Optional[Constraint] = None,
        mass: bool = True,
        decimals: int = 5,
        composition: Optional[bool] = None,
        io: bool = True,
        frontier: bool = True,
        sbds: bool = True,
        sbdd: bool = True,
        lex_leader: bool = True,
        max_iters: int = 3,
        rule_backend: Optional[ReactionBackend] = None,
        propagate_temp: bool = False,
        rule_relaxed: bool = True,
        output_permutations: bool = True,
        max_rule_tuples: int = 200,
        explicit_h: Optional[bool] = None,
        implicit_temp: Optional[bool] = None,
    ) -> None:
        """
        Initialize the backtracking solver.

        :param atom: Optional atom-balance validator.
        :type atom: Optional[Constraint]
        :param temp: Optional reaction-template validator.
        :type temp: Optional[Constraint]
        :param mass: Whether to enable mass propagation in
            :class:`DomainPruner`.
        :type mass: bool
        :param decimals: Decimal precision used for mass scaling.
        :type decimals: int
        :param composition: Enable the paper's componentwise
            composition-subset DAG pruning. If ``None``, enable it when an
            ``AtomBalance`` constraint is present.
        :type composition: Optional[bool]
        :param io: Whether to enable isomer & oligomer pruning.
        :type io: bool
        :param frontier: Whether recursive domain pruning should use
            affected-letter frontier propagation.
        :type frontier: bool
        :param sbds: Enable SBDS.
        :type sbds: bool
        :param sbdd: Enable SBDD.
        :type sbdd: bool
        :param lex_leader: Enable orbit-order / lex-leader pruning.
        :type lex_leader: bool
        :param rule_backend: Backend used to execute reaction templates during
            complete-side rule propagation.
        :type rule_backend: Optional[ReactionBackend]
        :param propagate_temp: Whether normal closed-domain solving
            should execute a fully assigned reaction LHS immediately and
            intersect generated products with RHS domains. This is independent
            of unknown-mode generation.
        :type propagate_temp: bool
        :param rule_relaxed: Whether template arity matching is relaxed.
        :type rule_relaxed: bool
        :param output_permutations: Whether multi-output rule results are
            stored with output permutations.
        :type output_permutations: bool
        :param max_rule_tuples: Maximum generated tuples kept for one
            complete-side rule application.
        :type max_rule_tuples: int
        :param explicit_h: Optional SynReactor explicit-H override for exact
            template validation.
        :type explicit_h: Optional[bool]
        :param implicit_temp: Optional SynReactor implicit-template override
            for exact template validation.
        :type implicit_temp: Optional[bool]
        """
        self.atom = atom
        self.temp = temp
        self.validations: Tuple[Constraint, ...] = tuple(
            validation for validation in (atom, temp) if validation is not None
        )

        self.mass: bool = bool(mass)
        self.decimals: int = int(decimals)
        self.composition: bool = (
            atom is not None if composition is None else bool(composition)
        )

        self.io: bool = bool(io)
        self.frontier: bool = bool(frontier)

        self.sbds: bool = bool(sbds)
        self.sbdd: bool = bool(sbdd)
        self.lex_leader: bool = bool(lex_leader)
        self.symmetry: Optional[SymmetryBreaking] = None
        self.last_analysis: Optional[ProblemAnalysis] = None

        self.max_iters: int = int(max_iters)

        self.rule_backend: Optional[ReactionBackend] = rule_backend
        self.propagate_temp: bool = bool(propagate_temp)
        self.rule_relaxed: bool = bool(rule_relaxed)
        self.output_permutations: bool = bool(output_permutations)
        self.max_rule_tuples: int = int(max_rule_tuples)
        self.explicit_h: Optional[bool] = explicit_h
        self.implicit_temp: Optional[bool] = implicit_temp

        # Partial-information behavior is configured only by PartialSolver.
        self.allow_unknown = False
        self.unknown_token: Optional[str] = None
        self.allow_generated = False
        self.allow_rule_gaps = False
        self.stop_when_frontier_exhausted = True
        self.invert_template = True
        self.map_backwards = False

        if self.explicit_h and self.implicit_temp:
            raise ValueError("explicit_h and implicit_temp cannot both be True.")

        self.last_traces: List[PruningTrace] = []

    def _template_propagation_backend(self) -> ReactionBackend:
        """Return a backend consistent with exact template-validation options."""
        if self.rule_backend is not None:
            return self.rule_backend

        explicit_h = self.explicit_h
        implicit_temp = self.implicit_temp

        if explicit_h is None and implicit_temp is None:
            return CompositeReactionBackend(
                (
                    SynReactorBackend(explicit_h=True, implicit_temp=False),
                    SynReactorBackend(explicit_h=False, implicit_temp=True),
                )
            )

        if explicit_h is None:
            explicit_h = not bool(implicit_temp)
        if implicit_temp is None:
            implicit_temp = not bool(explicit_h)
        return SynReactorBackend(
            explicit_h=bool(explicit_h),
            implicit_temp=bool(implicit_temp),
        )

    # ------------------------------------------------------------------
    # Trace compatibility helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _accepts_kwarg(fn: Any, name: str) -> bool:
        """
        Return whether a callable accepts a keyword argument.

        This lets the solver pass ``traces`` / ``depth`` only to components that
        support them, while keeping older constraints compatible.

        :param fn: Callable to inspect.
        :type fn: Any
        :param name: Keyword name.
        :type name: str
        :return: Whether the callable accepts the keyword.
        :rtype: bool
        """
        try:
            params = signature(fn).parameters
        except Exception:
            return False

        if name in params:
            return True

        return any(param.kind == Parameter.VAR_KEYWORD for param in params.values())

    @staticmethod
    def _collect_last_traces(
        obj: Any,
        out: List[PruningTrace],
        enabled: bool,
    ) -> None:
        """
        Append ``obj.last_traces`` to ``out`` when tracing is enabled.

        :param obj: Object that may expose ``last_traces``.
        :type obj: Any
        :param out: Trace accumulator.
        :type out: List[PruningTrace]
        :param enabled: Whether tracing is enabled.
        :type enabled: bool
        :return: None.
        :rtype: None
        """
        if not enabled:
            return

        traces = getattr(obj, "last_traces", None)
        if traces:
            out.extend(list(traces))

    def _call_traced_method(
        self,
        obj: Any,
        method_name: str,
        trace_events: List[PruningTrace],
        trace_enabled: bool,
        depth: Optional[int],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """
        Call an object method, passing trace keywords only if supported.

        :param obj: Object containing the method.
        :type obj: Any
        :param method_name: Method name.
        :type method_name: str
        :param trace_events: Trace accumulator.
        :type trace_events: List[PruningTrace]
        :param trace_enabled: Whether traces are enabled.
        :type trace_enabled: bool
        :param depth: Optional search depth.
        :type depth: Optional[int]
        :param args: Positional method arguments.
        :type args: Any
        :param kwargs: Keyword method arguments.
        :type kwargs: Any
        :return: Method return value.
        :rtype: Any
        """
        method = getattr(obj, method_name)

        if trace_enabled and self._accepts_kwarg(method, "traces"):
            kwargs["traces"] = True

        if trace_enabled and self._accepts_kwarg(method, "depth"):
            kwargs["depth"] = depth

        result = method(*args, **kwargs)
        self._collect_last_traces(obj, trace_events, trace_enabled)
        return result

    @staticmethod
    def _unpack_prune_result(
        result: Any,
        trace_events: List[PruningTrace],
        trace_enabled: bool,
    ) -> Dict[str, List[str]]:
        """
        Normalize pruner return values.

        Some pruners store traces in ``last_traces`` and return only domains.
        Others may return ``(domains, traces)`` when tracing is enabled.

        :param result: Pruner return value.
        :type result: Any
        :param trace_events: Trace accumulator.
        :type trace_events: List[PruningTrace]
        :param trace_enabled: Whether tracing is enabled.
        :type trace_enabled: bool
        :return: Domain mapping.
        :rtype: Dict[str, List[str]]
        """
        if isinstance(result, tuple) and len(result) == 2:
            domains, traces = result

            if trace_enabled and traces:
                trace_events.extend(list(traces))

            return domains

        return result

    @staticmethod
    def _collect_pruner_stats(
        pruner: Any,
        stats: Dict[str, Any],
        *,
        prefix: str,
    ) -> None:
        """
        Accumulate pruning statistics from a pruner exposing ``last_stats``.

        Expected fields in ``pruner.last_stats``:
        - pruning_rounds
        - changed_rounds
        - reaction_visits
        """
        pstats = getattr(pruner, "last_stats", {}) or {}

        stats[f"{prefix}_pruner_calls"] += 1
        stats[f"{prefix}_pruning_rounds"] += int(pstats.get("pruning_rounds", 0))
        stats[f"{prefix}_pruning_changed_rounds"] += int(
            pstats.get("changed_rounds", 0)
        )
        stats[f"{prefix}_reaction_visits"] += int(pstats.get("reaction_visits", 0))

    # ------------------------------------------------------------------
    # Public solve
    # ------------------------------------------------------------------

    def solve(
        self,
        problem: Problem,
        stop_at_first: bool = False,
        *,
        traces: bool = False,
    ) -> SolveResult:
        """
        Solve the assignment problem using backtracking.

        If ``traces=True``, trace events are stored in :attr:`last_traces`.

        :param problem: Problem to solve.
        :type problem: Problem
        :param stop_at_first: Whether to stop after the first solution.
        :type stop_at_first: bool
        :param traces: Whether to collect pruning/validation traces.
        :type traces: bool
        :return: Solve result.
        :rtype: SolveResult
        """
        trace_enabled = bool(traces)
        self.last_traces = []
        logger.info(
            "Backtrack solve started | letters=%d reactions=%d candidates=%d "
            "mode=%s stop_at_first=%s traces=%s",
            len(problem.entities),
            len(problem.network),
            len(problem.molecules.formulas),
            "partial" if self.allow_unknown else "complete",
            stop_at_first,
            trace_enabled,
        )
        logger.debug(
            "Backtrack configuration | mass=%s io=%s composition=%s "
            "frontier=%s propagate_temp=%s "
            "symmetry=(nogood:%s,dominance:%s,lex:%s)",
            self.mass,
            self.io,
            self.composition,
            self.frontier,
            self.propagate_temp,
            self.sbds,
            self.sbdd,
            self.lex_leader,
        )

        return self._solve_problem(
            problem,
            stop_at_first=stop_at_first,
            log_tag="",
            traces=trace_enabled,
        )

    # ------------------------------------------------------------------
    # Core solve
    # ------------------------------------------------------------------

    def _solve_problem(
        self,
        problem: Problem,
        stop_at_first: bool = False,
        *,
        log_tag: str = "",
        traces: bool = False,
    ) -> SolveResult:
        """
        Solve the complete problem.

        :param problem: Problem to solve.
        :type problem: Problem
        :param stop_at_first: Whether to stop after the first solution.
        :type stop_at_first: bool
        :param log_tag: Log prefix.
        :type log_tag: str
        :param traces: Whether to collect trace events.
        :type traces: bool
        :return: Solve result.
        :rtype: SolveResult
        """
        stats: Dict[str, Any] = {
            # Search-tree size
            "nodes": 0,  # number of recursive states visited
            "branches": 0,  # number of candidate assignments tried
            "max_assigned_species": 0,
            # Exact validation
            "full_reaction_checks": 0,  # fully assigned reactions checked
            "full_reaction_failures": 0,
            "constraint_checks": Counter(),
            "constraint_failures": Counter(),
            # Failure / pruning reasons
            "forward_check_failures": 0,
            "domain_wipeouts": 0,
            "symmetry_prunes": 0,
            # Partial-unknown propagation
            "unknown_solutions": 0,
            "rule_propagation_events": 0,
            "rule_generation_failures": 0,
            "rule_gap_events": 0,
            "tuple_constraint_events": 0,
            "tuple_constraint_prunes": 0,
            "generated_value_events": 0,
            "input_coverage_failures": 0,
            # Propagation cost
            "domain_pruner_calls": 0,
            "domain_pruning_rounds": 0,
            "domain_pruning_changed_rounds": 0,
            "domain_reaction_visits": 0,
        }

        start = perf_counter()
        logger.info("%sBacktrack search started", log_tag)

        trace_enabled = bool(traces)
        trace_events: List[PruningTrace] = []
        self.last_traces = []

        self.symmetry = None

        unknown_mode = bool(self.allow_unknown)
        unknown_token = str(
            self.unknown_token or "__UNKNOWN__"
        )
        letters: List[str] = list(problem.entities)
        search_state = SearchState.initial(
            problem,
            include_unknown=unknown_mode,
            unknown_token=unknown_token,
        )
        domains: Dict[str, List[str]] = search_state.domains.as_dict()
        pool_set: Set[str] = set(problem.molecules)

        symmetry_enabled = self.sbds or self.sbdd or self.lex_leader
        self.last_analysis = ProblemAnalyzer().analyze(
            problem,
            detect_symmetry=symmetry_enabled,
            find_conservation_law=True,
            max_level=12,
        )

        if unknown_mode:
            if problem.rules and self.rule_backend is None:
                raise ValueError(
                    "partial-information mode with templates requires "
                    "rule_backend=SynReactorBackend(...) or another "
                    "ReactionBackend implementation."
                )

            for letter in letters:
                if unknown_token not in domains.get(letter, []):
                    domains.setdefault(letter, []).append(unknown_token)

        pruner = DomainPruner(
            io=self.io,
            mass=self.mass,
            decimals=self.decimals,
            composition=self.composition,
            conservation_law=self.last_analysis.conservation_law,
            unknown_token=unknown_token,
        )

        # Initial pruning must be global because no frontier exists yet.
        domains = pruner.iterative_prune(
            problem,
            domains=domains,
            max_iters=self.max_iters,
            assigned=None,
            affected_only=False,
            traces=trace_enabled,
            depth=0,
        )
        self._collect_pruner_stats(pruner, stats, prefix="domain")
        self._collect_last_traces(pruner, trace_events, trace_enabled)

        if unknown_mode:
            for letter in letters:
                if unknown_token not in domains.get(letter, []):
                    domains.setdefault(letter, []).append(unknown_token)

        logger.info(
            "%sInitial domain sizes after domain pruning: %s",
            log_tag,
            {letter: len(domains[letter]) for letter in letters},
        )

        if symmetry_enabled:
            maybe_orbits = self.last_analysis.symmetry_orbits

            if maybe_orbits:
                value_keys: Dict[str, Tuple] = {}
                for candidate_id, formula in problem.molecules.formulas.items():
                    try:
                        value_keys[candidate_id] = (
                            0,
                            float(formula.monoisotopic_mass()),
                            candidate_id,
                        )
                    except Exception:
                        value_keys[candidate_id] = (1, candidate_id)

                def value_key(cid: str) -> Tuple:
                    """Perform the value key operation.

                    :param cid: Value for ``cid``.
                    :type cid: str
                    :return: Result of the operation.
                    :rtype: Tuple
                    """
                    return value_keys.get(cid, (1, cid))

                self.symmetry = SymmetryBreaking.from_orbits(
                    maybe_orbits,
                    domains_at_init=domains,
                    value_key=value_key,
                    enforce_orbit_order=self.lex_leader,
                    sbds_enabled=self.sbds,
                    sbdd_enabled=self.sbdd,
                    require_equal_init_domains=True,
                )

                logger.info(
                    "%sSymmetry enabled with %d orbit(s) | SBDS=%s SBDD=%s LEX=%s",
                    log_tag,
                    len(maybe_orbits),
                    self.sbds,
                    self.sbdd,
                    self.lex_leader,
                )

        expanded_rxs = [
            (rxn.lhs_expanded, rxn.rhs_expanded, rxn) for rxn in problem.network
        ]

        assigned: Dict[str, str] = {}
        solutions: List[Dict[str, str]] = []
        depth = 0
        max_assigned_species = 0

        logger.info(
            "%sAssignment progress: 0/%d species assigned",
            log_tag,
            len(letters),
        )

        def select_unassigned() -> Optional[str]:
            """Perform the select unassigned operation.

            :return: Result of the operation.
            :rtype: Optional[str]
            """
            unassigned = [letter for letter in letters if letter not in assigned]

            if unknown_mode:
                unassigned = [
                    letter
                    for letter in unassigned
                    if any(value != unknown_token for value in domains[letter])
                ]

            if not unassigned:
                return None

            dom_obj = Domain({letter: tuple(domains[letter]) for letter in letters})
            selector = LetterSelector(
                problem,
                dom_obj,
                conservation_law=self.last_analysis.conservation_law,
                use_side_completion_gain=unknown_mode,
            )

            return selector.next_letter(set(unassigned))

        def order_values(letter: str) -> List[str]:
            """Perform the order values operation.

            :param letter: Value for ``letter``.
            :type letter: str
            :return: Result of the operation.
            :rtype: List[str]
            """
            score = {}

            for value in domains[letter]:
                s = sum(
                    1
                    for other in letters
                    if other != letter and value in domains[other]
                )
                score[value] = s

            if unknown_mode:
                return sorted(
                    domains[letter],
                    key=lambda value: (value == unknown_token, score[value]),
                )

            return sorted(domains[letter], key=lambda value: score[value])

        def call_constraint_check(
            constraint: Constraint,
            *args: Any,
            **kwargs: Any,
        ) -> bool:
            """Perform the call constraint check operation.

            :param constraint: Value for ``constraint``.
            :type constraint: Constraint
            :param args: Additional positional values.
            :type args: Any
            :param kwargs: Additional keyword values.
            :type kwargs: Any
            :return: Result of the operation.
            :rtype: bool
            """
            cname = str(getattr(constraint, "name", constraint.__class__.__name__))

            stats["constraint_checks"][cname] += 1

            if trace_enabled and self._accepts_kwarg(constraint.check, "traces"):
                kwargs["traces"] = True

            if trace_enabled and self._accepts_kwarg(constraint.check, "depth"):
                kwargs["depth"] = depth

            result = bool(constraint.check(*args, **kwargs))

            if not result:
                stats["constraint_failures"][cname] += 1

            self._collect_last_traces(constraint, trace_events, trace_enabled)

            return result

        template_map = (
            rxn2temp(problem.network, problem.rules) if problem.rules else None
        )

        def check_full_reaction(rxn: Reaction) -> bool:
            """Perform the check full reaction operation.

            :param rxn: Value for ``rxn``.
            :type rxn: Reaction
            :return: Result of the operation.
            :rtype: bool
            """
            stats["full_reaction_checks"] += 1

            present = {term.letter for term in (*rxn.lhs, *rxn.rhs)}

            if unknown_mode and any(
                assigned.get(letter) == unknown_token for letter in present
            ):
                return True

            mapping = {
                letter: problem.molecules.formulas[assigned[letter]]
                for letter in present
                if assigned[letter] in problem.molecules.formulas
            }
            temp_mapping = {letter: assigned[letter] for letter in present}

            for constraint in self.validations:
                is_temp = "temp" in getattr(constraint, "name", "").lower()

                if is_temp:
                    if not problem.rules:
                        continue

                    template_kwargs: Dict[str, bool] = {}
                    if self.explicit_h is not None:
                        template_kwargs["explicit_h"] = bool(self.explicit_h)
                    if self.implicit_temp is not None:
                        template_kwargs["implicit_temp"] = bool(self.implicit_temp)

                    if not call_constraint_check(
                        constraint,
                        rxn,
                        temp_mapping,
                        rxn2temp=template_map,
                        **template_kwargs,
                    ):
                        stats["full_reaction_failures"] += 1
                        return False

                else:
                    if unknown_mode and len(mapping) != len(present):
                        # Generated molecules may not have formula objects in
                        # the original pool.  Rule support remains the source
                        # of evidence for these partial-unknown branches.
                        continue

                    if not call_constraint_check(constraint, rxn, mapping):
                        stats["full_reaction_failures"] += 1
                        return False

            return True

        def changed_letters_from_snapshot(
            before: Mapping[str, Sequence[str]],
            after: Mapping[str, Sequence[str]],
        ) -> Set[str]:
            """Perform the changed letters from snapshot operation.

            :param before: Value for ``before``.
            :type before: Mapping[str, Sequence[str]]
            :param after: Value for ``after``.
            :type after: Mapping[str, Sequence[str]]
            :return: Result of the operation.
            :rtype: Set[str]
            """
            changed: Set[str] = set()

            for letter in letters:
                if len(before.get(letter, ())) != len(after.get(letter, ())):
                    changed.add(letter)

            return changed

        def append_domain_trace(
            *,
            event: str,
            before: Mapping[str, List[str]],
            after: Mapping[str, List[str]],
            result: Optional[bool] = None,
            reason: Optional[str] = None,
            focus_letter: Optional[str] = None,
        ) -> None:
            """Perform the append domain trace operation.

            :param event: Value for ``event``.
            :type event: str
            :param before: Value for ``before``.
            :type before: Mapping[str, List[str]]
            :param after: Value for ``after``.
            :type after: Mapping[str, List[str]]
            :param result: Value for ``result``.
            :type result: Optional[bool]
            :param reason: Value for ``reason``.
            :type reason: Optional[str]
            :param focus_letter: Value for ``focus_letter``.
            :type focus_letter: Optional[str]
            :return: Result of the operation.
            :rtype: None
            """
            if not trace_enabled:
                return

            if result is None:
                any_change = any(
                    len(before.get(letter, [])) != len(after.get(letter, []))
                    for letter in before
                )
                if not any_change:
                    return

            trace_events.append(
                PruningTrace.from_domains(
                    kind="domain",
                    event=event,
                    reaction=None,
                    before=before,
                    after=after,
                    depth=depth,
                    assignment=assigned,
                    result=result,
                    reason=reason,
                    focus_letter=focus_letter,
                )
            )

        tuple_constraints: List[TupleConstraint] = []
        rule_support: Dict[str, Set[str]] = defaultdict(set)
        generated_by: Dict[str, Set[str]] = defaultdict(set)
        rule_gaps: Set[Tuple[str, str, Tuple[str, ...]]] = set()
        propagated_rule_inputs: Set[Tuple[str, str, Tuple[str, ...]]] = set()

        template_use_index: Optional[TemplateUseIndex] = None
        template_cache: Optional[TemplateExecutionCache] = None
        has_template_constraint = any(
            "temp" in str(getattr(c, "name", "")).lower() for c in self.validations
        )
        closed_template_propagation = bool(
            not unknown_mode
            and self.propagate_temp
            and problem.rules
            and has_template_constraint
        )
        template_propagation_enabled = bool(unknown_mode or closed_template_propagation)

        if template_propagation_enabled and problem.rules:
            propagation_backend = (
                self.rule_backend
                if unknown_mode
                else self._template_propagation_backend()
            )
            if propagation_backend is None:
                raise ValueError("template propagation requires a reaction backend")
            template_use_index = TemplateUseIndex(
                problem.network,
                problem.rules,
                relaxed=self.rule_relaxed,
                invert_template=(self.invert_template if unknown_mode else False),
                map_backwards=(self.map_backwards if unknown_mode else False),
            )
            template_cache = TemplateExecutionCache(
                propagation_backend,
                output_permutations=self.output_permutations,
                # Closed-domain pruning must not truncate generated support:
                # omitting one valid output could remove the true candidate.
                max_tuples=(self.max_rule_tuples if unknown_mode else None),
            )

        permit_rule_gaps = bool(unknown_mode and self.allow_rule_gaps)
        permit_generated_values = bool(unknown_mode and self.allow_generated)

        def side_letters(rxn: Reaction, side: str) -> Tuple[str, ...]:
            """Perform the side letters operation.

            :param rxn: Value for ``rxn``.
            :type rxn: Reaction
            :param side: Value for ``side``.
            :type side: str
            :return: Result of the operation.
            :rtype: Tuple[str, ...]
            """
            terms = rxn.lhs if side == "lhs" else rxn.rhs
            expanded: List[str] = []

            for term in terms:
                expanded.extend([str(term.letter)] * int(term.coeff))

            return tuple(expanded)

        def side_complete_known(side: Sequence[str]) -> bool:
            """Perform the side complete known operation.

            :param side: Value for ``side``.
            :type side: Sequence[str]
            :return: Result of the operation.
            :rtype: bool
            """
            return all(
                letter in assigned and assigned[letter] != unknown_token
                for letter in side
            )

        def tuple_respects_repeated_letters(
            output_letters: Sequence[str],
            output_values: Sequence[str],
        ) -> bool:
            """Perform the tuple respects repeated letters operation.

            :param output_letters: Value for ``output_letters``.
            :type output_letters: Sequence[str]
            :param output_values: Value for ``output_values``.
            :type output_values: Sequence[str]
            :return: Result of the operation.
            :rtype: bool
            """
            seen: Dict[str, str] = {}

            for letter, value in zip(output_letters, output_values):
                old = seen.get(letter)

                if old is not None and old != value:
                    return False

                seen[letter] = value

            return True

        def unique_output_tuple(
            output_letters: Sequence[str],
            output_values: Sequence[str],
        ) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
            """Perform the unique output tuple operation.

            :param output_letters: Value for ``output_letters``.
            :type output_letters: Sequence[str]
            :param output_values: Value for ``output_values``.
            :type output_values: Sequence[str]
            :return: Result of the operation.
            :rtype: Tuple[Tuple[str, ...], Tuple[str, ...]]
            """
            seen_letters: List[str] = []
            value_by_letter: Dict[str, str] = {}

            for letter, value in zip(output_letters, output_values):
                if letter not in value_by_letter:
                    seen_letters.append(letter)
                    value_by_letter[letter] = value

            return tuple(seen_letters), tuple(value_by_letter[L] for L in seen_letters)

        def append_rule_trace(
            event: str,
            rxn: Reaction,
            *,
            letters_in_event: Sequence[str] = (),
            result: Optional[bool] = None,
            reason: Optional[str] = None,
            meta: Optional[Mapping[str, Any]] = None,
        ) -> None:
            """Perform the append rule trace operation.

            :param event: Value for ``event``.
            :type event: str
            :param rxn: Value for ``rxn``.
            :type rxn: Reaction
            :param letters_in_event: Value for ``letters_in_event``.
            :type letters_in_event: Sequence[str]
            :param result: Value for ``result``.
            :type result: Optional[bool]
            :param reason: Value for ``reason``.
            :type reason: Optional[str]
            :param meta: Value for ``meta``.
            :type meta: Optional[Mapping[str, Any]]
            :return: Result of the operation.
            :rtype: None
            """
            if not trace_enabled:
                return

            trace_events.append(
                PruningTrace(
                    kind="partial",
                    event=event,
                    reaction=getattr(rxn, "rxn_str", str(rxn)),
                    letters=tuple(sorted(set(str(x) for x in letters_in_event))),
                    depth=depth,
                    assignment={str(k): str(v) for k, v in assigned.items()},
                    result=result,
                    reason=reason,
                    meta=dict(meta or {}),
                )
            )

        def record_rule_gap(
            rxn: Reaction,
            input_side: str,
            input_values: Tuple[str, ...],
            event: str,
            reason: str,
            *,
            meta: Optional[Mapping[str, Any]] = None,
        ) -> None:
            """Perform the record rule gap operation.

            :param rxn: Value for ``rxn``.
            :type rxn: Reaction
            :param input_side: Value for ``input_side``.
            :type input_side: str
            :param input_values: Value for ``input_values``.
            :type input_values: Tuple[str, ...]
            :param event: Value for ``event``.
            :type event: str
            :param reason: Value for ``reason``.
            :type reason: str
            :param meta: Value for ``meta``.
            :type meta: Optional[Mapping[str, Any]]
            :return: Result of the operation.
            :rtype: None
            """
            key = (rxn.rxn_str, input_side, input_values)

            if key in rule_gaps:
                return

            rule_gaps.add(key)
            stats["rule_gap_events"] += 1
            append_rule_trace(
                event,
                rxn,
                letters_in_event=side_letters(rxn, input_side),
                result=None,
                reason=reason,
                meta={
                    "input_side": input_side,
                    "input_values": list(input_values),
                    **dict(meta or {}),
                },
            )

        def enforce_tuple_constraints() -> Tuple[bool, bool, Set[str]]:
            """Perform the enforce tuple constraints operation.

            :return: Result of the operation.
            :rtype: Tuple[bool, bool, Set[str]]
            """
            nonlocal tuple_constraints

            if not tuple_constraints:
                return True, False, set()

            changed = False
            affected: Set[str] = set()
            new_constraints: List[TupleConstraint] = []
            domain_sets = {letter: set(domains.get(letter, [])) for letter in letters}

            for constraint in tuple_constraints:
                if any(
                    assigned.get(letter) == unknown_token
                    for letter in constraint.letters
                ):
                    new_constraints.append(constraint)
                    continue

                filtered = constraint.filtered(assigned, domain_sets)

                if not filtered.tuples:
                    stats["tuple_constraint_prunes"] += 1

                    if trace_enabled:
                        trace_events.append(
                            PruningTrace(
                                kind="partial",
                                event="tuple_constraint_empty",
                                letters=constraint.letters,
                                depth=depth,
                                assignment={
                                    str(k): str(v) for k, v in assigned.items()
                                },
                                result=False,
                                reason="tuple constraint lost all support",
                                constraint=constraint.name,
                                meta={"provenance": constraint.provenance},
                            )
                        )

                    return False, changed, affected

                if len(filtered.tuples) != len(constraint.tuples):
                    changed = True

                for idx, letter in enumerate(filtered.letters):
                    if letter in assigned:
                        continue

                    projection = {tup[idx] for tup in filtered.tuples}
                    old_values = list(domains.get(letter, []))
                    expanded = list(old_values)

                    if permit_generated_values:
                        seen = set(expanded)

                        for value in sorted(projection):
                            if value not in seen:
                                expanded.append(value)
                                seen.add(value)

                    new_values = [value for value in expanded if value in projection]

                    if not new_values:
                        stats["tuple_constraint_prunes"] += 1
                        return False, changed, affected

                    if new_values != old_values:
                        domains[letter] = new_values
                        changed = True
                        affected.add(letter)
                        stats["tuple_constraint_prunes"] += 1

                new_constraints.append(filtered)

            tuple_constraints = new_constraints
            return True, changed, affected

        def domain_add_generated_then_intersect(
            letter: str,
            supported: Set[str],
            rxn: Reaction,
        ) -> Tuple[bool, bool]:
            """Perform the domain add generated then intersect operation.

            :param letter: Value for ``letter``.
            :type letter: str
            :param supported: Value for ``supported``.
            :type supported: Set[str]
            :param rxn: Value for ``rxn``.
            :type rxn: Reaction
            :return: Result of the operation.
            :rtype: Tuple[bool, bool]
            """
            current = list(domains.get(letter, []))
            expanded = list(current)

            if permit_generated_values:
                seen = set(expanded)

                for value in sorted(supported):
                    if value not in seen:
                        expanded.append(value)
                        seen.add(value)

            new_domain = [value for value in expanded if value in supported]

            if not new_domain:
                append_rule_trace(
                    "domain_empty_after_rule",
                    rxn,
                    letters_in_event=[letter],
                    result=False,
                    reason="domain emptied by complete-side rule support",
                    meta={"supported": sorted(supported), "current": current[:30]},
                )
                return False, False

            if new_domain != current:
                before = {letter: current}
                domains[letter] = new_domain
                after = {letter: new_domain}
                append_domain_trace(
                    event="rule_domain_update",
                    before=before,
                    after=after,
                    reason="domain updated by complete-side rule support",
                    focus_letter=letter,
                )
                stats["generated_value_events"] += sum(
                    1 for value in new_domain if value not in pool_set
                )
                return True, True

            return True, False

        def generate_for_complete_side(
            rxn: Reaction,
            input_side: str,
            applied: Set[Tuple[str, str, Tuple[str, ...]]],
        ) -> Tuple[bool, bool, Set[str]]:
            """Perform the generate for complete side operation.

            :param rxn: Value for ``rxn``.
            :type rxn: Reaction
            :param input_side: Value for ``input_side``.
            :type input_side: str
            :param applied: Value for ``applied``.
            :type applied: Set[Tuple[str, str, Tuple[str, ...]]]
            :return: Result of the operation.
            :rtype: Tuple[bool, bool, Set[str]]
            """
            if template_use_index is None or template_cache is None:
                return True, False, set()

            input_letters = side_letters(rxn, input_side)

            if not side_complete_known(input_letters):
                return True, False, set()

            input_values = tuple(assigned[letter] for letter in input_letters)
            app_key = (rxn.rxn_str, input_side, input_values)

            if (
                app_key in applied
                or app_key in rule_gaps
                or app_key in propagated_rule_inputs
            ):
                return True, False, set()

            applied.add(app_key)
            entries = template_use_index.get(rxn, input_side)

            if not entries:
                if input_side == "rhs" and not (
                    self.invert_template or self.map_backwards
                ):
                    return True, False, set()

                if permit_rule_gaps:
                    record_rule_gap(
                        rxn,
                        input_side,
                        input_values,
                        "no_compatible_rule_arity",
                        "no rule has compatible arity for this complete side",
                    )
                    return True, False, set()

                stats["rule_generation_failures"] += 1
                return False, False, set()

            all_tuples: Set[Tuple[str, ...]] = set()
            support_labels: Set[str] = set()

            for template, use in entries:
                tuples = template_cache.apply_use(template, input_values, use)

                if tuples:
                    all_tuples |= tuples
                    support_labels.add(use.label())

            output_side = "rhs" if input_side == "lhs" else "lhs"
            output_letters = side_letters(rxn, output_side)
            allowed = {
                tuple(output_tuple)
                for output_tuple in all_tuples
                if len(output_tuple) == len(output_letters)
                and tuple_respects_repeated_letters(output_letters, output_tuple)
            }

            # Respect already assigned values on the output side.
            allowed = {
                output_tuple
                for output_tuple in allowed
                if all(
                    output_letters[i] not in assigned
                    or assigned[output_letters[i]] == unknown_token
                    or assigned[output_letters[i]] == output_tuple[i]
                    for i in range(len(output_letters))
                )
            }

            if not permit_generated_values:
                allowed = {
                    output_tuple
                    for output_tuple in allowed
                    if all(value in pool_set for value in output_tuple)
                }

            if not allowed:
                if permit_rule_gaps:
                    record_rule_gap(
                        rxn,
                        input_side,
                        input_values,
                        "rule_generation_empty",
                        "complete side could not generate compatible opposite side",
                        meta={
                            "candidate_rule_uses": [use.label() for _, use in entries],
                            "output_letters": list(output_letters),
                        },
                    )
                    return True, False, set()

                stats["rule_generation_failures"] += 1
                return False, False, set()

            changed = False
            affected: Set[str] = set()

            if all(
                letter in assigned and assigned[letter] != unknown_token
                for letter in output_letters
            ):
                actual = tuple(assigned[letter] for letter in output_letters)

                if actual not in allowed:
                    if permit_rule_gaps:
                        record_rule_gap(
                            rxn,
                            input_side,
                            input_values,
                            "assigned_output_not_generated",
                            "assigned opposite side is unsupported by available rules",
                            meta={
                                "actual": list(actual),
                                "generated_count": len(allowed),
                                "generated_preview": [
                                    list(t) for t in sorted(allowed)[:20]
                                ],
                            },
                        )
                        return True, False, set()

                    stats["rule_generation_failures"] += 1
                    return False, False, set()

                rule_support[rxn.rxn_str].update(support_labels)
                propagated_rule_inputs.add(app_key)
                stats["rule_propagation_events"] += 1
                append_rule_trace(
                    "rule_validate",
                    rxn,
                    letters_in_event=output_letters,
                    result=True,
                    reason="assigned output side is generated by a compatible rule",
                    meta={"input_side": input_side, "support": sorted(support_labels)},
                )
                return True, False, set()

            for letter in tuple(dict.fromkeys(output_letters)):
                supported = {
                    output_tuple[i]
                    for output_tuple in allowed
                    for i, output_letter in enumerate(output_letters)
                    if output_letter == letter
                }

                if letter in assigned and assigned[letter] != unknown_token:
                    if assigned[letter] not in supported:
                        stats["rule_generation_failures"] += 1
                        return False, changed, affected
                    continue

                ok, changed_here = domain_add_generated_then_intersect(
                    letter,
                    supported,
                    rxn,
                )

                if not ok:
                    stats["rule_generation_failures"] += 1
                    return False, changed, affected

                if changed_here:
                    changed = True
                    affected.add(letter)

            projected: Set[Tuple[str, ...]] = set()
            projected_letters: Optional[Tuple[str, ...]] = None

            for output_tuple in allowed:
                unique_letters, unique_tuple = unique_output_tuple(
                    output_letters,
                    output_tuple,
                )
                projected_letters = unique_letters
                projected.add(unique_tuple)

            if projected_letters and len(projected_letters) >= 2:
                cname = f"{rxn.rxn_str}:{input_side}->{output_side}:{input_values}"

                if not any(c.name == cname for c in tuple_constraints):
                    tuple_constraints.append(
                        TupleConstraint(
                            cname,
                            projected_letters,
                            projected,
                            provenance=(
                                f"{rxn.rxn_str} from {input_side}="
                                f"{input_values} supports {projected_letters}"
                            ),
                        )
                    )
                    stats["tuple_constraint_events"] += 1
                    changed = True

            rule_support[rxn.rxn_str].update(support_labels)
            propagated_rule_inputs.add(app_key)

            for output_tuple in allowed:
                for out_letter, out_value in zip(output_letters, output_tuple):
                    if out_value not in pool_set:
                        generated_by[out_letter].add(
                            f"{rxn.rxn_str}:{input_side}->{output_side}"
                        )

            stats["rule_propagation_events"] += 1
            append_rule_trace(
                "rule_propagate",
                rxn,
                letters_in_event=output_letters,
                result=True,
                reason="complete side generated support for the opposite side",
                meta={
                    "input_side": input_side,
                    "output_side": output_side,
                    "tuple_count": len(allowed),
                    "support": sorted(support_labels),
                },
            )
            return True, changed, affected

        def propagate_template_rules() -> Tuple[bool, Set[str]]:
            """Propagate complete-side rule support in unknown or closed mode."""
            if not template_propagation_enabled:
                return True, set()

            changed = True
            affected_total: Set[str] = set()
            applied: Set[Tuple[str, str, Tuple[str, ...]]] = set()

            while changed:
                changed = False

                ok, tuple_changed, tuple_affected = enforce_tuple_constraints()

                if not ok:
                    return False, affected_total

                if tuple_changed:
                    changed = True
                    affected_total.update(tuple_affected)

                for rxn in problem.network:
                    input_sides = ("lhs", "rhs") if unknown_mode else ("lhs",)
                    for input_side in input_sides:
                        ok, rule_changed, rule_affected = generate_for_complete_side(
                            rxn,
                            input_side,
                            applied,
                        )

                        if not ok:
                            return False, affected_total

                        if rule_changed:
                            changed = True
                            affected_total.update(rule_affected)

            return True, affected_total

        def frontier_exhausted() -> bool:
            """Perform the frontier exhausted operation.

            :return: Result of the operation.
            :rtype: bool
            """
            if not unknown_mode:
                return False

            return all(
                letter in assigned
                or not any(value != unknown_token for value in domains[letter])
                for letter in letters
            )

        def used_input_molecules(
            assignment: Optional[Mapping[str, str]] = None,
        ) -> Set[str]:
            """Perform the used input molecules operation.

            :param assignment: Value for ``assignment``.
            :type assignment: Optional[Mapping[str, str]]
            :return: Result of the operation.
            :rtype: Set[str]
            """
            current = assigned if assignment is None else assignment
            return {value for value in current.values() if value in pool_set}

        def missing_input_molecules(
            assignment: Optional[Mapping[str, str]] = None,
        ) -> Set[str]:
            """Perform the missing input molecules operation.

            :param assignment: Value for ``assignment``.
            :type assignment: Optional[Mapping[str, str]]
            :return: Result of the operation.
            :rtype: Set[str]
            """
            return set(pool_set) - used_input_molecules(assignment)

        def input_pool_covered(
            assignment: Optional[Mapping[str, str]] = None,
        ) -> bool:
            """Perform the input pool covered operation.

            :param assignment: Value for ``assignment``.
            :type assignment: Optional[Mapping[str, str]]
            :return: Result of the operation.
            :rtype: bool
            """
            return not missing_input_molecules(assignment)

        def input_pool_coverage_possible() -> bool:
            """Return whether all original pool molecules can still be used.

            In unknown mode, generated molecules and ``unknown_token`` may occur
            in domains, but every molecule originally present in
            ``problem.molecules.formulas`` must appear in the accepted assignment.  This
            check performs a small bipartite matching test between missing input
            molecules and remaining unassigned letters.
            """
            if not unknown_mode:
                return True

            missing = sorted(missing_input_molecules())

            if not missing:
                return True

            remaining_letters = [letter for letter in letters if letter not in assigned]

            if len(missing) > len(remaining_letters):
                return False

            candidates_by_value: Dict[str, List[str]] = {
                value: [
                    letter
                    for letter in remaining_letters
                    if value in domains.get(letter, [])
                ]
                for value in missing
            }

            if any(not holders for holders in candidates_by_value.values()):
                return False

            ordered_missing = sorted(
                missing,
                key=lambda value: (len(candidates_by_value[value]), value),
            )
            used_letters: Set[str] = set()

            def match(idx: int) -> bool:
                """Perform the match operation.

                :param idx: Value for ``idx``.
                :type idx: int
                :return: Result of the operation.
                :rtype: bool
                """
                if idx == len(ordered_missing):
                    return True

                value = ordered_missing[idx]

                for letter in candidates_by_value[value]:
                    if letter in used_letters:
                        continue

                    used_letters.add(letter)

                    if match(idx + 1):
                        return True

                    used_letters.remove(letter)

                return False

            return match(0)

        def reject_input_coverage(reason: str) -> None:
            """Perform the reject input coverage operation.

            :param reason: Value for ``reason``.
            :type reason: str
            :return: Result of the operation.
            :rtype: None
            """
            stats["input_coverage_failures"] += 1

            if trace_enabled:
                trace_events.append(
                    PruningTrace(
                        kind="partial",
                        event="input_pool_coverage_failed",
                        depth=depth,
                        assignment={str(k): str(v) for k, v in assigned.items()},
                        result=False,
                        reason=reason,
                        meta={
                            "missing_input_molecules": sorted(
                                missing_input_molecules()
                            ),
                        },
                    )
                )

        def accept_unknown_solution(reason: str) -> bool:
            """Perform the accept unknown solution operation.

            :param reason: Value for ``reason``.
            :type reason: str
            :return: Result of the operation.
            :rtype: bool
            """
            sol = {letter: assigned.get(letter, unknown_token) for letter in letters}

            if not input_pool_covered(sol):
                stats["input_coverage_failures"] += 1

                if trace_enabled:
                    trace_events.append(
                        PruningTrace(
                            kind="partial",
                            event="unknown_solution_rejected",
                            depth=depth,
                            assignment={str(k): str(v) for k, v in sol.items()},
                            result=False,
                            reason=(
                                "partial-unknown solution does not use all "
                                "input molecules"
                            ),
                            meta={
                                "missing_input_molecules": sorted(
                                    missing_input_molecules(sol)
                                ),
                                "original_pool_size": len(pool_set),
                            },
                        )
                    )

                logger.debug(
                    "%s%sReject partial solution without full input coverage: missing=%s sol=%s",
                    log_tag,
                    "  " * max(depth - 1, 0),
                    sorted(missing_input_molecules(sol)),
                    sol,
                )
                return False

            if sol not in solutions:
                solutions.append(sol)
                stats["unknown_solutions"] += 1

                if trace_enabled:
                    trace_events.append(
                        PruningTrace(
                            kind="partial",
                            event="unknown_solution_accepted",
                            depth=depth,
                            assignment={str(k): str(v) for k, v in sol.items()},
                            result=True,
                            reason=reason,
                            meta={
                                "used_input_molecules": sorted(
                                    used_input_molecules(sol)
                                ),
                                "original_pool_size": len(pool_set),
                            },
                        )
                    )

                logger.info(
                    "%s%sPartial solution found: %s",
                    log_tag,
                    "  " * max(depth - 1, 0),
                    sol,
                )

            return stop_at_first

        def recurse() -> bool:
            """Perform the recurse operation.

            :return: Result of the operation.
            :rtype: bool
            """
            nonlocal domains
            nonlocal depth
            nonlocal max_assigned_species

            depth += 1
            stats["nodes"] += 1

            assigned_species = len(assigned)
            if assigned_species > max_assigned_species:
                max_assigned_species = assigned_species
                stats["max_assigned_species"] = max_assigned_species
                logger.info(
                    "%sAssignment progress: %d/%d species assigned",
                    log_tag,
                    max_assigned_species,
                    len(letters),
                )

            if unknown_mode and not input_pool_coverage_possible():
                reject_input_coverage(
                    "remaining unassigned letters cannot cover all input molecules"
                )
                depth -= 1
                return False

            if len(assigned) == len(letters):
                if unknown_mode:
                    stop = accept_unknown_solution(
                        "complete assignment with all input molecules used"
                    )
                    depth -= 1
                    return stop

                logger.info(
                    "%s%sSolution found: %s",
                    log_tag,
                    "  " * (depth - 1),
                    assigned,
                )
                solutions.append(dict(assigned))
                depth -= 1
                return stop_at_first

            if (
                unknown_mode
                and self.stop_when_frontier_exhausted
                and frontier_exhausted()
            ):
                stop = accept_unknown_solution("no remaining known frontier values")
                depth -= 1
                return stop

            letter = select_unassigned()

            if letter is None:
                if unknown_mode:
                    stop = accept_unknown_solution("no selectable non-unknown variable")
                    depth -= 1
                    return stop

                depth -= 1
                return False

            logger.debug(
                "%s%sSelect letter %s domain=%d",
                log_tag,
                "  " * (depth - 1),
                letter,
                len(domains[letter]),
            )

            for value in order_values(letter):
                stats["branches"] += 1
                logger.debug(
                    "%s%sTry %s = %s",
                    log_tag,
                    "  " * (depth - 1),
                    letter,
                    value,
                )

                assigned[letter] = value
                orig_domains = {other: domains[other][:] for other in letters}
                orig_tuple_constraints = [
                    TupleConstraint(
                        c.name,
                        c.letters,
                        set(c.tuples),
                        c.provenance,
                    )
                    for c in tuple_constraints
                ]
                orig_rule_support = defaultdict(
                    set,
                    {key: set(value) for key, value in rule_support.items()},
                )
                orig_generated_by = defaultdict(
                    set,
                    {key: set(value) for key, value in generated_by.items()},
                )
                orig_rule_gaps = set(rule_gaps)
                orig_propagated_rule_inputs = set(propagated_rule_inputs)

                def restore_branch_state() -> None:
                    """Perform the restore branch state operation.

                    :return: Result of the operation.
                    :rtype: None
                    """
                    nonlocal tuple_constraints
                    nonlocal rule_support
                    nonlocal generated_by
                    nonlocal rule_gaps
                    nonlocal propagated_rule_inputs

                    for other in letters:
                        domains[other] = orig_domains[other]

                    tuple_constraints = [
                        TupleConstraint(
                            c.name,
                            c.letters,
                            set(c.tuples),
                            c.provenance,
                        )
                        for c in orig_tuple_constraints
                    ]
                    rule_support = defaultdict(
                        set,
                        {key: set(value) for key, value in orig_rule_support.items()},
                    )
                    generated_by = defaultdict(
                        set,
                        {key: set(value) for key, value in orig_generated_by.items()},
                    )
                    rule_gaps = set(orig_rule_gaps)
                    propagated_rule_inputs = set(orig_propagated_rule_inputs)

                affected_letters: Set[str] = {letter}

                # All-different forward checking.
                failed = False
                before_forward = {other: domains[other][:] for other in letters}

                for other in letters:
                    if other == letter:
                        continue

                    if unknown_mode and value == unknown_token:
                        continue

                    if value in domains[other]:
                        domains[other] = [x for x in domains[other] if x != value]
                        affected_letters.add(other)

                        if not domains[other]:
                            failed = True
                            break

                append_domain_trace(
                    event="all_different_forward_check",
                    before=before_forward,
                    after=domains,
                    result=False if failed else None,
                    reason="all-different removed assigned value from other domains",
                    focus_letter=letter,
                )

                if failed:
                    stats["forward_check_failures"] += 1
                    logger.debug(
                        "%s%sForward-check failed at %s = %s",
                        log_tag,
                        "  " * (depth - 1),
                        letter,
                        value,
                    )

                    if self.symmetry is not None:
                        self._call_traced_method(
                            self.symmetry,
                            "post_failure",
                            trace_events,
                            trace_enabled,
                            depth,
                            assigned,
                            focus_letter=letter,
                        )

                    restore_branch_state()
                    assigned.pop(letter, None)
                    continue

                # Symmetry pre-branch pruning.
                if self.symmetry is not None:
                    ok_sym = self._call_traced_method(
                        self.symmetry,
                        "pre_branch",
                        trace_events,
                        trace_enabled,
                        depth,
                        domains,
                        assigned,
                        focus_letter=letter,
                    )

                    if not ok_sym:
                        stats["symmetry_prunes"] += 1
                        if self.sbds:
                            self._call_traced_method(
                                self.symmetry,
                                "post_failure",
                                trace_events,
                                trace_enabled,
                                depth,
                                assigned,
                                focus_letter=letter,
                            )

                        restore_branch_state()
                        assigned.pop(letter, None)
                        continue

                    affected_letters |= self.symmetry.last_changed_letters

                    if any(
                        other not in assigned and not domains[other]
                        for other in letters
                    ):
                        stats["domain_wipeouts"] += 1
                        if self.sbds:
                            self._call_traced_method(
                                self.symmetry,
                                "post_failure",
                                trace_events,
                                trace_enabled,
                                depth,
                                assigned,
                                focus_letter=letter,
                            )

                        restore_branch_state()
                        assigned.pop(letter, None)
                        continue

                # Domain pruning:
                # - frontier mode: only reactions touched by affected letters
                # - global mode: all reactions
                domains = pruner.iterative_prune(
                    problem,
                    domains=domains,
                    assigned=assigned,
                    max_iters=self.max_iters,
                    affected_letters=(affected_letters if self.frontier else None),
                    affected_only=self.frontier,
                    traces=trace_enabled,
                    depth=depth,
                )
                self._collect_pruner_stats(pruner, stats, prefix="domain")
                self._collect_last_traces(pruner, trace_events, trace_enabled)

                # Orbit-order pruning after tightening.
                if self.symmetry is not None and self.lex_leader:
                    self._call_traced_method(
                        self.symmetry,
                        "forward_prune_orbit_order",
                        trace_events,
                        trace_enabled,
                        depth,
                        domains,
                        assigned,
                        focus_letter=letter,
                    )

                if template_propagation_enabled:
                    ok_rules, rule_affected = propagate_template_rules()

                    if not ok_rules:
                        stats["rule_generation_failures"] += 1

                        if self.symmetry is not None and self.sbds:
                            self._call_traced_method(
                                self.symmetry,
                                "post_failure",
                                trace_events,
                                trace_enabled,
                                depth,
                                assigned,
                                focus_letter=letter,
                            )

                        restore_branch_state()
                        assigned.pop(letter, None)
                        continue

                    affected_letters |= rule_affected

                if any(
                    other not in assigned and not domains[other] for other in letters
                ):
                    logger.debug(
                        "%s%sWipe-out after pruning at %s = %s",
                        log_tag,
                        "  " * (depth - 1),
                        letter,
                        value,
                    )

                    if self.symmetry is not None and self.sbds:
                        self._call_traced_method(
                            self.symmetry,
                            "post_failure",
                            trace_events,
                            trace_enabled,
                            depth,
                            assigned,
                            focus_letter=letter,
                        )

                    restore_branch_state()
                    assigned.pop(letter, None)
                    continue

                ok = True

                for lhs_list, rhs_list, rxn in expanded_rxs:
                    letters_in_rx = set(lhs_list + rhs_list)

                    if letter not in letters_in_rx:
                        continue

                    if all(x in assigned for x in letters_in_rx):
                        if not check_full_reaction(rxn):
                            logger.debug(
                                "%s%sFull check failed in %s at %s = %s",
                                log_tag,
                                "  " * (depth - 1),
                                rxn,
                                letter,
                                value,
                            )
                            ok = False
                            break

                if ok:
                    stop = recurse()

                    if stop:
                        depth -= 1
                        return True

                else:
                    logger.debug(
                        "%s%sBacktrack %s = %s",
                        log_tag,
                        "  " * (depth - 1),
                        letter,
                        value,
                    )

                    if self.symmetry is not None and self.sbds:
                        self._call_traced_method(
                            self.symmetry,
                            "post_failure",
                            trace_events,
                            trace_enabled,
                            depth,
                            assigned,
                            focus_letter=letter,
                        )

                if self.symmetry is not None and self.sbdd:
                    self._call_traced_method(
                        self.symmetry,
                        "mark_done",
                        trace_events,
                        trace_enabled,
                        depth,
                        assigned,
                        focus_letter=letter,
                    )

                restore_branch_state()
                assigned.pop(letter, None)

            depth -= 1
            return False

        recurse()

        elapsed = perf_counter() - start

        termination = (
            "first_solution" if stop_at_first and solutions else "search_exhausted"
        )
        logger.info(
            "%sBacktrack solve finished | solutions=%d elapsed=%.3fs "
            "termination=%s nodes=%d max_assigned=%d",
            log_tag,
            len(solutions),
            elapsed,
            termination,
            stats["nodes"],
            max_assigned_species,
        )

        info: Dict[str, Any] = {
            "solution_count": len(solutions),
            "frontier": self.frontier,
            "allow_unknown": unknown_mode,
            "propagate_temp": closed_template_propagation,
            "max_assigned_species": max_assigned_species,
            "termination": termination,
            "stats": stats,
        }

        if unknown_mode:
            info["require_input_coverage"] = True
            info["input_pool_size"] = len(pool_set)
            info["unknown_token"] = unknown_token
            info["rule_support"] = {
                key: sorted(value) for key, value in rule_support.items()
            }
            info["generated_by"] = {
                key: sorted(value) for key, value in generated_by.items()
            }
            info["rule_gaps"] = [
                {
                    "reaction": reaction,
                    "side": side,
                    "input_values": list(values),
                }
                for reaction, side, values in sorted(rule_gaps)
            ]

        if template_cache is not None:
            info["template_cache"] = {
                "size": template_cache.size,
                "hits": template_cache.hits,
                "misses": template_cache.misses,
            }

        if self.symmetry is not None:
            info["orbits_count"] = len(self.symmetry.bucket.orbits)
            info["orbits"] = self.symmetry.bucket.orbits

        if trace_enabled:
            self.last_traces = trace_events
            info["trace_count"] = len(trace_events)
            log_pruning_traces(
                logger,
                self.last_traces,
                title=f"{log_tag}BacktrackSolver last_traces",
            )

        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="backtrack",
            info=info,
        )
