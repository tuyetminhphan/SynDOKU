"""Constraint-propagating backtracking solver."""

from __future__ import annotations

import logging
from inspect import Parameter, signature
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from collections import Counter, defaultdict

from ..models.result import SolveResult
from ..models.domain import Domain
from ..propagation.domain_pruner import DomainPruner
from ..search.entity_selector import EntitySelector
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
from ..symmetry.detection import independent_symmetry_blocks
from ..symmetry.lex_leader import _lex_leader_constraints
from ..utils.trace import PruningTrace
from ..utils.log_helpers import log_pruning_traces


logger = logging.getLogger(__name__)


class BacktrackSolver:
    """
    Constraint-solving backtracker with domain propagation.

    The complete problem is solved in one search so all-different and
    propagation state remain global.

    Initial pruning is always global.

    Recursive pruning can be either:

    - frontier-based, when ``frontier=True``
    - global at every recursive branch, when ``frontier=False``

    In frontier mode, after assigning an entity label ``L``, only reactions touched by
    ``L`` and other newly changed entity labels are reconsidered by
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
        :param atom: Validator for elemental balance. Pass ``AtomBalance()`` to
            check the assigned molecular formulas for each reaction.
        :param temp: Validator for reaction templates. Pass ``TemplateValidation()``
            to check assigned molecular structures against the problem's rules.
        :param mass: Prune candidates using the mass ranges compatible with
            each reaction's stoichiometry.
        :param decimals: Number of decimal places used when converting
            candidate masses to scaled integers for mass propagation.
        :param composition: Prune candidates using componentwise comparisons
            of elemental compositions. The default ``None`` enables this when
            an atom-balance validator is supplied.
        :param io: Prune candidates using isomer and oligomer groups inferred
            from the network's conservation laws.
        :param frontier: Revisit only reactions affected by changed domains
            during recursive propagation. Set to ``False`` to revisit the full network.
        :param sbds: Enable symmetry breaking during search by recording
            forbidden partial assignments derived from equivalent branches.
        :param sbdd: Enable symmetry breaking by dominance detection. Skip a
            partial assignment if an equivalent state has already been visited.
        :param lex_leader: Enforce ordering constraints on equivalent entity
            labels to retain one representative per symmetry class.
        :param max_iters: Maximum propagation rounds in each domain-pruning call.
            Propagation can stop earlier when no domains change.
        :param rule_backend: Backend for applying templates during propagation.
            If omitted, the solver configures a SynReactor backend.
        :param propagate_temp: Apply rules as soon as a reaction's left-hand
            side is assigned and use the generated products to narrow the
            right-hand domains. This option applies to complete solves.
        :param rule_relaxed: Allow candidate templates with at least as many
            components on each side as the reaction. Set to ``False`` to
            require exact component counts.
        :param output_permutations: Consider different orderings of products
            when matching generated tuples to right-hand entity labels.
        :param max_rule_tuples: Maximum generated tuples kept for one
            complete-side rule application.
        :param explicit_h: Override SynReactor's explicit-hydrogen mode for
            template validation and the default propagation backend.
        :param implicit_temp: Override SynReactor's implicit-template mode.
            Cannot be enabled together with ``explicit_h``.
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

    # Trace compatibility helpers

    @staticmethod
    def _accepts_kwarg(fn: Any, name: str) -> bool:
        """
        Return whether a callable accepts a keyword argument.

        This lets the solver pass ``traces`` / ``depth`` only to components that
        support them, while keeping older constraints compatible.

        :param fn: Callable to inspect.
        :param name: Keyword name.
        :return: Whether the callable accepts the keyword.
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
        :param out: Trace accumulator.
        :param enabled: Whether tracing is enabled.
        :return: None.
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
        :param method_name: Method name.
        :param trace_events: Trace accumulator.
        :param trace_enabled: Whether traces are enabled.
        :param depth: Optional search depth.
        :param args: Positional method arguments.
        :param kwargs: Keyword method arguments.
        :return: Method return value.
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
        :param trace_events: Trace accumulator.
        :param trace_enabled: Whether tracing is enabled.
        :return: Domain mapping.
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

    # Public solve

    def solve(
        self,
        problem: Problem,
        stop_at_first: bool = False,
        *,
        traces: bool = False,
        fixed_assignment: Optional[Mapping[str, str]] = None,
    ) -> SolveResult:
        """
        Solve the assignment problem using backtracking.

        If ``traces=True``, trace events are stored in :attr:`last_traces`.
        In complete mode, a network without a strictly positive conservation
        law returns zero solutions before search with termination code
        ``nonconservative_network``.
        A fixed assignment restricts the initial domains before propagation.
        Symmetry pruning is disabled for that solve so the search respects
        the supplied entity labels.

        For complete solves with lex-leader or SBDD enabled, coupled
        symmetries use lex-leader constraints derived from automorphisms of
        the whole network. The constraints propagate during search.

        :param problem: Abstract reactions, candidate molecules, and optional
            reaction rules to use for this search.
        :param stop_at_first: Return as soon as an assignment passes the enabled
            validation checks. The default enumerates solutions subject to
            symmetry pruning.
        :param traces: Record pruning and validation events in
            ``solver.last_traces`` for this solve.
        :param fixed_assignment: Known entity labels mapped to candidate IDs
            from the problem's molecule library.
        :return: Assignments, elapsed time, backend name, and search diagnostics.
        :raises ValueError: If a fixed entity label or candidate ID is unknown, or
            if more than one entity is fixed to the same candidate ID.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models.problem import Problem
            >>> from syndoku.solvers.backtrack import BacktrackSolver
            >>> from syndoku.validation.atom_balance import AtomBalance
            >>> problem = Problem.parse(
            ...     reactions=["2A >> B"],
            ...     molecular_formulas={"m1": "H2", "m2": "H4"},
            ... )
            >>> solver = BacktrackSolver(atom=AtomBalance())
            >>> result = solver.solve(
            ...     problem, stop_at_first=True, fixed_assignment={"A": "m1"}
            ... )
            >>> result.solutions
            [{'A': 'm1', 'B': 'm2'}]

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models.problem import Problem
            >>> from syndoku.solvers.backtrack import BacktrackSolver
            >>> problem = Problem.parse(
            ...     reactions=["A >> B + C", "A >> C"],
            ...     molecular_formulas=["H2", "H4", "H6"],
            ... )
            >>> solver = BacktrackSolver()
            >>> result = solver.solve(problem, traces=True)
            >>> result.info["termination"]
            'nonconservative_network'
            >>> solver.last_traces[0].reason
            'No strictly positive entity masses balance all reactions.'
        """
        trace_enabled = bool(traces)
        self.last_traces = []
        logger.info(
            "Backtrack solve started | entity_labels=%d reactions=%d candidates=%d "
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
            fixed_assignment=fixed_assignment,
        )

    # Core solve

    def _solve_problem(
        self,
        problem: Problem,
        stop_at_first: bool = False,
        *,
        log_tag: str = "",
        traces: bool = False,
        fixed_assignment: Optional[Mapping[str, str]] = None,
    ) -> SolveResult:
        """
        Solve the complete problem.

        :param problem: Problem to solve.
        :param stop_at_first: Whether to stop after the first solution.
        :param log_tag: Log prefix.
        :param traces: Whether to collect trace events.
        :param fixed_assignment: Known entity labels mapped to candidate IDs.
        :return: Solve result.
        """
        stats: Dict[str, Any] = {
            # Search-tree size
            "nodes": 0,  # number of recursive states visited
            "branches": 0,  # number of candidate assignments tried
            "max_assigned_entities": 0,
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
        trace_enabled = bool(traces)
        self.last_traces = []
        self.symmetry = None
        self.last_analysis = None

        fixed = dict(fixed_assignment or {})
        reserved: Set[str] = set()
        for entity_label, candidate in fixed.items():
            if entity_label not in problem.entities:
                raise ValueError(f"Unknown entity in fixed assignment: {entity_label!r}")
            if candidate not in problem.molecules.formulas:
                raise ValueError(
                    f"Unknown candidate in fixed assignment: {candidate!r}"
                )
            if candidate in reserved:
                raise ValueError(
                    f"Candidate {candidate!r} is fixed to multiple entities."
                )
            reserved.add(candidate)

        unknown_mode = bool(self.allow_unknown)
        if not unknown_mode and not problem.network.is_conservative():
            termination = "nonconservative_network"
            reason = "No strictly positive entity masses balance all reactions."
            logger.info(
                "%sBacktrack solve terminated before search | termination=%s | %s",
                log_tag,
                termination,
                reason,
            )
            rejection_info: Dict[str, Any] = {
                "solution_count": 0,
                "frontier": self.frontier,
                "allow_unknown": unknown_mode,
                "propagate_temp": False,
                "max_assigned_entities": 0,
                "termination": termination,
                "termination_reason": reason,
                "stats": stats,
            }
            if trace_enabled:
                self.last_traces.append(
                    PruningTrace(
                        kind="precheck",
                        event=termination,
                        entity_labels=problem.entities,
                        result=False,
                        reason=reason,
                    )
                )
                rejection_info["trace_count"] = len(self.last_traces)
                log_pruning_traces(
                    logger,
                    self.last_traces,
                    title=f"{log_tag}BacktrackSolver last_traces",
                )

            return SolveResult(
                solutions=[],
                elapsed_sec=perf_counter() - start,
                backend="backtrack",
                info=rejection_info,
            )

        logger.info("%sBacktrack search started", log_tag)
        trace_events: List[PruningTrace] = []
        unknown_token = str(self.unknown_token or "__UNKNOWN__")
        entity_labels: List[str] = list(problem.entities)
        search_state = SearchState.initial(
            problem,
            include_unknown=unknown_mode,
            unknown_token=unknown_token,
        )
        domains: Dict[str, List[str]] = search_state.domains.as_dict()
        if fixed:
            domains = {
                entity_label: (
                    [fixed[entity_label]]
                    if entity_label in fixed
                    else [
                        candidate
                        for candidate in candidates
                        if candidate not in reserved
                    ]
                )
                for entity_label, candidates in domains.items()
            }
        pool_set: Set[str] = set(problem.molecules)

        symmetry_enabled = not fixed and (self.sbds or self.sbdd or self.lex_leader)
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

            for entity_label in entity_labels:
                if unknown_token not in domains.get(entity_label, []):
                    domains.setdefault(entity_label, []).append(unknown_token)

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
            for entity_label in entity_labels:
                if unknown_token not in domains.get(entity_label, []):
                    domains.setdefault(entity_label, []).append(unknown_token)

        logger.info(
            "%sInitial domain sizes after domain pruning: %s",
            log_tag,
            {entity_label: len(domains[entity_label]) for entity_label in entity_labels},
        )

        swap_blocks: Tuple[frozenset[str], ...] = ()
        order_pairs: Tuple[Tuple[str, str], ...] = ()
        if symmetry_enabled and not unknown_mode and (self.lex_leader or self.sbdd):
            swap_blocks, order_pairs = _lex_leader_constraints(problem.network, domains)
        elif self.last_analysis.symmetry_orbits:
            swap_blocks = independent_symmetry_blocks(
                problem.network.text(), self.last_analysis.symmetry_orbits
            )

        order_pairs_by_entity_label: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        if order_pairs:
            for lower, upper in order_pairs:
                order_pairs_by_entity_label[lower].append((lower, upper))
                order_pairs_by_entity_label[upper].append((lower, upper))
            logger.info(
                "%sSymmetry enabled with %d automorphism-derived ordering constraints",
                log_tag,
                len(order_pairs),
            )

        elif swap_blocks:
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
                return value_keys.get(cid, (1, cid))

            self.symmetry = SymmetryBreaking.from_orbits(
                swap_blocks,
                domains_at_init=domains,
                value_key=value_key,
                enforce_orbit_order=self.lex_leader,
                sbds_enabled=self.sbds,
                sbdd_enabled=self.sbdd,
                require_equal_init_domains=True,
            )

            logger.info(
                "%sSymmetry enabled with %d independent block(s) | SBDS=%s SBDD=%s LEX=%s",
                log_tag,
                len(swap_blocks),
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
        max_assigned_entities = 0

        logger.info(
            "%sAssignment progress: 0/%d entities assigned",
            log_tag,
            len(entity_labels),
        )

        def select_unassigned() -> Optional[str]:
            unassigned = [label for label in entity_labels if label not in assigned]

            if unknown_mode:
                unassigned = [
                    entity_label
                    for entity_label in unassigned
                    if any(value != unknown_token for value in domains[entity_label])
                ]

            if not unassigned:
                return None

            dom_obj = Domain({label: tuple(domains[label]) for label in entity_labels})
            selector = EntitySelector(
                problem,
                dom_obj,
                conservation_law=self.last_analysis.conservation_law,
                use_side_completion_gain=unknown_mode,
            )

            return selector.next_entity_label(set(unassigned))

        def order_values(entity_label: str) -> List[str]:
            score = {}

            for value in domains[entity_label]:
                s = sum(
                    1
                    for other in entity_labels
                    if other != entity_label and value in domains[other]
                )
                score[value] = s

            if unknown_mode:
                return sorted(
                    domains[entity_label],
                    key=lambda value: (value == unknown_token, score[value]),
                )

            return sorted(domains[entity_label], key=lambda value: score[value])

        def call_constraint_check(
            constraint: Constraint,
            *args: Any,
            **kwargs: Any,
        ) -> bool:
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
            stats["full_reaction_checks"] += 1

            present = {term.entity_label for term in (*rxn.lhs, *rxn.rhs)}

            if unknown_mode and any(
                assigned.get(entity_label) == unknown_token for entity_label in present
            ):
                return True

            mapping = {
                entity_label: problem.molecules.formulas[assigned[entity_label]]
                for entity_label in present
                if assigned[entity_label] in problem.molecules.formulas
            }
            temp_mapping = {entity_label: assigned[entity_label] for entity_label in present}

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

        def changed_entity_labels_from_snapshot(
            before: Mapping[str, Sequence[str]],
            after: Mapping[str, Sequence[str]],
        ) -> Set[str]:
            changed: Set[str] = set()

            for entity_label in entity_labels:
                if len(before.get(entity_label, ())) != len(after.get(entity_label, ())):
                    changed.add(entity_label)

            return changed

        def append_domain_trace(
            *,
            event: str,
            before: Mapping[str, List[str]],
            after: Mapping[str, List[str]],
            result: Optional[bool] = None,
            reason: Optional[str] = None,
            focus_entity_label: Optional[str] = None,
        ) -> None:
            if not trace_enabled:
                return

            if result is None:
                any_change = any(
                    len(before.get(entity_label, [])) != len(after.get(entity_label, []))
                    for entity_label in before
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
                    focus_entity_label=focus_entity_label,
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

        def side_entity_labels(rxn: Reaction, side: str) -> Tuple[str, ...]:
            terms = rxn.lhs if side == "lhs" else rxn.rhs
            expanded: List[str] = []

            for term in terms:
                expanded.extend([str(term.entity_label)] * int(term.coeff))

            return tuple(expanded)

        def side_complete_known(side: Sequence[str]) -> bool:
            return all(
                entity_label in assigned and assigned[entity_label] != unknown_token
                for entity_label in side
            )

        def tuple_respects_repeated_entity_labels(
            output_entity_labels: Sequence[str],
            output_values: Sequence[str],
        ) -> bool:
            seen: Dict[str, str] = {}

            for entity_label, value in zip(output_entity_labels, output_values):
                old = seen.get(entity_label)

                if old is not None and old != value:
                    return False

                seen[entity_label] = value

            return True

        def unique_output_tuple(
            output_entity_labels: Sequence[str],
            output_values: Sequence[str],
        ) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
            seen_entity_labels: List[str] = []
            value_by_entity_label: Dict[str, str] = {}

            for entity_label, value in zip(output_entity_labels, output_values):
                if entity_label not in value_by_entity_label:
                    seen_entity_labels.append(entity_label)
                    value_by_entity_label[entity_label] = value

            return tuple(seen_entity_labels), tuple(
                value_by_entity_label[label] for label in seen_entity_labels
            )

        def append_rule_trace(
            event: str,
            rxn: Reaction,
            *,
            entity_labels_in_event: Sequence[str] = (),
            result: Optional[bool] = None,
            reason: Optional[str] = None,
            meta: Optional[Mapping[str, Any]] = None,
        ) -> None:
            if not trace_enabled:
                return

            trace_events.append(
                PruningTrace(
                    kind="partial",
                    event=event,
                    reaction=getattr(rxn, "rxn_str", str(rxn)),
                    entity_labels=tuple(sorted(set(str(x) for x in entity_labels_in_event))),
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
            key = (rxn.rxn_str, input_side, input_values)

            if key in rule_gaps:
                return

            rule_gaps.add(key)
            stats["rule_gap_events"] += 1
            append_rule_trace(
                event,
                rxn,
                entity_labels_in_event=side_entity_labels(rxn, input_side),
                result=None,
                reason=reason,
                meta={
                    "input_side": input_side,
                    "input_values": list(input_values),
                    **dict(meta or {}),
                },
            )

        def enforce_tuple_constraints() -> Tuple[bool, bool, Set[str]]:
            nonlocal tuple_constraints

            if not tuple_constraints:
                return True, False, set()

            changed = False
            affected: Set[str] = set()
            new_constraints: List[TupleConstraint] = []
            domain_sets = {label: set(domains.get(label, [])) for label in entity_labels}

            for constraint in tuple_constraints:
                if any(
                    assigned.get(entity_label) == unknown_token
                    for entity_label in constraint.entity_labels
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
                                entity_labels=constraint.entity_labels,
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

                for idx, entity_label in enumerate(filtered.entity_labels):
                    if entity_label in assigned:
                        continue

                    projection = {tup[idx] for tup in filtered.tuples}
                    old_values = list(domains.get(entity_label, []))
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
                        domains[entity_label] = new_values
                        changed = True
                        affected.add(entity_label)
                        stats["tuple_constraint_prunes"] += 1

                new_constraints.append(filtered)

            tuple_constraints = new_constraints
            return True, changed, affected

        def domain_add_generated_then_intersect(
            entity_label: str,
            supported: Set[str],
            rxn: Reaction,
        ) -> Tuple[bool, bool]:
            current = list(domains.get(entity_label, []))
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
                    entity_labels_in_event=[entity_label],
                    result=False,
                    reason="domain emptied by complete-side rule support",
                    meta={"supported": sorted(supported), "current": current[:30]},
                )
                return False, False

            if new_domain != current:
                before = {entity_label: current}
                domains[entity_label] = new_domain
                after = {entity_label: new_domain}
                append_domain_trace(
                    event="rule_domain_update",
                    before=before,
                    after=after,
                    reason="domain updated by complete-side rule support",
                    focus_entity_label=entity_label,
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
            if template_use_index is None or template_cache is None:
                return True, False, set()

            input_entity_labels = side_entity_labels(rxn, input_side)

            if not side_complete_known(input_entity_labels):
                return True, False, set()

            input_values = tuple(assigned[entity_label] for entity_label in input_entity_labels)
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
            output_entity_labels = side_entity_labels(rxn, output_side)
            allowed = {
                tuple(output_tuple)
                for output_tuple in all_tuples
                if len(output_tuple) == len(output_entity_labels)
                and tuple_respects_repeated_entity_labels(output_entity_labels, output_tuple)
            }

            # Respect already assigned values on the output side.
            allowed = {
                output_tuple
                for output_tuple in allowed
                if all(
                    output_entity_labels[i] not in assigned
                    or assigned[output_entity_labels[i]] == unknown_token
                    or assigned[output_entity_labels[i]] == output_tuple[i]
                    for i in range(len(output_entity_labels))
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
                            "output_entity_labels": list(output_entity_labels),
                            "output_letters": list(output_entity_labels),
                        },
                    )
                    return True, False, set()

                stats["rule_generation_failures"] += 1
                return False, False, set()

            changed = False
            affected: Set[str] = set()

            if all(
                entity_label in assigned and assigned[entity_label] != unknown_token
                for entity_label in output_entity_labels
            ):
                actual = tuple(assigned[entity_label] for entity_label in output_entity_labels)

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
                    entity_labels_in_event=output_entity_labels,
                    result=True,
                    reason="assigned output side is generated by a compatible rule",
                    meta={"input_side": input_side, "support": sorted(support_labels)},
                )
                return True, False, set()

            for entity_label in tuple(dict.fromkeys(output_entity_labels)):
                supported = {
                    output_tuple[i]
                    for output_tuple in allowed
                    for i, output_entity_label in enumerate(output_entity_labels)
                    if output_entity_label == entity_label
                }

                if entity_label in assigned and assigned[entity_label] != unknown_token:
                    if assigned[entity_label] not in supported:
                        stats["rule_generation_failures"] += 1
                        return False, changed, affected
                    continue

                ok, changed_here = domain_add_generated_then_intersect(
                    entity_label,
                    supported,
                    rxn,
                )

                if not ok:
                    stats["rule_generation_failures"] += 1
                    return False, changed, affected

                if changed_here:
                    changed = True
                    affected.add(entity_label)

            projected: Set[Tuple[str, ...]] = set()
            projected_entity_labels: Optional[Tuple[str, ...]] = None

            for output_tuple in allowed:
                unique_entity_labels, unique_tuple = unique_output_tuple(
                    output_entity_labels,
                    output_tuple,
                )
                projected_entity_labels = unique_entity_labels
                projected.add(unique_tuple)

            if projected_entity_labels and len(projected_entity_labels) >= 2:
                cname = f"{rxn.rxn_str}:{input_side}->{output_side}:{input_values}"

                if not any(c.name == cname for c in tuple_constraints):
                    tuple_constraints.append(
                        TupleConstraint(
                            cname,
                            projected_entity_labels,
                            projected,
                            provenance=(
                                f"{rxn.rxn_str} from {input_side}="
                                f"{input_values} supports {projected_entity_labels}"
                            ),
                        )
                    )
                    stats["tuple_constraint_events"] += 1
                    changed = True

            rule_support[rxn.rxn_str].update(support_labels)
            propagated_rule_inputs.add(app_key)

            for output_tuple in allowed:
                for out_entity_label, out_value in zip(output_entity_labels, output_tuple):
                    if out_value not in pool_set:
                        generated_by[out_entity_label].add(
                            f"{rxn.rxn_str}:{input_side}->{output_side}"
                        )

            stats["rule_propagation_events"] += 1
            append_rule_trace(
                "rule_propagate",
                rxn,
                entity_labels_in_event=output_entity_labels,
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
            if not unknown_mode:
                return False

            return all(
                entity_label in assigned
                or not any(value != unknown_token for value in domains[entity_label])
                for entity_label in entity_labels
            )

        def used_input_molecules(
            assignment: Optional[Mapping[str, str]] = None,
        ) -> Set[str]:
            current = assigned if assignment is None else assignment
            return {value for value in current.values() if value in pool_set}

        def missing_input_molecules(
            assignment: Optional[Mapping[str, str]] = None,
        ) -> Set[str]:
            return set(pool_set) - used_input_molecules(assignment)

        def input_pool_covered(
            assignment: Optional[Mapping[str, str]] = None,
        ) -> bool:
            return not missing_input_molecules(assignment)

        def input_pool_coverage_possible() -> bool:
            """Return whether all original pool molecules can still be used.

            In unknown mode, generated molecules and ``unknown_token`` may occur
            in domains, but every molecule originally present in
            ``problem.molecules.formulas`` must appear in the accepted assignment.  This
            check performs a small bipartite matching test between missing input
            molecules and remaining unassigned entity labels.
            """
            if not unknown_mode:
                return True

            missing = sorted(missing_input_molecules())

            if not missing:
                return True

            remaining_entity_labels = [label for label in entity_labels if label not in assigned]

            if len(missing) > len(remaining_entity_labels):
                return False

            candidates_by_value: Dict[str, List[str]] = {
                value: [
                    entity_label
                    for entity_label in remaining_entity_labels
                    if value in domains.get(entity_label, [])
                ]
                for value in missing
            }

            if any(not holders for holders in candidates_by_value.values()):
                return False

            ordered_missing = sorted(
                missing,
                key=lambda value: (len(candidates_by_value[value]), value),
            )
            used_entity_labels: Set[str] = set()

            def match(idx: int) -> bool:
                if idx == len(ordered_missing):
                    return True

                value = ordered_missing[idx]

                for entity_label in candidates_by_value[value]:
                    if entity_label in used_entity_labels:
                        continue

                    used_entity_labels.add(entity_label)

                    if match(idx + 1):
                        return True

                    used_entity_labels.remove(entity_label)

                return False

            return match(0)

        def reject_input_coverage(reason: str) -> None:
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
            sol = {label: assigned.get(label, unknown_token) for label in entity_labels}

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
            nonlocal domains
            nonlocal depth
            nonlocal max_assigned_entities

            depth += 1
            stats["nodes"] += 1

            assigned_entities = len(assigned)
            if assigned_entities > max_assigned_entities:
                max_assigned_entities = assigned_entities
                stats["max_assigned_entities"] = max_assigned_entities
                logger.info(
                    "%sAssignment progress: %d/%d entities assigned",
                    log_tag,
                    max_assigned_entities,
                    len(entity_labels),
                )

            if unknown_mode and not input_pool_coverage_possible():
                reject_input_coverage(
                    "remaining unassigned entity_labels cannot cover all input molecules"
                )
                depth -= 1
                return False

            if len(assigned) == len(entity_labels):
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

            entity_label = select_unassigned()

            if entity_label is None:
                if unknown_mode:
                    stop = accept_unknown_solution("no selectable non-unknown variable")
                    depth -= 1
                    return stop

                depth -= 1
                return False

            logger.debug(
                "%s%sSelect entity_label %s domain=%d",
                log_tag,
                "  " * (depth - 1),
                entity_label,
                len(domains[entity_label]),
            )

            for value in order_values(entity_label):
                stats["branches"] += 1
                logger.debug(
                    "%s%sTry %s = %s",
                    log_tag,
                    "  " * (depth - 1),
                    entity_label,
                    value,
                )

                assigned[entity_label] = value
                orig_domains = {other: domains[other][:] for other in entity_labels}
                orig_tuple_constraints = [
                    TupleConstraint(
                        c.name,
                        c.entity_labels,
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
                    nonlocal tuple_constraints
                    nonlocal rule_support
                    nonlocal generated_by
                    nonlocal rule_gaps
                    nonlocal propagated_rule_inputs

                    for other in entity_labels:
                        domains[other] = orig_domains[other]

                    tuple_constraints = [
                        TupleConstraint(
                            c.name,
                            c.entity_labels,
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

                affected_entity_labels: Set[str] = {entity_label}

                # All-different forward checking.
                failed = False
                before_forward = {other: domains[other][:] for other in entity_labels}

                for other in entity_labels:
                    if other == entity_label:
                        continue

                    if unknown_mode and value == unknown_token:
                        continue

                    if value in domains[other]:
                        domains[other] = [x for x in domains[other] if x != value]
                        affected_entity_labels.add(other)

                        if not domains[other]:
                            failed = True
                            break

                append_domain_trace(
                    event="all_different_forward_check",
                    before=before_forward,
                    after=domains,
                    result=False if failed else None,
                    reason="all-different removed assigned value from other domains",
                    focus_entity_label=entity_label,
                )

                if failed:
                    stats["forward_check_failures"] += 1
                    logger.debug(
                        "%s%sForward-check failed at %s = %s",
                        log_tag,
                        "  " * (depth - 1),
                        entity_label,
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
                            focus_entity_label=entity_label,
                        )

                    restore_branch_state()
                    assigned.pop(entity_label, None)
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
                        focus_entity_label=entity_label,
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
                                focus_entity_label=entity_label,
                            )

                        restore_branch_state()
                        assigned.pop(entity_label, None)
                        continue

                    affected_entity_labels |= self.symmetry.last_changed_entity_labels

                    if any(
                        other not in assigned and not domains[other]
                        for other in entity_labels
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
                                focus_entity_label=entity_label,
                            )

                        restore_branch_state()
                        assigned.pop(entity_label, None)
                        continue

                for lower, upper in order_pairs_by_entity_label.get(entity_label, ()):
                    other = upper if entity_label == lower else lower
                    candidates = (
                        [assigned[other]] if other in assigned else domains[other]
                    )
                    if entity_label == lower:
                        supported = [
                            candidate for candidate in candidates if value < candidate
                        ]
                    else:
                        supported = [
                            candidate for candidate in candidates if candidate < value
                        ]

                    if trace_enabled and len(supported) != len(candidates):
                        trace_events.append(
                            PruningTrace.from_domains(
                                kind="symmetry",
                                event="automorphism_order",
                                rule="LEX_LEADER",
                                before={other: candidates},
                                after={other: supported},
                                assignment=assigned,
                                depth=depth,
                                focus_entity_label=entity_label,
                                result=bool(supported),
                                reason=f"Candidate ID for {lower} must precede {upper}.",
                            )
                        )
                    if not supported:
                        failed = True
                        break
                    if other not in assigned and len(supported) != len(candidates):
                        domains[other] = supported
                        affected_entity_labels.add(other)

                if failed:
                    stats["symmetry_prunes"] += 1
                    restore_branch_state()
                    assigned.pop(entity_label, None)
                    continue

                # Domain pruning:
                # - frontier mode: only reactions touched by affected entity_labels
                # - global mode: all reactions
                domains = pruner.iterative_prune(
                    problem,
                    domains=domains,
                    assigned=assigned,
                    max_iters=self.max_iters,
                    affected_entity_labels=(affected_entity_labels if self.frontier else None),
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
                        focus_entity_label=entity_label,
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
                                focus_entity_label=entity_label,
                            )

                        restore_branch_state()
                        assigned.pop(entity_label, None)
                        continue

                    affected_entity_labels |= rule_affected

                if any(
                    other not in assigned and not domains[other] for other in entity_labels
                ):
                    logger.debug(
                        "%s%sWipe-out after pruning at %s = %s",
                        log_tag,
                        "  " * (depth - 1),
                        entity_label,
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
                            focus_entity_label=entity_label,
                        )

                    restore_branch_state()
                    assigned.pop(entity_label, None)
                    continue

                ok = True

                for lhs_list, rhs_list, rxn in expanded_rxs:
                    entity_labels_in_rx = set(lhs_list + rhs_list)

                    if entity_label not in entity_labels_in_rx:
                        continue

                    if all(x in assigned for x in entity_labels_in_rx):
                        if not check_full_reaction(rxn):
                            logger.debug(
                                "%s%sFull check failed in %s at %s = %s",
                                log_tag,
                                "  " * (depth - 1),
                                rxn,
                                entity_label,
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
                        entity_label,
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
                            focus_entity_label=entity_label,
                        )

                if self.symmetry is not None and self.sbdd:
                    self._call_traced_method(
                        self.symmetry,
                        "mark_done",
                        trace_events,
                        trace_enabled,
                        depth,
                        assigned,
                        focus_entity_label=entity_label,
                    )

                restore_branch_state()
                assigned.pop(entity_label, None)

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
            max_assigned_entities,
        )

        info: Dict[str, Any] = {
            "solution_count": len(solutions),
            "frontier": self.frontier,
            "allow_unknown": unknown_mode,
            "propagate_temp": closed_template_propagation,
            "max_assigned_entities": max_assigned_entities,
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
