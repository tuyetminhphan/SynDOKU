"""Canonical MILP solver implementation."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from inspect import Parameter, signature
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from ..models.result import SolveResult
from ..chem.reaction import Reaction
from ..chem.utils import element_counts
from ..validation.base import Constraint
from ..propagation.domain_pruner import DomainPruner
from ..propagation.mass_index import compute_candidate_masses
from ..models.problem import Problem
from ..models.problem_analysis import ProblemAnalysis, ProblemAnalyzer
from ..models.search_state import SearchState
from ..symmetry.detection import independent_symmetry_blocks
from ..templates.applicability import rxn2temp
from ..utils.trace import PruningTrace


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ExactValidationOutcome:
    """Result of exact validation with an optional reaction-local failure."""

    valid: bool
    failed_reaction: Optional[Reaction] = None


class MILPSolver:
    """
    MILP/0-1 ILP solver for SynDOKU full-assignment mode.

    Install the ``milp`` extra for a compatible PuLP 3.x optimizer.

    The solver reuses one MILP model and adds no-good cuts between solves.
    It can add mass balance equations and cache exact template checks.

    Tuple/table constraints are intentionally excluded.

    :param atom: Optional validator for elemental balance.
    :param temp: Optional validator for reaction templates.
    :param mass: Enable mass-based domain pruning and automatic mass balance encoding.
    :param decimals: Decimal precision used to scale candidate masses.
    :param io: Prune candidates using isomer and oligomer groups.
    :param composition: Enable componentwise composition pruning.
    :param lex_leader: Add ordering constraints for equivalent entities.
    :param use_orbit_invariant_nogoods: Use no-good cuts that cover equivalent
        assignments within symmetry orbits.
    :param sbdd: Use symmetry dominance detection to skip equivalent assignments.
    :param exact_reaction_ordering: Order reactions by template availability
        when validating a candidate assignment.
    :param encode_atom_balance: Add elemental balance equations to the MILP.
        The default infers this from the configured validators.
    :param encode_mass_balance: Add stoichiometric mass equations to the MILP.
        The default adds them when mass pruning is enabled and atom balance
        is not already encoded.
    :param cache_exact_checks: Reuse validation results for the same assigned reaction.
    :param skip_encoded_linear_exact_checks: Skip validator checks already
        enforced by linear constraints.
    :param auto_fallback_on_solver_error: Retry without encoded mass balance
        when the optimizer raises an error on the strengthened model.
    :param forbid_unknown: Exclude the reserved unknown value from assignments.
    :param unique_unknown: Count the unknown value toward the all-different constraint.
    :param objective: Use ``"zero"`` for feasibility or ``"rank"`` to rank assignments
        using the order of entity labels and candidate IDs.
    :param mip_msg: Enable output from the underlying MILP optimizer.
    :param time_limit: Time limit in seconds for the default optimizer.
    :param gap_rel: Relative optimality gap accepted by the default optimizer.
    :param pulp_solver: Optional PuLP optimizer to use instead of the default.
    """

    def __init__(
        self,
        *,
        atom: Optional[Constraint] = None,
        temp: Optional[Constraint] = None,
        mass: bool = True,
        decimals: int = 5,
        io: bool = True,
        composition: bool = True,
        lex_leader: bool = True,
        use_orbit_invariant_nogoods: bool = True,
        sbdd: bool = True,
        exact_reaction_ordering: bool = True,
        encode_atom_balance: Optional[bool] = None,
        encode_mass_balance: Optional[bool] = None,
        cache_exact_checks: bool = True,
        skip_encoded_linear_exact_checks: bool = True,
        auto_fallback_on_solver_error: bool = True,
        forbid_unknown: bool = True,
        unique_unknown: bool = False,
        objective: str = "zero",
        mip_msg: bool = False,
        time_limit: Optional[float] = None,
        gap_rel: Optional[float] = None,
        pulp_solver: Any = None,
    ) -> None:
        self.atom = atom
        self.temp = temp
        self.validations: Tuple[Constraint, ...] = tuple(
            validation for validation in (atom, temp) if validation is not None
        )

        self.mass = bool(mass)
        self.decimals = int(decimals)

        self.io = bool(io)
        self.composition = bool(composition)

        self.lex_leader = bool(lex_leader)
        self.use_orbit_invariant_nogoods = bool(use_orbit_invariant_nogoods)
        self.sbdd = bool(sbdd)
        self.exact_reaction_ordering = bool(exact_reaction_ordering)

        self.encode_atom_balance = encode_atom_balance
        self.encode_mass_balance = encode_mass_balance
        self.cache_exact_checks = bool(cache_exact_checks)
        self.skip_encoded_linear_exact_checks = bool(skip_encoded_linear_exact_checks)
        self.auto_fallback_on_solver_error = bool(auto_fallback_on_solver_error)

        self.forbid_unknown = bool(forbid_unknown)
        self.unique_unknown = bool(unique_unknown)

        if objective not in {"rank", "zero"}:
            raise ValueError("objective must be either 'rank' or 'zero'")
        self.objective = str(objective)

        self.mip_msg = bool(mip_msg)
        self.time_limit = time_limit
        self.gap_rel = gap_rel
        self.pulp_solver = pulp_solver

        self.last_traces: List[PruningTrace] = []
        self.last_analysis: Optional[ProblemAnalysis] = None

        self._template_check_cache: Dict[
            Tuple[str, str, Tuple[Tuple[str, str], ...]],
            bool,
        ] = {}
        self._safe_orbit_cache: Dict[
            Tuple[Tuple[str, ...], Tuple[Tuple[str, ...], ...]],
            Tuple[frozenset[str], ...],
        ] = {}

    # Public API

    def solve(
        self,
        problem: Problem,
        stop_at_first: bool = False,
        *,
        max_solutions: Optional[int] = None,
        traces: bool = False,
    ) -> SolveResult:
        """
        Solve a problem with mixed-integer linear programming.

        :param problem: Reaction network and candidate libraries to use.
        :param stop_at_first: Whether to stop after finding the first solution.
        :param max_solutions: Maximum number of solutions to return.
        :param traces: Whether to record trace events.
        :return: Solutions and metadata from the MILP solve.

        **Example**

        This example requires the optional ``milp`` extra.

        .. code-block:: pycon

            >>> from syndoku.models import ProblemBuilder
            >>> from syndoku.solvers.milp import MILPSolver
            >>> from syndoku.validation import AtomBalance
            >>> problem = ProblemBuilder.from_strings(
            ...     reactions=["2A>>B"], molecular_formulas=["H2", "H4"]
            ... )
            >>> solver = MILPSolver(atom=AtomBalance())
            >>> solver.solve(problem, max_solutions=2).solutions  # doctest: +SKIP
            [{'A': 'H2', 'B': 'H4'}]
        """
        self.last_traces = []
        # Template validity depends on the problem's template pool/backend, not
        # only on the reaction text and assignment stored in the cache key.
        # Keeping this cache across solve() calls can therefore reuse stale
        # answers from another problem.
        self._template_check_cache.clear()
        trace_enabled = bool(traces)
        symmetry_enabled = (
            self.use_orbit_invariant_nogoods or self.sbdd or self.lex_leader
        )
        self.last_analysis = ProblemAnalyzer().analyze(
            problem,
            detect_symmetry=symmetry_enabled,
            find_conservation_law=self.io,
            max_level=12,
        )

        if max_solutions is None and stop_at_first:
            max_solutions = 1
        logger.info(
            "MILP solve started | entity_labels=%d reactions=%d candidates=%d "
            "stop_at_first=%s max_solutions=%s traces=%s",
            len(problem.entities),
            len(problem.network),
            len(problem.molecules.formulas),
            stop_at_first,
            max_solutions,
            trace_enabled,
        )
        logger.debug(
            "MILP configuration | objective=%s mass=%s io=%s "
            "composition=%s atom_balance=%s mass_balance=%s "
            "symmetry=(orbit:%s,dominance:%s,lex:%s)",
            self.objective,
            self.mass,
            self.io,
            self.composition,
            self._should_encode_atom_balance(),
            self._should_encode_mass_balance(),
            self.use_orbit_invariant_nogoods,
            self.sbdd,
            self.lex_leader,
        )

        return self._solve_problem(
            problem,
            stop_at_first=stop_at_first,
            max_solutions=max_solutions,
            traces=trace_enabled,
            log_tag="",
        )

    # Single MILP solve

    def _solve_problem(
        self,
        problem: Problem,
        *,
        stop_at_first: bool,
        max_solutions: Optional[int],
        traces: bool,
        log_tag: str = "",
    ) -> SolveResult:
        start = perf_counter()
        trace_events: List[PruningTrace] = []
        trace_enabled = bool(traces)
        self.last_traces = []

        domains = self._initial_pruned_domains(
            problem,
            trace_events=trace_events,
            trace_enabled=trace_enabled,
        )
        domain_sizes = {entity_label: len(values) for entity_label, values in domains.items()}
        logger.info(
            "%sMILP domains prepared | min=%d max=%d total=%d sizes=%s",
            log_tag,
            min(domain_sizes.values(), default=0),
            max(domain_sizes.values(), default=0),
            sum(domain_sizes.values()),
            domain_sizes,
        )

        empty = {entity_label: values for entity_label, values in domains.items() if not values}
        if empty:
            elapsed = perf_counter() - start
            logger.warning(
                "%sMILP solve stopped before model construction | "
                "reason=empty_domain entity_labels=%s elapsed=%.3fs",
                log_tag,
                sorted(empty),
                elapsed,
            )
            info = {
                "reason": "empty domain after pruning",
                "empty_entity_labels": sorted(empty),
                "empty_letters": sorted(empty),
                "solution_count": 0,
                "backend": "milp",
            }
            if trace_enabled:
                self.last_traces = trace_events
                info["trace_count"] = len(trace_events)
            return SolveResult([], elapsed, backend="milp", info=info)

        map_rxn2temp = None
        if problem.rules and any(
            "temp" in str(getattr(c, "name", c.__class__.__name__)).lower()
            for c in self.validations
        ):
            map_rxn2temp = rxn2temp(problem.network, problem.rules)

        # Domain propagation often proves every assignment before the MILP is
        # built. Avoid starting CBC (and then starting it again merely to prove
        # that the singleton solution is unique) in that common case.
        if all(len(values) == 1 for values in domains.values()):
            assignment = {
                str(entity_label): str(values[0]) for entity_label, values in domains.items()
            }
            unknown_token = str(getattr(problem, "unknown_token", "__UNKNOWN__"))
            unique_values = [
                value
                for value in assignment.values()
                if self.unique_unknown or value != unknown_token
            ]
            all_different = len(unique_values) == len(set(unique_values))
            exact_outcome = (
                self._check_full_assignment(
                    problem,
                    assignment,
                    trace_events=trace_events,
                    trace_enabled=trace_enabled,
                    depth=0,
                    map_rxn2temp=map_rxn2temp,
                )
                if all_different
                else _ExactValidationOutcome(valid=False)
            )
            exact_ok = exact_outcome.valid
            solutions = (
                [assignment]
                if exact_ok and (max_solutions is None or max_solutions > 0)
                else []
            )
            elapsed = perf_counter() - start
            info: Dict[str, Any] = {
                "solution_count": len(solutions),
                "status": "Optimal" if exact_ok else "Infeasible",
                "solve_rounds": 0,
                "invalid_milp_candidates": 0 if exact_ok else 1,
                "nogood_cuts": 0,
                "orbit_invariant_nogood_cuts": 0,
                "reaction_nogood_cuts": 0,
                "domain_sizes": {
                    entity_label: len(values) for entity_label, values in domains.items()
                },
                "encoded_atom_balance": self._should_encode_atom_balance(),
                "encoded_mass_balance": self._should_encode_mass_balance(),
                "encoded_symmetry_lex_leader": self.lex_leader,
                "use_orbit_invariant_nogoods": self.use_orbit_invariant_nogoods,
                "sbdd": (self.sbdd),
                "symmetry_dominance_prunes": 0,
                "symmetry_dominance_seen_classes": int(exact_ok),
                "exact_cache_size": len(self._template_check_cache),
                "singleton_fast_path": True,
                "n_binary_variables": 0,
                "n_entity_labels": len(domains),
                "n_letters": len(domains),
                "n_candidates_after_pruning": len(set(assignment.values())),
                "n_initial_nogood_cuts": 0,
                "n_all_different_constraints": 0,
                "n_atom_balance_constraints": 0,
                "n_mass_balance_constraints": 0,
                "n_orbit_order_constraints": 0,
            }
            if trace_enabled:
                self.last_traces = trace_events
                info["trace_count"] = len(trace_events)
            logger.info(
                "%sMILP singleton fast path finished | solutions=%d "
                "status=%s elapsed=%.3fs",
                log_tag,
                len(solutions),
                info["status"],
                elapsed,
            )
            return SolveResult(
                solutions=solutions,
                elapsed_sec=elapsed,
                backend="milp",
                info=info,
            )

        pulp = self._require_pulp()
        model, x, model_info = self._build_model(
            problem,
            domains,
            nogood_cuts=(),
        )
        logger.info(
            "%sMILP model built | binaries=%s candidates=%s "
            "atom_constraints=%s mass_constraints=%s",
            log_tag,
            model_info.get("n_binary_variables", 0),
            model_info.get("n_candidates_after_pruning", 0),
            model_info.get("n_atom_balance_constraints", 0),
            model_info.get("n_mass_balance_constraints", 0),
        )

        solutions: List[Dict[str, str]] = []
        invalid_candidates = 0
        solve_rounds = 0
        nogood_count = 0
        orbit_nogood_count = 0
        reaction_nogood_count = 0
        sbdd_dominance_prunes = 0
        sbdd_seen_keys: Set[Tuple[Any, ...]] = set()
        last_status = None

        while True:
            if max_solutions is not None and len(solutions) >= max_solutions:
                break

            solve_rounds += 1
            try:
                status_name = self._solve_model(model)
            except Exception as exc:
                if (
                    self.auto_fallback_on_solver_error
                    and self._should_encode_mass_balance()
                ):
                    logger.warning(
                        "%sMILP solver error with strengthened model; retrying "
                        "without encoded mass-balance constraints: %r",
                        log_tag,
                        exc,
                    )

                    old_auto = self.auto_fallback_on_solver_error
                    old_encode_mass_balance = self.encode_mass_balance
                    try:
                        self.auto_fallback_on_solver_error = False
                        self.encode_mass_balance = False

                        fallback = self._solve_problem(
                            problem,
                            stop_at_first=stop_at_first,
                            max_solutions=max_solutions,
                            traces=trace_enabled,
                            log_tag=f"{log_tag}[fallback] ",
                        )
                        fallback.info["fallback_from_solver_error"] = repr(exc)
                        fallback.info["fallback_disabled_mass_balance"] = (
                            old_encode_mass_balance is not False
                        )
                        return fallback
                    finally:
                        self.auto_fallback_on_solver_error = old_auto
                        self.encode_mass_balance = old_encode_mass_balance

                elapsed = perf_counter() - start
                logger.exception(
                    "%sMILP solver failed | round=%d solutions=%d " "elapsed=%.3fs",
                    log_tag,
                    solve_rounds,
                    len(solutions),
                    elapsed,
                )
                info: Dict[str, Any] = {
                    "solution_count": len(solutions),
                    "status": "SolverError",
                    "solver_error": repr(exc),
                    "solve_rounds": solve_rounds,
                    "invalid_milp_candidates": invalid_candidates,
                    "nogood_cuts": nogood_count,
                    "orbit_invariant_nogood_cuts": orbit_nogood_count,
                    "reaction_nogood_cuts": reaction_nogood_count,
                    "domain_sizes": {
                        entity_label: len(domains[entity_label]) for entity_label in domains
                    },
                    "encoded_atom_balance": self._should_encode_atom_balance(),
                    "encoded_mass_balance": self._should_encode_mass_balance(),
                    "encoded_symmetry_lex_leader": self.lex_leader,
                    "use_orbit_invariant_nogoods": self.use_orbit_invariant_nogoods,
                    "sbdd": self.sbdd,
                    "symmetry_dominance_prunes": sbdd_dominance_prunes,
                    "symmetry_dominance_seen_classes": len(sbdd_seen_keys),
                    "exact_cache_size": len(self._template_check_cache),
                    **model_info,
                }
                if trace_enabled:
                    self.last_traces = trace_events
                    info["trace_count"] = len(trace_events)
                return SolveResult(
                    solutions=solutions,
                    elapsed_sec=elapsed,
                    backend="milp",
                    info=info,
                )

            last_status = status_name
            logger.debug(
                "%sMILP round completed | round=%d status=%s solutions=%d "
                "invalid=%d cuts=%d",
                log_tag,
                solve_rounds,
                status_name,
                len(solutions),
                invalid_candidates,
                nogood_count,
            )

            if status_name not in {"Optimal", "Feasible"}:
                break

            assignment = self._extract_assignment(x, domains)
            if assignment is None:
                last_status = "NoIntegralAssignment"
                break

            dominance_key: Optional[Tuple[Any, ...]] = None
            if self.sbdd:
                dominance_key = self._symmetry_dominance_key(problem, assignment)

                if dominance_key in sbdd_seen_keys:
                    # SBDD-style dominance: this full assignment is symmetric to
                    # a class that has already been handled. Cut it off without
                    # running expensive exact validation again.
                    added_orbit_cut = False
                    if self.use_orbit_invariant_nogoods:
                        added_orbit_cut = self._add_orbit_invariant_nogood_cut(
                            model,
                            x,
                            assignment,
                            problem=problem,
                            cut_idx=nogood_count,
                            pulp=pulp,
                        )

                    if added_orbit_cut:
                        orbit_nogood_count += 1
                    else:
                        self._add_nogood_cut(
                            model,
                            x,
                            assignment,
                            cut_idx=nogood_count,
                            pulp=pulp,
                        )

                    nogood_count += 1
                    sbdd_dominance_prunes += 1

                    if trace_enabled:
                        trace_events.append(
                            PruningTrace.symmetry(
                                event="sbdd_dominance_prune",
                                rule="SBDD",
                                assignment=assignment,
                                depth=solve_rounds,
                                result=False,
                                reason="canonical orbit assignment class was already explored",
                                meta={"canonical_key": repr(dominance_key)},
                            )
                        )

                    continue

            exact_outcome = self._check_full_assignment(
                problem,
                assignment,
                trace_events=trace_events,
                trace_enabled=trace_enabled,
                depth=solve_rounds,
                map_rxn2temp=map_rxn2temp,
            )

            if dominance_key is not None:
                sbdd_seen_keys.add(dominance_key)

            if exact_outcome.valid:
                added_orbit_cut = False
                if self.use_orbit_invariant_nogoods:
                    added_orbit_cut = self._add_orbit_invariant_nogood_cut(
                        model,
                        x,
                        assignment,
                        problem=problem,
                        cut_idx=nogood_count,
                        pulp=pulp,
                    )

                if added_orbit_cut:
                    orbit_nogood_count += 1
                else:
                    self._add_nogood_cut(
                        model,
                        x,
                        assignment,
                        cut_idx=nogood_count,
                        pulp=pulp,
                    )
                nogood_count += 1

                solutions.append(assignment)
                logger.info(
                    "%sMILP solution accepted | index=%d round=%d",
                    log_tag,
                    len(solutions),
                    solve_rounds,
                )
                if stop_at_first:
                    break
            else:
                added_reaction_cut = False
                if exact_outcome.failed_reaction is not None:
                    added_reaction_cut = self._add_reaction_nogood_cut(
                        model,
                        x,
                        assignment,
                        reaction=exact_outcome.failed_reaction,
                        cut_idx=nogood_count,
                        pulp=pulp,
                    )

                if added_reaction_cut:
                    reaction_nogood_count += 1
                else:
                    added_orbit_cut = False
                    if self.use_orbit_invariant_nogoods:
                        added_orbit_cut = self._add_orbit_invariant_nogood_cut(
                            model,
                            x,
                            assignment,
                            problem=problem,
                            cut_idx=nogood_count,
                            pulp=pulp,
                        )

                    if added_orbit_cut:
                        orbit_nogood_count += 1
                    else:
                        self._add_nogood_cut(
                            model,
                            x,
                            assignment,
                            cut_idx=nogood_count,
                            pulp=pulp,
                        )
                nogood_count += 1
                invalid_candidates += 1

        elapsed = perf_counter() - start

        info: Dict[str, Any] = {
            "solution_count": len(solutions),
            "status": last_status,
            "solve_rounds": solve_rounds,
            "invalid_milp_candidates": invalid_candidates,
            "nogood_cuts": nogood_count,
            "orbit_invariant_nogood_cuts": orbit_nogood_count,
            "reaction_nogood_cuts": reaction_nogood_count,
            "domain_sizes": {label: len(ids) for label, ids in domains.items()},
            "encoded_atom_balance": self._should_encode_atom_balance(),
            "encoded_mass_balance": self._should_encode_mass_balance(),
            "encoded_symmetry_lex_leader": self.lex_leader,
            "use_orbit_invariant_nogoods": self.use_orbit_invariant_nogoods,
            "sbdd": self.sbdd,
            "symmetry_dominance_prunes": sbdd_dominance_prunes,
            "symmetry_dominance_seen_classes": len(sbdd_seen_keys),
            "exact_cache_size": len(self._template_check_cache),
            **model_info,
        }

        if trace_enabled:
            self.last_traces = trace_events
            info["trace_count"] = len(trace_events)

        termination = (
            "first_solution"
            if stop_at_first and solutions
            else (
                "solution_limit"
                if max_solutions is not None and len(solutions) >= max_solutions
                else str(last_status or "search_exhausted")
            )
        )
        info["termination"] = termination
        logger.info(
            "%sMILP solve finished | solutions=%d rounds=%d elapsed=%.3fs "
            "status=%s termination=%s invalid=%d cuts=%d",
            log_tag,
            len(solutions),
            solve_rounds,
            elapsed,
            last_status,
            termination,
            invalid_candidates,
            nogood_count,
        )

        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="milp",
            info=info,
        )

    # Pruning and prefiltering

    def _initial_pruned_domains(
        self,
        problem: Problem,
        *,
        trace_events: List[PruningTrace],
        trace_enabled: bool,
    ) -> Dict[str, List[str]]:
        domains = SearchState.initial(problem).domains.as_dict()
        unknown_token = "__UNKNOWN__"

        if self.forbid_unknown:
            for entity_label in list(domains):
                domains[entity_label] = [
                    str(cid) for cid in domains[entity_label] if str(cid) != unknown_token
                ]

        pruner = DomainPruner(
            io=self.io,
            mass=self.mass,
            decimals=self.decimals,
            composition=self.composition,
            conservation_law=(
                self.last_analysis.conservation_law
                if self.last_analysis is not None
                else None
            ),
        )

        domains = pruner.iterative_prune(
            problem,
            domains=domains,
            assigned=None,
            affected_only=False,
            traces=trace_enabled,
            depth=0,
        )
        self._collect_last_traces(pruner, trace_events, trace_enabled)

        if self.forbid_unknown:
            for entity_label in list(domains):
                domains[entity_label] = [
                    str(cid) for cid in domains[entity_label] if str(cid) != unknown_token
                ]

        return {
            str(entity_label): [str(cid) for cid in values]
            for entity_label, values in domains.items()
        }

    # MILP construction

    def _build_model(
        self,
        problem: Problem,
        domains: Mapping[str, Sequence[str]],
        *,
        nogood_cuts: Sequence[Mapping[str, str]],
    ) -> Tuple[Any, Dict[Tuple[str, str], Any], Dict[str, Any]]:
        pulp = self._require_pulp()

        model = pulp.LpProblem("SynDOKU_MILP", pulp.LpMinimize)

        entity_labels = [str(entity_label) for entity_label in problem.entities]
        unknown_token = str(getattr(problem, "unknown_token", "__UNKNOWN__"))

        x: Dict[Tuple[str, str], Any] = {}
        for entity_label in entity_labels:
            values = [str(cid) for cid in domains.get(entity_label, [])]
            if not values:
                raise ValueError(f"Cannot build MILP: empty domain for {entity_label!r}")

            for idx, cid in enumerate(values):
                x[(entity_label, cid)] = pulp.LpVariable(
                    self._var_name("x", entity_label, str(idx)),
                    lowBound=0,
                    upBound=1,
                    cat=pulp.LpBinary,
                )

        # Exactly one candidate per entity_label.
        for entity_label in entity_labels:
            model += (
                pulp.lpSum(x[(entity_label, cid)] for cid in domains[entity_label]) == 1,
                self._var_name("assign", entity_label),
            )

        # Global all-different over candidate IDs.
        all_candidates = sorted(
            {str(cid) for values in domains.values() for cid in values}
        )
        n_all_different_constraints = 0
        for cid in all_candidates:
            if cid == unknown_token and not self.unique_unknown:
                continue

            terms = [x[(label, cid)] for label in entity_labels if (label, cid) in x]
            # A candidate occurring in only one domain is already bounded by
            # that entity_label's exactly-one constraint and its binary upper bound.
            if len(terms) > 1:
                model += (
                    pulp.lpSum(terms) <= 1,
                    self._var_name("all_diff", cid),
                )
                n_all_different_constraints += 1

        counts = self._candidate_element_counts(problem, domains)
        elements = sorted(
            {element for cid_counts in counts.values() for element in cid_counts}
        )

        n_atom_balance_constraints = 0
        if self._should_encode_atom_balance():
            n_atom_balance_constraints = self._add_atom_balance_constraints(
                model,
                x,
                problem,
                domains,
                counts,
                elements,
                pulp=pulp,
            )

        candidate_mass = compute_candidate_masses(
            problem.molecules.formulas,
            mass_scale=int(10 ** int(self.decimals)),
            unknown_token=unknown_token,
        )

        mass_expr = self._entity_label_mass_expressions(
            x,
            domains,
            candidate_mass,
            pulp=pulp,
        )

        n_mass_balance_constraints = 0
        if self._should_encode_mass_balance():
            n_mass_balance_constraints = self._add_mass_balance_constraints(
                model,
                mass_expr,
                problem,
                pulp=pulp,
            )

        n_orbit_order_constraints = 0
        if self.lex_leader:
            n_orbit_order_constraints = self._add_orbit_order_constraints(
                model,
                x,
                problem,
                domains,
                pulp=pulp,
            )

        for cut_idx, assignment in enumerate(nogood_cuts):
            self._add_nogood_cut(
                model,
                x,
                assignment,
                cut_idx=cut_idx,
                pulp=pulp,
            )

        model += self._objective_expr(
            x,
            domains,
            problem,
            pulp=pulp,
        )

        info = {
            "n_binary_variables": len(x),
            "n_entity_labels": len(entity_labels),
            "n_letters": len(entity_labels),
            "n_candidates_after_pruning": len(all_candidates),
            "n_initial_nogood_cuts": len(nogood_cuts),
            "n_all_different_constraints": n_all_different_constraints,
            "n_atom_balance_constraints": n_atom_balance_constraints,
            "n_mass_balance_constraints": n_mass_balance_constraints,
            "n_orbit_order_constraints": n_orbit_order_constraints,
        }

        return model, x, info

    def _add_atom_balance_constraints(
        self,
        model: Any,
        x: Mapping[Tuple[str, str], Any],
        problem: Problem,
        domains: Mapping[str, Sequence[str]],
        counts: Mapping[str, Mapping[str, int]],
        elements: Sequence[str],
        *,
        pulp: Any,
    ) -> int:
        added = 0
        for rxn_idx, rxn in enumerate(problem.network):
            for element in elements:
                lhs = []
                rhs = []

                for term in rxn.lhs:
                    entity_label = str(term.entity_label)
                    for cid in domains.get(entity_label, []):
                        coeff = int(term.coeff) * int(
                            counts.get(cid, {}).get(element, 0)
                        )
                        if coeff:
                            lhs.append(coeff * x[(entity_label, cid)])

                for term in rxn.rhs:
                    entity_label = str(term.entity_label)
                    for cid in domains.get(entity_label, []):
                        coeff = int(term.coeff) * int(
                            counts.get(cid, {}).get(element, 0)
                        )
                        if coeff:
                            rhs.append(coeff * x[(entity_label, cid)])

                if not lhs and not rhs:
                    continue

                model += (
                    pulp.lpSum(lhs) == pulp.lpSum(rhs),
                    self._var_name("atom", str(rxn_idx), element),
                )
                added += 1

        return added

    def _entity_label_mass_expressions(
        self,
        x: Mapping[Tuple[str, str], Any],
        domains: Mapping[str, Sequence[str]],
        candidate_mass: Mapping[str, Optional[int]],
        *,
        pulp: Any,
    ) -> Dict[str, Optional[Any]]:
        out: Dict[str, Optional[Any]] = {}

        for entity_label, values in domains.items():
            terms = []
            ok = True

            for cid in values:
                scid = str(cid)
                mass = candidate_mass.get(scid)

                if mass is None:
                    ok = False
                    break

                terms.append(int(mass) * x[(str(entity_label), scid)])

            out[str(entity_label)] = pulp.lpSum(terms) if ok else None

        return out

    def _add_mass_balance_constraints(
        self,
        model: Any,
        mass_expr: Mapping[str, Optional[Any]],
        problem: Problem,
        *,
        pulp: Any,
    ) -> int:
        added = 0

        for rxn_idx, rxn in enumerate(problem.network):
            involved = {str(t.entity_label) for t in (*rxn.lhs, *rxn.rhs)}
            if any(mass_expr.get(entity_label) is None for entity_label in involved):
                continue

            lhs = pulp.lpSum(
                int(term.coeff) * mass_expr[str(term.entity_label)] for term in rxn.lhs
            )
            rhs = pulp.lpSum(
                int(term.coeff) * mass_expr[str(term.entity_label)] for term in rxn.rhs
            )

            model += (
                lhs == rhs,
                self._var_name("mass_balance", str(rxn_idx)),
            )
            added += 1

        return added

    def _add_orbit_order_constraints(
        self,
        model: Any,
        x: Mapping[Tuple[str, str], Any],
        problem: Problem,
        domains: Mapping[str, Sequence[str]],
        *,
        pulp: Any,
    ) -> int:
        orbits = self._safe_symmetry_orbits(problem)
        if not orbits:
            return 0

        added = 0

        for orbit_idx, raw_orbit in enumerate(orbits):
            orbit = tuple(sorted(str(entity_label) for entity_label in raw_orbit))
            if len(orbit) < 2:
                continue

            # Safe version: only use orbit-order when current domains are equal.
            domain_sets = [set(domains.get(entity_label, ())) for entity_label in orbit]
            if not domain_sets or any(ds != domain_sets[0] for ds in domain_sets):
                continue

            ordered_candidates = sorted(domain_sets[0])
            rank = {cid: idx for idx, cid in enumerate(ordered_candidates)}

            for i in range(len(orbit) - 1):
                left = orbit[i]
                right = orbit[i + 1]

                left_score = pulp.lpSum(
                    rank[cid] * x[(left, cid)]
                    for cid in ordered_candidates
                    if (left, cid) in x
                )
                right_score = pulp.lpSum(
                    rank[cid] * x[(right, cid)]
                    for cid in ordered_candidates
                    if (right, cid) in x
                )

                model += (
                    left_score + 1 <= right_score,
                    self._var_name("orbit_order", str(orbit_idx), left, right),
                )
                added += 1

        return added

    def _add_nogood_cut(
        self,
        model: Any,
        x: Mapping[Tuple[str, str], Any],
        assignment: Mapping[str, str],
        *,
        cut_idx: int,
        pulp: Any,
    ) -> None:
        terms = [
            x[(str(entity_label), str(cid))]
            for entity_label, cid in assignment.items()
            if (str(entity_label), str(cid)) in x
        ]

        if not terms:
            return

        model += (
            pulp.lpSum(terms) <= len(terms) - 1,
            self._var_name("nogood", str(cut_idx)),
        )

    def _add_reaction_nogood_cut(
        self,
        model: Any,
        x: Mapping[Tuple[str, str], Any],
        assignment: Mapping[str, str],
        *,
        reaction: Reaction,
        cut_idx: int,
        pulp: Any,
    ) -> bool:
        """Exclude every full assignment containing one failed reaction tuple."""
        assignment_str = {str(entity_label): str(cid) for entity_label, cid in assignment.items()}
        entity_labels = tuple(
            sorted({str(term.entity_label) for term in (*reaction.lhs, *reaction.rhs)})
        )
        terms = []

        for entity_label in entity_labels:
            cid = assignment_str.get(entity_label)
            if cid is None:
                return False
            variable = x.get((entity_label, cid))
            if variable is None:
                return False
            terms.append(variable)

        if not terms:
            return False

        model += (
            pulp.lpSum(terms) <= len(terms) - 1,
            self._var_name("reaction_nogood", str(cut_idx)),
        )
        return True

    def _add_orbit_invariant_nogood_cut(
        self,
        model: Any,
        x: Mapping[Tuple[str, str], Any],
        assignment: Mapping[str, str],
        *,
        problem: Problem,
        cut_idx: int,
        pulp: Any,
    ) -> bool:
        """
        Add one no-good cut that removes the whole symmetry class of a full
        assignment under the declared entity label orbits.

        For a 2-entity label orbit {A, B} with assignment A=u, B=v, the cut uses
        x[A,u] + x[A,v] + x[B,u] + x[B,v]. Any orientation of the same unordered
        pair reaches the same selected count and is eliminated by one cut.
        With 9 independent 2-entity label orbits, this can eliminate up to 2^9
        orientation variants after one failed or accepted candidate.
        """
        raw_orbits = self._safe_symmetry_orbits(problem)
        if not raw_orbits:
            return False

        assignment_str = {str(k): str(v) for k, v in assignment.items()}
        terms: List[Any] = []
        target_selected = 0
        handled_entity_labels: Set[str] = set()
        used_orbit = False

        for raw_orbit in raw_orbits:
            orbit = tuple(
                L
                for L in sorted(str(entity_label) for entity_label in raw_orbit)
                if L in assignment_str
            )
            if len(orbit) < 2:
                continue

            values = sorted({assignment_str[L] for L in orbit})
            orbit_terms: List[Any] = []

            for L in orbit:
                for value in values:
                    var = x.get((L, value))
                    if var is not None:
                        orbit_terms.append(var)

            if not orbit_terms:
                continue

            terms.extend(orbit_terms)
            target_selected += len(orbit)
            handled_entity_labels.update(orbit)
            used_orbit = True

        if not used_orbit:
            return False

        for L, value in sorted(assignment_str.items()):
            if L in handled_entity_labels:
                continue
            var = x.get((L, value))
            if var is not None:
                terms.append(var)
                target_selected += 1

        if target_selected <= 0 or not terms:
            return False

        model += (
            pulp.lpSum(terms) <= target_selected - 1,
            self._var_name("orbit_nogood", str(cut_idx)),
        )
        return True

    def _symmetry_dominance_key(
        self,
        problem: Problem,
        assignment: Mapping[str, str],
    ) -> Tuple[Any, ...]:
        """
        Canonical key for SBDD-style dominance detection over full MILP assignments.

        For each declared symmetry orbit, the assigned values are sorted and
        stored as an unordered bucket. Non-orbit entity labels are stored as fixed
        entity label/value pairs. Therefore swapped assignments such as
        ``A=x, B=y`` and ``A=y, B=x`` have the same key for orbit ``{A, B}``.

        This is a full-assignment analogue of SBDD/SBDD canonical-state
        dominance. MILP gives complete integer points rather than branching
        states, so dominance is applied at the enumeration layer.
        """
        assignment_str = {str(k): str(v) for k, v in assignment.items()}
        raw_orbits = self._safe_symmetry_orbits(problem)

        orbit_parts: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = []
        handled: Set[str] = set()

        for raw_orbit in raw_orbits:
            orbit = tuple(
                sorted(
                    str(label) for label in raw_orbit if str(label) in assignment_str
                )
            )
            if len(orbit) < 2:
                continue

            values = tuple(sorted(assignment_str[L] for L in orbit))
            orbit_parts.append((orbit, values))
            handled.update(orbit)

        fixed_parts = tuple(
            sorted(
                (L, value) for L, value in assignment_str.items() if L not in handled
            )
        )

        return (
            ("orbits", tuple(sorted(orbit_parts, key=lambda item: item[0]))),
            ("fixed", fixed_parts),
        )

    def _objective_expr(
        self,
        x: Mapping[Tuple[str, str], Any],
        domains: Mapping[str, Sequence[str]],
        problem: Problem,
        *,
        pulp: Any,
    ) -> Any:
        if self.objective == "zero":
            return 0

        all_candidates = sorted({cid for values in domains.values() for cid in values})
        candidate_rank = {cid: idx + 1 for idx, cid in enumerate(all_candidates)}
        entity_label_rank = {
            str(entity_label): idx + 1 for idx, entity_label in enumerate(problem.entities)
        }

        # Deterministic but low-impact objective.
        return pulp.lpSum(
            entity_label_rank[entity_label] * candidate_rank[cid] * var
            for (entity_label, cid), var in x.items()
        )

    # Exact validation

    def _ordered_reactions_for_exact(
        self,
        problem: Problem,
        map_rxn2temp: Optional[Mapping[str, List[Any]]] = None,
    ) -> List[Reaction]:
        """
        Return reactions in a cheaper/fail-fast validation order.

        Template validation is usually the expensive exact constraint, so when a
        template arity map is available, validate reactions with fewer candidate
        templates first. Reactions with zero applicable templates come first and
        fail immediately.
        """
        rxns = list(problem.network)

        if not self.exact_reaction_ordering or map_rxn2temp is None:
            return rxns

        def key(rxn: Reaction) -> Tuple[int, int, str]:
            n_templates = len(map_rxn2temp.get(rxn.rxn_str, []))
            arity = sum(int(x) for x in rxn.arity)
            return (n_templates, arity, str(rxn.rxn_str))

        return sorted(rxns, key=key)

    def _check_full_assignment(
        self,
        problem: Problem,
        assignment: Mapping[str, str],
        *,
        trace_events: List[PruningTrace],
        trace_enabled: bool,
        depth: int,
        map_rxn2temp: Optional[Mapping[str, List[Any]]] = None,
    ) -> _ExactValidationOutcome:
        assignment_str = {str(k): str(v) for k, v in assignment.items()}

        for rxn in self._ordered_reactions_for_exact(problem, map_rxn2temp):
            present = {str(term.entity_label) for term in (*rxn.lhs, *rxn.rhs)}

            formula_mapping = {
                entity_label: problem.molecules.formulas[assignment_str[entity_label]]
                for entity_label in present
            }
            template_mapping = {label: assignment_str[label] for label in present}

            for constraint in self.validations:
                cname = str(getattr(constraint, "name", constraint.__class__.__name__))
                is_template = "temp" in cname.lower()

                # These constraints were already encoded exactly as linear constraints.
                # Keep running them when traces=True so the trace log remains complete.
                if (
                    self.skip_encoded_linear_exact_checks
                    and not trace_enabled
                    and self._is_skippable_encoded_constraint(cname)
                ):
                    continue

                kwargs: Dict[str, Any] = {}
                if trace_enabled and self._accepts_kwarg(constraint.check, "traces"):
                    kwargs["traces"] = True
                if trace_enabled and self._accepts_kwarg(constraint.check, "depth"):
                    kwargs["depth"] = depth

                if is_template:
                    if not problem.rules:
                        continue

                    if map_rxn2temp is None:
                        map_rxn2temp = rxn2temp(problem.network, problem.rules)

                    cache_key = (
                        cname,
                        str(rxn.rxn_str),
                        tuple(sorted(template_mapping.items())),
                    )

                    if (
                        self.cache_exact_checks
                        and cache_key in self._template_check_cache
                    ):
                        ok = self._template_check_cache[cache_key]

                        if trace_enabled:
                            trace_events.append(
                                PruningTrace.exact(
                                    event=(
                                        "template_validation_cached_passed"
                                        if ok
                                        else "template_validation_cached_failed"
                                    ),
                                    reaction=rxn,
                                    constraint=cname,
                                    assignment=template_mapping,
                                    result=ok,
                                    depth=depth,
                                    reason=(
                                        None
                                        if ok
                                        else "cached template validation failure"
                                    ),
                                )
                            )
                    else:
                        ok = constraint.check(
                            rxn,
                            template_mapping,
                            rxn2temp=map_rxn2temp,
                            **kwargs,
                        )

                        self._collect_last_traces(
                            constraint,
                            trace_events,
                            trace_enabled,
                        )

                        if self.cache_exact_checks:
                            self._template_check_cache[cache_key] = bool(ok)

                else:
                    ok = constraint.check(
                        rxn,
                        formula_mapping,
                        **kwargs,
                    )

                    self._collect_last_traces(
                        constraint,
                        trace_events,
                        trace_enabled,
                    )

                if not ok:
                    return _ExactValidationOutcome(
                        valid=False,
                        failed_reaction=rxn,
                    )

        return _ExactValidationOutcome(valid=True)

    # Solve/extract helpers

    def _solve_model(self, model: Any) -> str:
        pulp = self._require_pulp()

        if self.pulp_solver is not None:
            solver = self.pulp_solver
        else:
            kwargs: Dict[str, Any] = {"msg": self.mip_msg}
            if self.time_limit is not None:
                kwargs["timeLimit"] = float(self.time_limit)
            if self.gap_rel is not None:
                kwargs["gapRel"] = float(self.gap_rel)
            solver = pulp.PULP_CBC_CMD(**kwargs)

        status = model.solve(solver)
        return str(pulp.LpStatus.get(status, status))

    @staticmethod
    def _extract_assignment(
        x: Mapping[Tuple[str, str], Any],
        domains: Mapping[str, Sequence[str]],
    ) -> Optional[Dict[str, str]]:
        assignment: Dict[str, str] = {}

        for entity_label, values in domains.items():
            chosen = [
                str(cid)
                for cid in values
                if (str(entity_label), str(cid)) in x
                and x[(str(entity_label), str(cid))].value() is not None
                and float(x[(str(entity_label), str(cid))].value()) > 0.5
            ]

            if len(chosen) != 1:
                return None

            assignment[str(entity_label)] = chosen[0]

        return assignment

    # Data helpers

    def _candidate_element_counts(
        self,
        problem: Problem,
        domains: Mapping[str, Sequence[str]],
    ) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}

        for cid in sorted({str(c) for values in domains.values() for c in values}):
            if cid not in problem.molecules.formulas:
                continue
            out[cid] = {
                str(element): int(count)
                for element, count in element_counts(
                    problem.molecules.formulas[cid]
                ).items()
                if int(count) != 0
            }

        return out

    def _should_encode_atom_balance(self) -> bool:
        if self.encode_atom_balance is not None:
            return bool(self.encode_atom_balance)

        for constraint in self.validations:
            name = str(
                getattr(constraint, "name", constraint.__class__.__name__)
            ).lower()
            if "atom" in name and "balance" in name:
                return True

        return False

    def _should_encode_mass_balance(self) -> bool:
        if self.encode_mass_balance is not None:
            return bool(self.encode_mass_balance)

        # Redundant when atom balance is encoded exactly.
        return bool(self.mass and not self._should_encode_atom_balance())

    def _is_skippable_encoded_constraint(self, constraint_name: str) -> bool:
        name = str(constraint_name).lower()

        if self._should_encode_atom_balance() and "atom" in name and "balance" in name:
            return True

        return False

    def _safe_symmetry_orbits(
        self,
        problem: Problem,
    ) -> Tuple[frozenset[str], ...]:
        """Return only independently swappable symmetry blocks.

        ``ProblemAnalysis.symmetry_orbits`` contains full automorphism-group orbits.
        Members of such an orbit can require simultaneous movement in another
        orbit, which is insufficient for per-orbit lex leaders and no-good
        cuts. Rechecking pure transpositions keeps the MILP symmetry reductions
        solution-preserving.
        """
        raw_orbits = tuple(
            tuple(sorted(str(entity_label) for entity_label in orbit))
            for orbit in (
                self.last_analysis.symmetry_orbits
                if self.last_analysis is not None
                else tuple()
            )
            if len(orbit) >= 2
        )
        if not raw_orbits:
            return tuple()

        reaction_strings = tuple(
            str(getattr(reaction, "rxn_str", reaction)) for reaction in problem.network
        )
        key = (reaction_strings, raw_orbits)
        cached = self._safe_orbit_cache.get(key)
        if cached is not None:
            return cached

        safe = independent_symmetry_blocks(
            reaction_strings,
            raw_orbits,
        )
        self._safe_orbit_cache[key] = safe
        return safe

    # Trace compatibility helpers

    @staticmethod
    def _accepts_kwarg(fn: Any, name: str) -> bool:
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
        if isinstance(result, tuple) and len(result) == 2:
            domains, traces = result
            if trace_enabled and traces:
                trace_events.extend(list(traces))
            return domains

        return result

    # Misc

    @staticmethod
    def _require_pulp() -> Any:
        try:
            import pulp
        except ImportError as exc:
            raise ImportError(
                "MILPSolver requires PuLP. Install it with: pip install 'syndoku[milp]'"
            ) from exc
        return pulp

    @staticmethod
    def _var_name(*parts: str) -> str:
        raw = "__".join(str(part) for part in parts)
        text = re.sub(r"[^0-9A-Za-z_]+", "_", raw)
        text = re.sub(r"_+", "_", text).strip("_")

        if not text:
            text = "v"

        digest = hashlib.blake2b(
            raw.encode("utf-8"),
            digest_size=5,
        ).hexdigest()

        return f"{text}_{digest}"
