from __future__ import annotations

import logging
from inspect import Parameter, signature
from time import perf_counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
from collections import Counter, defaultdict

from .solver import SolveResult
from ..Domain.domain import Domain
from ..Domain.domain_pruner import DomainPruner
from ..Opt.letter_selector import LetterSelector
from ..Opt.problem import Problem
from ..Chem.reaction import Reaction, ReactionTerm
from ..TempConstraint.applicability import (
    TemplateExecutionCache,
    TemplateUseIndex,
    rxn2temp,
)
from ..TempConstraint.backend import (
    CompositeReactionBackend,
    ReactionBackend,
    SynReactorBackend,
)
from ..Constraint.base import Constraint
from ..Domain.tuple_constraint import TupleConstraint
from ..Symmetry import SymmetryBreaking
from ..PartialOrder.partial_order_pruner import PartialOrderPruner
from ..Utils.trace import PruningTrace
from ..Utils.log_helpers import log_pruning_traces


logger = logging.getLogger("syndoku.backtrack")


class BacktrackSolver:
    """
    Constraint-solving backtracker with optional range-based pruning.

    - ``solve()`` first asks :class:`Problem` to split into disjoint components.
    - If multiple components exist, ``solve()`` runs a component-level DFS that
      maintains an ``available_pool`` to preserve global all-different across
      components.
    - Each component is solved by :meth:`_solve_single`.

    Domain pruning behavior
    -----------------------

    Initial pruning is always global.

    Recursive pruning can be either:

    - frontier-based, when ``use_frontier_pruning=True``
    - global at every recursive branch, when ``use_frontier_pruning=False``

    In frontier mode, after assigning a letter ``L``, only reactions touched by
    ``L`` and other newly changed letters are reconsidered by
    :class:`DomainPruner`.
    """

    def __init__(
        self,
        *,
        constraints: Sequence[Constraint],
        use_range_pruning: bool = True,
        use_io_selector_bonus: Optional[bool] = None,
        use_mass_pruning: bool = True,
        mass_decimals: int = 5,
        composition_poset_pruning: Optional[bool] = None,
        io_pruning: bool = True,
        split_merge_pruning: bool = True,
        exhaustive_formula_pruning: bool = False,
        max_formula_sums: int = 200_000,
        use_frontier_pruning: bool = True,
        use_symmetry_no_good: bool = True,
        use_symmetry_dominance: bool = True,
        use_symmetry_lex_leader: bool = True,
        use_poset_pruning: bool = True,
        max_iters: int = 3,
        decompose_disjoint: bool = True,
        decompose_order: str = "small_first",
        decompose_cache: bool = True,
        allow_unknown: bool = False,
        rule_backend: Optional[ReactionBackend] = None,
        use_template_propagation: bool = False,
        unknown_token: Optional[str] = None,
        allow_generated: bool = False,
        allow_rule_gaps: bool = False,
        stop_when_frontier_exhausted: bool = True,
        rule_relaxed: bool = True,
        invert_template: bool = True,
        map_backwards: bool = False,
        allow_output_permutations: bool = True,
        max_generated_tuples_per_application: int = 200,
        template_explicit_h: Optional[bool] = None,
        template_implicit_temp: Optional[bool] = None,
    ) -> None:
        """
        Initialize the backtracking solver.

        :param constraints: Constraint objects used for exact validation.
        :type constraints: Sequence[Constraint]
        :param use_range_pruning: Whether to use simple C/H range checks.
        :type use_range_pruning: bool
        :param use_io_selector_bonus: Whether conservation-law IO groups break
            MRV ties. If ``None``, the bonus is enabled independently of
            ``io_pruning``.
        :type use_io_selector_bonus: Optional[bool]
        :param use_mass_pruning: Whether to enable mass propagation in
            :class:`DomainPruner`.
        :type use_mass_pruning: bool
        :param mass_decimals: Decimal precision used for mass scaling.
        :type mass_decimals: int
        :param composition_poset_pruning: Enable the paper's componentwise
            composition-subset DAG pruning. If ``None``, enable it when an
            ``AtomBalance`` constraint is present.
        :type composition_poset_pruning: Optional[bool]
        :param io_pruning: Whether to enable isomer & oligomer pruning.
        :type io_pruning: bool
        :param split_merge_pruning: Whether to enable split/merge pruning.
        :type split_merge_pruning: bool
        :param exhaustive_formula_pruning: Whether to enable exhaustive formula
            balance pruning.
        :type exhaustive_formula_pruning: bool
        :param max_formula_sums: Maximum side-sum states for exhaustive formula
            pruning.
        :type max_formula_sums: int
        :param use_frontier_pruning: Whether recursive domain pruning should use
            affected-letter frontier propagation.
        :type use_frontier_pruning: bool
        :param use_symmetry_no_good: Enable SBDS.
        :type use_symmetry_no_good: bool
        :param use_symmetry_dominance: Enable SBDD.
        :type use_symmetry_dominance: bool
        :param use_symmetry_lex_leader: Enable orbit-order / lex-leader pruning.
        :type use_symmetry_lex_leader: bool
        :param use_poset_pruning: Enable partial-order pruning.
        :type use_poset_pruning: bool
        :param poset_max_iters: Maximum partial-order pruning iterations.
        :type poset_max_iters: int
        :param decompose_disjoint: Whether to split disconnected components.
        :type decompose_disjoint: bool
        :param decompose_order: Component order, ``"small_first"`` or
            ``"large_first"``.
        :type decompose_order: str
        :param decompose_cache: Whether to cache component results.
        :type decompose_cache: bool
        :param allow_unknown: Enable unknown-mode search. When ``False``, the
            original full-assignment search path is preserved.
        :type allow_unknown: bool
        :param rule_backend: Backend used to execute reaction templates during
            complete-side rule propagation. Required when unknown mode is used
            with a non-empty template pool.
        :type rule_backend: Optional[ReactionBackend]
        :param use_template_propagation: Whether normal closed-domain solving
            should execute a fully assigned reaction LHS immediately and
            intersect generated products with RHS domains. This is independent
            of unknown-mode generation.
        :type use_template_propagation: bool
        :param unknown_token: Token used for unresolved species. Defaults to
            ``problem.unknown_token`` or ``"__UNKNOWN__"``.
        :type unknown_token: Optional[str]
        :param allow_generated: Whether rule-generated molecules may be added
            to domains.
        :type allow_generated: bool
        :param allow_rule_gaps: Whether unsupported complete-side rule
            applications are treated as explainable gaps instead of immediate
            contradictions.
        :type allow_rule_gaps: bool
        :param stop_when_frontier_exhausted: Whether to accept a partial
            assignment once no non-unknown frontier values remain.
        :type stop_when_frontier_exhausted: bool
        :param rule_relaxed: Whether template arity matching is relaxed.
        :type rule_relaxed: bool
        :param invert_template: Whether templates may be executed in reverse
            when arity-compatible.
        :type invert_template: bool
        :param map_backwards: Whether explicit inverse template uses are allowed
            from reaction RHS to LHS.
        :type map_backwards: bool
        :param allow_output_permutations: Whether multi-output rule results are
            stored with output permutations.
        :type allow_output_permutations: bool
        :param max_generated_tuples_per_application: Maximum generated tuples
            kept for one complete-side rule application.
        :type max_generated_tuples_per_application: int
        :param template_explicit_h: Optional SynReactor explicit-H override for
            exact template validation.
        :type template_explicit_h: Optional[bool]
        :param template_implicit_temp: Optional SynReactor implicit-template
            override for exact template validation.
        :type template_implicit_temp: Optional[bool]
        """
        self.constraints: Tuple[Constraint, ...] = tuple(constraints)

        self.use_range_pruning: bool = bool(use_range_pruning)

        self.use_mass_pruning: bool = bool(use_mass_pruning)
        self.mass_decimals: int = int(mass_decimals)
        self.composition_poset_pruning: bool = (
            any(getattr(c, "name", "") == "AtomBalance" for c in self.constraints)
            if composition_poset_pruning is None
            else bool(composition_poset_pruning)
        )

        self.io_pruning: bool = bool(io_pruning)
        self.use_io_selector_bonus: bool = (
            True
            if use_io_selector_bonus is None
            else bool(use_io_selector_bonus)
        )
        self.split_merge_pruning: bool = bool(split_merge_pruning)
        self.exhaustive_formula_pruning: bool = bool(exhaustive_formula_pruning)
        self.max_formula_sums: int = int(max_formula_sums)
        self.use_frontier_pruning: bool = bool(use_frontier_pruning)

        self.use_symmetry_no_good: bool = bool(use_symmetry_no_good)
        self.use_symmetry_dominance: bool = bool(use_symmetry_dominance)
        self.use_symmetry_lex_leader: bool = bool(use_symmetry_lex_leader)
        self.symmetry: Optional[SymmetryBreaking] = None

        self.use_poset_pruning: bool = bool(use_poset_pruning)
        self.max_iters: int = int(max_iters)

        self.decompose_disjoint: bool = bool(decompose_disjoint)
        self.decompose_order: str = str(decompose_order)
        self.decompose_cache: bool = bool(decompose_cache)

        # Unknown mode is disabled by default.  When disabled, the
        # full-assignment solver path below is intentionally unchanged.
        self.allow_unknown: bool = bool(allow_unknown)
        self.rule_backend: Optional[ReactionBackend] = rule_backend
        self.use_template_propagation: bool = bool(use_template_propagation)
        self.unknown_token: Optional[str] = unknown_token
        self.allow_generated: bool = bool(allow_generated)
        self.allow_rule_gaps: bool = bool(allow_rule_gaps)
        self.stop_when_frontier_exhausted: bool = bool(stop_when_frontier_exhausted)
        self.rule_relaxed: bool = bool(rule_relaxed)
        self.invert_template: bool = bool(invert_template)
        self.map_backwards: bool = bool(map_backwards)
        self.allow_output_permutations: bool = bool(allow_output_permutations)
        self.max_generated_tuples_per_application: int = int(
            max_generated_tuples_per_application
        )
        self.template_explicit_h: Optional[bool] = template_explicit_h
        self.template_implicit_temp: Optional[bool] = template_implicit_temp

        if self.template_explicit_h and self.template_implicit_temp:
            raise ValueError(
                "template_explicit_h and template_implicit_temp cannot both " "be True."
            )

        self.last_traces: List[PruningTrace] = []

        # Consider constraints with names that suggest unary behaviour.
        self.unary_cons: List[Constraint] = [
            c
            for c in self.constraints
            if any(tag in getattr(c, "name", "").lower() for tag in ("required", "chx"))
        ]
        self.global_cons: List[Constraint] = [
            c for c in self.constraints if c not in self.unary_cons
        ]

    def _template_propagation_backend(self) -> ReactionBackend:
        """Return a backend consistent with exact template-validation options."""
        if self.rule_backend is not None:
            return self.rule_backend

        explicit_h = self.template_explicit_h
        implicit_temp = self.template_implicit_temp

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

        If the problem is disconnected, split it into independent components
        first, then solve components while preserving global all-different across
        the shared candidate pool.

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
        start = perf_counter()
        trace_enabled = bool(traces)
        all_traces: List[PruningTrace] = []
        self.last_traces = []

        if self.allow_unknown:
            # Generated values and reusable unknown tokens are component-global
            # phenomena.  Keep the original decomposition behaviour untouched
            # for full-assignment mode, but solve partial-unknown instances as
            # one connected search state.
            logger.info("Unknown mode: solving without disjoint decomposition")
            return self._solve_single(
                problem,
                stop_at_first=stop_at_first,
                log_tag="",
                traces=trace_enabled,
            )

        if not self.decompose_disjoint:
            return self._solve_single(
                problem,
                stop_at_first=stop_at_first,
                log_tag="",
                traces=trace_enabled,
            )

        subs = tuple(
            problem.split_disjoint(
                rebuild_mass_poset=self.use_poset_pruning,
            )
        )

        if len(subs) <= 1:
            return self._solve_single(
                problem,
                stop_at_first=stop_at_first,
                log_tag="",
                traces=trace_enabled,
            )

        subs_list = list(subs)

        if self.decompose_order == "large_first":
            subs_list.sort(
                key=lambda p: (
                    -len(p.letters),
                    -len(p.reactions),
                    tuple(p.letters),
                )
            )
        else:
            subs_list.sort(
                key=lambda p: (
                    len(p.letters),
                    len(p.reactions),
                    tuple(p.letters),
                )
            )

        logger.info(
            "Disjoint decomposition: %d component(s) | order=%s | sizes=%s",
            len(subs_list),
            self.decompose_order,
            [(len(p.letters), len(p.reactions)) for p in subs_list],
        )

        all_pool: Set[str] = set(problem.fpool.keys())
        solutions: List[Dict[str, str]] = []
        max_assigned_species = 0

        logger.info(
            "[decomp] Assignment progress: 0/%d species assigned",
            len(problem.letters),
        )

        cache: Dict[
            Tuple[Tuple[str, ...], frozenset],
            List[Dict[str, str]],
        ] = {}

        def restrict_pool(p: Problem, allowed: Iterable[str]) -> Problem:
            """
            Restrict a component problem to an allowed candidate pool.

            :param p: Component problem.
            :type p: Problem
            :param allowed: Allowed candidate keys.
            :type allowed: Iterable[str]
            :return: Restricted problem.
            :rtype: Problem
            """
            if hasattr(p, "with_fpool_keys"):
                return p.with_fpool_keys(allowed)  # type: ignore[attr-defined]

            allowed_set = set(allowed)
            sub_fpool = {
                key: value for key, value in p.fpool.items() if key in allowed_set
            }

            return Problem(
                letters=p.letters,
                reactions=p.reactions,
                fpool=sub_fpool,
                spool=p.spool,
                tpool=p.tpool,
                symmetry_orbits=p.symmetry_orbits,
                mass_poset=p.mass_poset,
                allow_unknown=p.allow_unknown,
                unknown_token=p.unknown_token,
                infer_missing_species=p.infer_missing_species,
            )

        def solve_component(
            comp: Problem,
            available: Set[str],
            idx: int,
        ) -> List[Dict[str, str]]:
            """
            Solve one decomposed component under a restricted pool.

            :param comp: Component problem.
            :type comp: Problem
            :param available: Available global candidate keys.
            :type available: Set[str]
            :param idx: Component index.
            :type idx: int
            :return: Component solutions.
            :rtype: List[Dict[str, str]]
            """
            if len(available) < len(comp.letters):
                logger.debug(
                    "[decomp] comp=%d infeasible: |avail|=%d < |letters|=%d",
                    idx,
                    len(available),
                    len(comp.letters),
                )
                return []

            key = (tuple(comp.letters), frozenset(available))

            if self.decompose_cache and key in cache:
                sols = cache[key]
                logger.debug(
                    "[decomp] cache hit comp=%d |L|=%d |avail|=%d -> %d sols",
                    idx,
                    len(comp.letters),
                    len(available),
                    len(sols),
                )
                return sols

            comp2 = restrict_pool(comp, available)

            logger.info(
                "[decomp] solve comp=%d/%d |L|=%d |R|=%d |avail|=%d",
                idx + 1,
                len(subs_list),
                len(comp2.letters),
                len(comp2.reactions),
                len(available),
            )

            res = self._solve_single(
                comp2,
                stop_at_first=False,
                log_tag=f"[comp{idx}] ",
                traces=trace_enabled,
            )
            sols = list(res.solutions)

            if trace_enabled:
                all_traces.extend(self.last_traces)

            logger.info(
                "[decomp] done comp=%d |sols|=%d under avail=%d",
                idx,
                len(sols),
                len(available),
            )

            if self.decompose_cache:
                cache[key] = sols

            return sols

        def dfs(
            i: int,
            available: Set[str],
            partial: Dict[str, str],
        ) -> bool:
            """
            Component-level DFS.

            :param i: Current component index.
            :type i: int
            :param available: Available candidate keys.
            :type available: Set[str]
            :param partial: Partial combined solution.
            :type partial: Dict[str, str]
            :return: Whether search should stop early.
            :rtype: bool
            """
            nonlocal max_assigned_species

            assigned_species = len(partial)
            if assigned_species > max_assigned_species:
                max_assigned_species = assigned_species
                logger.info(
                    "[decomp] Assignment progress: %d/%d species assigned",
                    max_assigned_species,
                    len(problem.letters),
                )

            if i == len(subs_list):
                solutions.append(dict(partial))
                logger.info("[decomp] FULL solution #%d", len(solutions))
                return stop_at_first

            comp = subs_list[i]
            comp_sols = solve_component(comp, available, i)

            if not comp_sols:
                logger.debug("[decomp] comp=%d has 0 sols under current pool", i)
                return False

            for sidx, sol in enumerate(comp_sols):
                used = set(sol.values())

                if len(used) != len(sol):
                    continue

                if not used.issubset(available):
                    continue

                logger.debug(
                    "[decomp] comp=%d try sol %d/%d |used|=%d",
                    i,
                    sidx + 1,
                    len(comp_sols),
                    len(used),
                )

                partial.update(sol)

                stop = dfs(i + 1, available - used, partial)
                if stop:
                    return True

                for key in sol.keys():
                    partial.pop(key, None)

            return False

        dfs(0, all_pool, {})
        elapsed = perf_counter() - start

        logger.info(
            "Finished BacktrackSolver decomposed: %d solution(s) in %.3f s",
            len(solutions),
            elapsed,
        )

        info = {
            "solution_count": len(solutions),
            "decomposed": True,
            "n_components": len(subs_list),
            "component_sizes": [len(p.letters) for p in subs_list],
            "component_rxn_counts": [len(p.reactions) for p in subs_list],
            "frontier_pruning": self.use_frontier_pruning,
            "max_assigned_species": max_assigned_species,
        }

        if trace_enabled:
            self.last_traces = all_traces
            info["trace_count"] = len(self.last_traces)
            log_pruning_traces(
                logger,
                self.last_traces,
                title="BacktrackSolver decomposed last_traces",
            )

        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="backtrack",
            info=info,
        )

    # ------------------------------------------------------------------
    # Single-component solve
    # ------------------------------------------------------------------

    def _solve_single(
        self,
        problem: Problem,
        stop_at_first: bool = False,
        *,
        log_tag: str = "",
        traces: bool = False,
    ) -> SolveResult:
        """
        Solve one connected component.

        :param problem: Component problem.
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
            "constraint_checks": Counter(),  # AtomBalance, DBEIdentity, TemplateValidation, ...
            "constraint_failures": Counter(),
            # Failure / pruning reasons
            "forward_check_failures": 0,
            "domain_wipeouts": 0,
            "range_prune_failures": 0,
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
        logger.info("%sStarting BacktrackSolver single", log_tag)

        trace_enabled = bool(traces)
        trace_events: List[PruningTrace] = []
        self.last_traces = []

        self.symmetry = None

        pool_names: List[str] = list(problem.fpool.keys())
        letters: List[str] = list(problem.letters)

        domains: Dict[str, List[str]] = problem.domain().as_dict()

        unknown_mode = bool(self.allow_unknown)
        unknown_token = str(
            self.unknown_token or getattr(problem, "unknown_token", "__UNKNOWN__")
        )
        pool_set: Set[str] = set(problem.fpool.keys())

        if unknown_mode:
            if problem.tpool and self.rule_backend is None:
                raise ValueError(
                    "unknown mode with templates requires "
                    "rule_backend=SynReactorBackend(...) or another "
                    "ReactionBackend implementation."
                )

            for letter in letters:
                if unknown_token not in domains.get(letter, []):
                    domains.setdefault(letter, []).append(unknown_token)

        pruner = DomainPruner(
            io_pruning=self.io_pruning,
            split_merge_pruning=self.split_merge_pruning,
            exhaustive_formula_pruning=self.exhaustive_formula_pruning,
            max_formula_sums=self.max_formula_sums,
            mass_pruning=self.use_mass_pruning,
            mass_decimals=self.mass_decimals,
            composition_poset_pruning=self.composition_poset_pruning,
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

        poset_pruner: Optional[PartialOrderPruner] = None

        if self.use_poset_pruning and getattr(problem, "mass_poset", None) is not None:
            poset_pruner = PartialOrderPruner(
                problem.mass_poset,
                mass_decimals=self.mass_decimals,
            )
            result = self._call_traced_method(
                poset_pruner,
                "iterative_prune",
                trace_events,
                trace_enabled,
                0,
                problem,
                domains=domains,
                assigned=None,
                max_iters=self.max_iters,
            )
            domains = self._unpack_prune_result(
                result,
                trace_events,
                trace_enabled,
            )

            logger.info(
                "%sInitial domain sizes after poset pruning: %s",
                log_tag,
                {letter: len(domains[letter]) for letter in letters},
            )

        # Unary prefilter.
        for letter in letters:
            before = {letter: domains[letter][:]}
            new_domains: List[str] = []

            for cand in domains[letter]:
                if unknown_mode and (
                    cand == unknown_token or cand not in problem.fpool
                ):
                    new_domains.append(cand)
                    continue

                formula = problem.fpool[cand]
                ok = True

                test_rxn = Reaction(
                    rxn_str=f"{letter}>>",
                    lhs=(ReactionTerm(1, letter),),
                    rhs=(),
                )

                for uc in self.unary_cons:
                    kwargs: Dict[str, Any] = {}

                    if trace_enabled and self._accepts_kwarg(uc.check, "traces"):
                        kwargs["traces"] = True

                    if trace_enabled and self._accepts_kwarg(uc.check, "depth"):
                        kwargs["depth"] = 0

                    if not uc.check(test_rxn, {letter: formula}, **kwargs):
                        ok = False

                    self._collect_last_traces(uc, trace_events, trace_enabled)

                    if not ok:
                        break

                if ok:
                    new_domains.append(cand)

            domains[letter] = new_domains

            if trace_enabled:
                after = {letter: domains[letter][:]}
                if len(after[letter]) != len(before[letter]):
                    trace_events.append(
                        PruningTrace.domain(
                            event="unary_prefilter",
                            reaction=None,
                            before=before,
                            after=after,
                            depth=0,
                            reason="unary constraint prefilter",
                        )
                    )

            if not domains[letter]:
                elapsed = perf_counter() - start
                self.last_traces = trace_events

                info = {"reason": f"empty domain {letter}"}

                if trace_enabled:
                    info["trace_count"] = len(trace_events)
                    info["frontier_pruning"] = self.use_frontier_pruning
                    log_pruning_traces(
                        logger,
                        self.last_traces,
                        title=f"{log_tag}BacktrackSolver single last_traces before early stop",
                    )

                return SolveResult(
                    [],
                    elapsed,
                    backend="backtrack",
                    info=info,
                )

        symmetry_enabled = (
            self.use_symmetry_no_good
            or self.use_symmetry_dominance
            or self.use_symmetry_lex_leader
        )

        if symmetry_enabled:
            maybe_orbits = getattr(problem, "symmetry_orbits", None)

            if maybe_orbits:
                value_keys: Dict[str, Tuple] = {}
                for candidate_id, formula in problem.fpool.items():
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
                    maybe_orbits,
                    domains_at_init=domains,
                    value_key=value_key,
                    enforce_orbit_order=self.use_symmetry_lex_leader,
                    sbds_enabled=self.use_symmetry_no_good,
                    sbdd_enabled=self.use_symmetry_dominance,
                    require_equal_init_domains=True,
                )

                logger.info(
                    "%sSymmetry enabled with %d orbit(s) | SBDS=%s SBDD=%s LEX=%s",
                    log_tag,
                    len(maybe_orbits),
                    self.use_symmetry_no_good,
                    self.use_symmetry_dominance,
                    self.use_symmetry_lex_leader,
                )

        pool_C = {name: problem.fpool[name].count("C") for name in pool_names}
        pool_H = {name: problem.fpool[name].count("H") for name in pool_names}

        expanded_rxs = [
            (rxn.lhs_expanded, rxn.rhs_expanded, rxn) for rxn in problem.reactions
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

        def min_max_sum_C(letter_list: Sequence[str]) -> Optional[Tuple[int, int]]:
            mn = mx = 0

            for letter in letter_list:
                if letter in assigned:
                    value = assigned[letter]
                    if value not in pool_C:
                        return None
                    c_count = pool_C[value]
                    mn += c_count
                    mx += c_count
                else:
                    vals = [pool_C[name] for name in domains[letter] if name in pool_C]
                    if not vals or (unknown_mode and len(vals) != len(domains[letter])):
                        return None
                    mn += min(vals)
                    mx += max(vals)

            return mn, mx

        def min_max_sum_H(letter_list: Sequence[str]) -> Optional[Tuple[int, int]]:
            mn = mx = 0

            for letter in letter_list:
                if letter in assigned:
                    value = assigned[letter]
                    if value not in pool_H:
                        return None
                    h_count = pool_H[value]
                    mn += h_count
                    mx += h_count
                else:
                    vals = [pool_H[name] for name in domains[letter] if name in pool_H]
                    if not vals or (unknown_mode and len(vals) != len(domains[letter])):
                        return None
                    mn += min(vals)
                    mx += max(vals)

            return mn, mx

        def partial_ranges(
            lhs_letters: List[str],
            rhs_letters: List[str],
        ) -> bool:
            c_l = min_max_sum_C(lhs_letters)
            c_r = min_max_sum_C(rhs_letters)

            # Unknown/generated molecules have no formula in ``problem.fpool``.
            # In unknown mode, keep this check conservative.
            if c_l is None or c_r is None:
                return True

            minCl, maxCl = c_l
            minCr, maxCr = c_r

            if maxCl < minCr or maxCr < minCl:
                return False

            h_l = min_max_sum_H(lhs_letters)
            h_r = min_max_sum_H(rhs_letters)

            if h_l is None or h_r is None:
                return True

            minHl, maxHl = h_l
            minHr, maxHr = h_r

            if maxHl < minHr or maxHr < minHl:
                return False

            return True

        def select_unassigned() -> Optional[str]:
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
                use_io_bonus=self.use_io_selector_bonus,
            )

            return selector.next_letter(set(unassigned))

        def order_values(letter: str) -> List[str]:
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
            rxn2temp(problem.reactions, problem.tpool) if problem.tpool else None
        )

        def check_full_reaction(rxn: Reaction) -> bool:
            stats["full_reaction_checks"] += 1

            present = {term.letter for term in (*rxn.lhs, *rxn.rhs)}

            if unknown_mode and any(
                assigned.get(letter) == unknown_token for letter in present
            ):
                return True

            mapping = {
                letter: problem.fpool[assigned[letter]]
                for letter in present
                if assigned[letter] in problem.fpool
            }
            temp_mapping = {letter: assigned[letter] for letter in present}

            for constraint in self.global_cons:
                is_temp = "temp" in getattr(constraint, "name", "").lower()

                if is_temp:
                    if not problem.tpool:
                        continue

                    template_kwargs: Dict[str, bool] = {}
                    if self.template_explicit_h is not None:
                        template_kwargs["explicit_h"] = bool(self.template_explicit_h)
                    if self.template_implicit_temp is not None:
                        template_kwargs["implicit_temp"] = bool(
                            self.template_implicit_temp
                        )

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
            "temp" in str(getattr(c, "name", "")).lower()
            for c in self.global_cons
        )
        closed_template_propagation = bool(
            not unknown_mode
            and self.use_template_propagation
            and problem.tpool
            and has_template_constraint
        )
        template_propagation_enabled = bool(
            unknown_mode or closed_template_propagation
        )

        if template_propagation_enabled and problem.tpool:
            propagation_backend = (
                self.rule_backend
                if unknown_mode
                else self._template_propagation_backend()
            )
            if propagation_backend is None:
                raise ValueError(
                    "template propagation requires a reaction backend"
                )
            template_use_index = TemplateUseIndex(
                problem.reactions,
                problem.tpool,
                relaxed=self.rule_relaxed,
                invert_template=(self.invert_template if unknown_mode else False),
                map_backwards=(self.map_backwards if unknown_mode else False),
            )
            template_cache = TemplateExecutionCache(
                propagation_backend,
                allow_output_permutations=self.allow_output_permutations,
                # Closed-domain pruning must not truncate generated support:
                # omitting one valid output could remove the true candidate.
                max_tuples=(
                    self.max_generated_tuples_per_application
                    if unknown_mode else None
                ),
            )

        permit_rule_gaps = bool(unknown_mode and self.allow_rule_gaps)
        permit_generated_values = bool(unknown_mode and self.allow_generated)

        def side_letters(rxn: Reaction, side: str) -> Tuple[str, ...]:
            terms = rxn.lhs if side == "lhs" else rxn.rhs
            expanded: List[str] = []

            for term in terms:
                expanded.extend([str(term.letter)] * int(term.coeff))

            return tuple(expanded)

        def side_complete_known(side: Sequence[str]) -> bool:
            return all(
                letter in assigned and assigned[letter] != unknown_token
                for letter in side
            )

        def tuple_respects_repeated_letters(
            output_letters: Sequence[str],
            output_values: Sequence[str],
        ) -> bool:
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

                for rxn in problem.reactions:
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
                letter in assigned
                or not any(value != unknown_token for value in domains[letter])
                for letter in letters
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
            ``problem.fpool`` must appear in the accepted assignment.  This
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
                        if self.use_symmetry_no_good:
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
                        if self.use_symmetry_no_good:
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
                    affected_letters=(
                        affected_letters if self.use_frontier_pruning else None
                    ),
                    affected_only=self.use_frontier_pruning,
                    traces=trace_enabled,
                    depth=depth,
                )
                self._collect_pruner_stats(pruner, stats, prefix="domain")
                self._collect_last_traces(pruner, trace_events, trace_enabled)

                # Poset pruning remains global unless PartialOrderPruner also
                # gets affected-frontier support.
                if poset_pruner is not None:
                    result = self._call_traced_method(
                        poset_pruner,
                        "iterative_prune",
                        trace_events,
                        trace_enabled,
                        depth,
                        problem,
                        domains=domains,
                        assigned=assigned,
                        max_iters=self.max_iters,
                        affected_letters=(
                            affected_letters if self.use_frontier_pruning else None
                        ),
                        affected_only=self.use_frontier_pruning,
                    )
                    domains = self._unpack_prune_result(
                        result,
                        trace_events,
                        trace_enabled,
                    )

                # Orbit-order pruning after tightening.
                if self.symmetry is not None and self.use_symmetry_lex_leader:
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

                        if self.symmetry is not None and self.use_symmetry_no_good:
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

                    if self.symmetry is not None and self.use_symmetry_no_good:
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

                    else:
                        if self.use_range_pruning:
                            stats["range_prune_failures"] += 1
                            if not partial_ranges(lhs_list, rhs_list):
                                logger.debug(
                                    "%s%sRange prune failed in %s at %s = %s",
                                    log_tag,
                                    "  " * (depth - 1),
                                    rxn,
                                    letter,
                                    value,
                                )
                                ok = False

                                if trace_enabled:
                                    trace_events.append(
                                        PruningTrace(
                                            kind="domain",
                                            event="range_prune_failed",
                                            reaction=getattr(
                                                rxn,
                                                "rxn_str",
                                                str(rxn),
                                            ),
                                            letters=tuple(sorted(letters_in_rx)),
                                            depth=depth,
                                            assignment={
                                                str(k): str(v)
                                                for k, v in assigned.items()
                                            },
                                            result=False,
                                            reason=(
                                                "C/H range intervals do not overlap"
                                            ),
                                            focus_letter=letter,
                                        )
                                    )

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

                    if self.symmetry is not None and self.use_symmetry_no_good:
                        self._call_traced_method(
                            self.symmetry,
                            "post_failure",
                            trace_events,
                            trace_enabled,
                            depth,
                            assigned,
                            focus_letter=letter,
                        )

                if self.symmetry is not None and self.use_symmetry_dominance:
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

        logger.info(
            "%sFinished BacktrackSolver single: %d solution(s) in %.3f s",
            log_tag,
            len(solutions),
            elapsed,
        )

        info: Dict[str, Any] = {
            "solution_count": len(solutions),
            "frontier_pruning": self.use_frontier_pruning,
            "allow_unknown": unknown_mode,
            "template_propagation": closed_template_propagation,
            "io_selector_bonus": self.use_io_selector_bonus,
            "max_assigned_species": max_assigned_species,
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

        if poset_pruner is not None:
            info["poset_pruning"] = True
            info["poset_lt_edges"] = (
                len(problem.mass_poset.lt_edges)
                if problem.mass_poset is not None
                else 0
            )

        if trace_enabled:
            self.last_traces = trace_events
            info["trace_count"] = len(trace_events)
            log_pruning_traces(
                logger,
                self.last_traces,
                title=f"{log_tag}BacktrackSolver single last_traces",
            )

        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="backtrack",
            info=info,
        )
