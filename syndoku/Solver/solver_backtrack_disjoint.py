from __future__ import annotations

import logging
from inspect import Parameter, signature
from time import perf_counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
from collections import Counter

from .solver import SolveResult
from ..Domain.domain import Domain
from ..Domain.domain_pruner import DomainPruner
from ..Opt.letter_selector import LetterSelector
from ..Opt.problem import Problem
from ..Chem.reaction import Reaction, ReactionTerm
from ..TempConstraint.applicability import rxn2temp
from ..Constraint.base import Constraint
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
        use_frequency: bool = True,
        use_mass_pruning: bool = True,
        mass_decimals: int = 5,
        isomer_pruning: bool = True,
        oligomer_pruning: bool = True,
        split_merge_pruning: bool = True,
        exhaustive_formula_pruning: bool = False,
        max_formula_sums: int = 200_000,
        use_frontier_pruning: bool = True,
        use_symmetry_no_good: bool = True,
        use_symmetry_dominance: bool = True,
        use_symmetry_lex_leader: bool = True,
        use_poset_pruning: bool = True,
        poset_max_iters: int = 3,
        decompose_disjoint: bool = True,
        decompose_order: str = "small_first",
        decompose_cache: bool = True,
    ) -> None:
        """
        Initialize the backtracking solver.

        :param constraints: Constraint objects used for exact validation.
        :type constraints: Sequence[Constraint]
        :param use_range_pruning: Whether to use simple C/H range checks.
        :type use_range_pruning: bool
        :param use_frequency: Whether to use graph/frequency-aware letter choice.
        :type use_frequency: bool
        :param use_mass_pruning: Whether to enable mass propagation in
            :class:`DomainPruner`.
        :type use_mass_pruning: bool
        :param mass_decimals: Decimal precision used for mass scaling.
        :type mass_decimals: int
        :param isomer_pruning: Whether to enable isomer domain pruning.
        :type isomer_pruning: bool
        :param oligomer_pruning: Whether to enable oligomer domain pruning.
        :type oligomer_pruning: bool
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
        """
        self.constraints: Tuple[Constraint, ...] = tuple(constraints)

        self.use_range_pruning: bool = bool(use_range_pruning)
        self.use_frequency: bool = bool(use_frequency)

        self.use_mass_pruning: bool = bool(use_mass_pruning)
        self.mass_decimals: int = int(mass_decimals)

        self.isomer_pruning: bool = bool(isomer_pruning)
        self.oligomer_pruning: bool = bool(oligomer_pruning)
        self.split_merge_pruning: bool = bool(split_merge_pruning)
        self.exhaustive_formula_pruning: bool = bool(exhaustive_formula_pruning)
        self.max_formula_sums: int = int(max_formula_sums)
        self.use_frontier_pruning: bool = bool(use_frontier_pruning)

        self.use_symmetry_no_good: bool = bool(use_symmetry_no_good)
        self.use_symmetry_dominance: bool = bool(use_symmetry_dominance)
        self.use_symmetry_lex_leader: bool = bool(use_symmetry_lex_leader)
        self.symmetry: Optional[SymmetryBreaking] = None

        self.use_poset_pruning: bool = bool(use_poset_pruning)
        self.poset_max_iters: int = int(poset_max_iters)

        self.decompose_disjoint: bool = bool(decompose_disjoint)
        self.decompose_order: str = str(decompose_order)
        self.decompose_cache: bool = bool(decompose_cache)

        self.last_traces: List[PruningTrace] = []

        # Consider constraints with names that suggest unary behaviour.
        self.unary_cons: List[Constraint] = [
            c
            for c in self.constraints
            if any(
                tag in getattr(c, "name", "").lower()
                for tag in ("required", "chx")
            )
        ]
        self.global_cons: List[Constraint] = [
            c for c in self.constraints if c not in self.unary_cons
        ]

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

        return any(
            param.kind == Parameter.VAR_KEYWORD
            for param in params.values()
        )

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
        stats[f"{prefix}_pruning_rounds"] += int(
            pstats.get("pruning_rounds", 0)
        )
        stats[f"{prefix}_pruning_changed_rounds"] += int(
            pstats.get("changed_rounds", 0)
        )
        stats[f"{prefix}_reaction_visits"] += int(
            pstats.get("reaction_visits", 0)
        )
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
                key: value
                for key, value in p.fpool.items()
                if key in allowed_set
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
        start = perf_counter()
        logger.info("%sStarting BacktrackSolver single", log_tag)

        trace_enabled = bool(traces)
        trace_events: List[PruningTrace] = []
        self.last_traces = []

        self.symmetry = None

        stats: Dict[str, Any] = {
            # Search-tree size
            "nodes": 0,                    # number of recursive states visited
            "branches": 0,                 # number of candidate assignments tried

            # Exact validation
            "full_reaction_checks": 0,      # fully assigned reactions checked
            "full_reaction_failures": 0,
            "constraint_checks": Counter(), # AtomBalance, DBEIdentity, TemplateValidation, ...
            "constraint_failures": Counter(),
            "template_validation_calls": 0,

            # Failure / pruning reasons
            "forward_check_failures": 0,
            "domain_wipeouts": 0,
            "range_prune_failures": 0,
            "symmetry_prunes": 0,

            # Propagation cost
            "domain_pruner_calls": 0,
            "domain_pruning_rounds": 0,
            "domain_pruning_changed_rounds": 0,
            "domain_reaction_visits": 0,
        }
        
        pool_names: List[str] = list(problem.fpool.keys())

        letters: List[str] = list(problem.letters)
        domains: Dict[str, List[str]] = problem.domain().as_dict()

        pruner = DomainPruner(
            isomer_pruning=self.isomer_pruning,
            oligomer_pruning=self.oligomer_pruning,
            split_merge_pruning=self.split_merge_pruning,
            exhaustive_formula_pruning=self.exhaustive_formula_pruning,
            max_formula_sums=self.max_formula_sums,
            mass_pruning=self.use_mass_pruning,
            mass_decimals=self.mass_decimals,
        )

        # Initial pruning must be global because no frontier exists yet.
        domains = pruner.iterative_prune(
            problem,
            domains=domains,
            assigned=None,
            affected_only=False,
            traces=trace_enabled,
            depth=0,
        )
        self._collect_pruner_stats(pruner, stats, prefix="domain")
        self._collect_last_traces(pruner, trace_events, trace_enabled)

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
                max_iters=self.poset_max_iters,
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

                def value_key(cid: str) -> Tuple:
                    try:
                        return (float(problem.fpool[cid].monoisotopic_mass()), cid)
                    except Exception:
                        return (cid,)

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

        pool_C = {
            name: problem.fpool[name].count("C")
            for name in pool_names
        }
        pool_H = {
            name: problem.fpool[name].count("H")
            for name in pool_names
        }

        expanded_rxs = [
            (rxn.lhs_expanded, rxn.rhs_expanded, rxn)
            for rxn in problem.reactions
        ]

        assigned: Dict[str, str] = {}
        solutions: List[Dict[str, str]] = []
        depth = 0

        
        def min_max_sum_C(letter_list: Sequence[str]) -> Tuple[int, int]:
            mn = mx = 0

            for letter in letter_list:
                if letter in assigned:
                    c_count = pool_C[assigned[letter]]
                    mn += c_count
                    mx += c_count
                else:
                    vals = [pool_C[name] for name in domains[letter]]
                    mn += min(vals)
                    mx += max(vals)

            return mn, mx

        def min_max_sum_H(letter_list: Sequence[str]) -> Tuple[int, int]:
            mn = mx = 0

            for letter in letter_list:
                if letter in assigned:
                    h_count = pool_H[assigned[letter]]
                    mn += h_count
                    mx += h_count
                else:
                    vals = [pool_H[name] for name in domains[letter]]
                    mn += min(vals)
                    mx += max(vals)

            return mn, mx

        def partial_ranges(
            lhs_letters: List[str],
            rhs_letters: List[str],
        ) -> bool:
            minCl, maxCl = min_max_sum_C(lhs_letters)
            minCr, maxCr = min_max_sum_C(rhs_letters)

            if maxCl < minCr or maxCr < minCl:
                return False

            minHl, maxHl = min_max_sum_H(lhs_letters)
            minHr, maxHr = min_max_sum_H(rhs_letters)

            if maxHl < minHr or maxHr < minHl:
                return False

            return True

        def select_unassigned(use_frequency: bool = True) -> Optional[str]:
            unassigned = [
                letter
                for letter in letters
                if letter not in assigned
            ]

            if not unassigned:
                return None

            dom_obj = Domain(
                {
                    letter: tuple(domains[letter])
                    for letter in letters
                }
            )
            selector = LetterSelector(problem, dom_obj, use_frequency)

            return selector.next_letter(unassigned)

        def order_values(letter: str) -> List[str]:
            score = {}

            for value in domains[letter]:
                s = sum(
                    1
                    for other in letters
                    if other != letter and value in domains[other]
                )
                score[value] = s

            return sorted(domains[letter], key=lambda value: score[value])

        def call_constraint_check(
            constraint: Constraint,
            *args: Any,
            **kwargs: Any,
        ) -> bool:
            cname = str(getattr(constraint, "name", constraint.__class__.__name__))

            stats["constraint_checks"][cname] += 1

            if "temp" in cname.lower():
                stats["template_validation_calls"] += 1

            if trace_enabled and self._accepts_kwarg(constraint.check, "traces"):
                kwargs["traces"] = True

            if trace_enabled and self._accepts_kwarg(constraint.check, "depth"):
                kwargs["depth"] = depth

            result = bool(constraint.check(*args, **kwargs))

            if not result:
                stats["constraint_failures"][cname] += 1

            self._collect_last_traces(constraint, trace_events, trace_enabled)

            return result

        def check_full_reaction(rxn: Reaction) -> bool:
            stats["full_reaction_checks"] += 1

            present = {
                term.letter
                for term in (*rxn.lhs, *rxn.rhs)
            }

            mapping = {
                letter: problem.fpool[assigned[letter]]
                for letter in present
            }
            temp_mapping = {
                letter: assigned[letter]
                for letter in present
            }

            map_rxn2temp = None

            for constraint in self.global_cons:
                is_temp = "temp" in getattr(constraint, "name", "").lower()

                if is_temp:
                    if not problem.tpool:
                        continue

                    if map_rxn2temp is None:
                        map_rxn2temp = rxn2temp(problem.reactions, problem.tpool)

                    if not call_constraint_check(
                        constraint,
                        rxn,
                        temp_mapping,
                        rxn2temp=map_rxn2temp,
                    ):
                        stats["full_reaction_failures"] += 1
                        return False

                else:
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

        def recurse() -> bool:
            nonlocal domains
            nonlocal depth

            depth += 1
            stats["nodes"] += 1

            if len(assigned) == len(letters):
                logger.info(
                    "%s%sSolution found: %s",
                    log_tag,
                    "  " * (depth - 1),
                    assigned,
                )
                solutions.append(dict(assigned))
                depth -= 1
                return stop_at_first

            letter = select_unassigned(self.use_frequency)

            if letter is None:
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
                orig_domains = {
                    other: domains[other][:]
                    for other in letters
                }

                affected_letters: Set[str] = {letter}

                # All-different forward checking.
                failed = False
                before_forward = {
                    other: domains[other][:]
                    for other in letters
                }

                for other in letters:
                    if other == letter:
                        continue

                    if value in domains[other]:
                        domains[other] = [
                            x
                            for x in domains[other]
                            if x != value
                        ]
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

                    for other in letters:
                        domains[other] = orig_domains[other]

                    assigned.pop(letter, None)
                    continue

                # Symmetry pre-branch pruning.
                if self.symmetry is not None:
                    before_symmetry = {
                        other: domains[other][:]
                        for other in letters
                    }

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

                        for other in letters:
                            domains[other] = orig_domains[other]

                        assigned.pop(letter, None)
                        continue

                    affected_letters |= changed_letters_from_snapshot(
                        before_symmetry,
                        domains,
                    )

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

                        for other in letters:
                            domains[other] = orig_domains[other]

                        assigned.pop(letter, None)
                        continue

                # Domain pruning:
                # - frontier mode: only reactions touched by affected letters
                # - global mode: all reactions
                domains = pruner.iterative_prune(
                    problem,
                    domains=domains,
                    assigned=assigned,
                    max_iters=5,
                    affected_letters=(
                        affected_letters
                        if self.use_frontier_pruning
                        else None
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
                        max_iters=self.poset_max_iters,
                        affected_letters=(
                            affected_letters
                            if self.use_frontier_pruning
                            else None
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

                if any(
                    other not in assigned and not domains[other]
                    for other in letters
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

                    for other in letters:
                        domains[other] = orig_domains[other]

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

                for other in letters:
                    domains[other] = orig_domains[other]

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
            "stats": stats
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