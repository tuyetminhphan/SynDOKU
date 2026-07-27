from __future__ import annotations

import hashlib
import logging
import re
from inspect import Parameter, signature
from time import perf_counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .solver import SolveResult
from ..Chem.formula import dbe
from ..Chem.reaction import Reaction, ReactionTerm
from ..Chem.utils import element_counts
from ..Constraint.base import Constraint
from ..Domain.domain_pruner import DomainPruner
from ..Domain.mass_index import compute_candidate_masses
from ..Opt.problem import Problem
from ..PartialOrder.partial_order_pruner import PartialOrderPruner
from ..TempConstraint.applicability import rxn2temp
from ..Utils.trace import PruningTrace


logger = logging.getLogger("syndoku.milp")


class MILPSolver:
    """
    MILP/0-1 ILP solver for SynDOKU full-assignment mode.

    Enhancements over the basic version:

    - Build one MILP model per component and add no-good cuts incrementally.
    - Encode mass-poset LT/SCALE/SWAP relations directly in the MILP.
    - Optionally encode mass conservation when atom balance is not encoded.
    - Cache expensive exact template-validation checks.
    - Optionally validate mass-poset constraints before expensive exact checks.

    Tuple/table constraints are intentionally excluded.
    """

    def __init__(
        self,
        *,
        constraints: Sequence[Constraint],
        use_mass_pruning: bool = True,
        mass_decimals: int = 5,
        isomer_pruning: bool = True,
        oligomer_pruning: bool = True,
        split_merge_pruning: bool = True,
        composition_poset_pruning: bool = True,
        exhaustive_formula_pruning: bool = False,
        max_formula_sums: int = 200_000,
        use_poset_pruning: bool = True,
        poset_max_iters: int = 3,
        use_symmetry_lex_leader: bool = True,
        use_orbit_invariant_nogoods: bool = True,
        use_symmetry_dominance_detection: bool = True,
        exact_reaction_ordering: bool = True,
        encode_atom_balance: Optional[bool] = None,
        encode_dbe_identity: Optional[bool] = None,
        encode_mass_balance: Optional[bool] = None,
        encode_mass_poset: bool = True,
        validate_poset_before_exact: bool = True,
        cache_exact_checks: bool = True,
        skip_encoded_linear_exact_checks: bool = True,
        auto_fallback_on_solver_error: bool = True,
        forbid_unknown: bool = True,
        unique_unknown: bool = False,
        decompose_disjoint: bool = True,
        decompose_order: str = "small_first",
        decompose_cache: bool = True,
        objective: str = "zero",
        mip_msg: bool = False,
        time_limit: Optional[float] = None,
        gap_rel: Optional[float] = None,
        pulp_solver: Any = None,
    ) -> None:
        self.constraints: Tuple[Constraint, ...] = tuple(constraints)

        self.use_mass_pruning = bool(use_mass_pruning)
        self.mass_decimals = int(mass_decimals)

        self.isomer_pruning = bool(isomer_pruning)
        self.oligomer_pruning = bool(oligomer_pruning)
        self.split_merge_pruning = bool(split_merge_pruning)
        self.composition_poset_pruning = bool(composition_poset_pruning)
        self.exhaustive_formula_pruning = bool(exhaustive_formula_pruning)
        self.max_formula_sums = int(max_formula_sums)

        self.use_poset_pruning = bool(use_poset_pruning)
        self.poset_max_iters = int(poset_max_iters)
        self.use_symmetry_lex_leader = bool(use_symmetry_lex_leader)
        self.use_orbit_invariant_nogoods = bool(use_orbit_invariant_nogoods)
        self.use_symmetry_dominance_detection = bool(use_symmetry_dominance_detection)
        self.exact_reaction_ordering = bool(exact_reaction_ordering)

        self.encode_atom_balance = encode_atom_balance
        self.encode_dbe_identity = encode_dbe_identity
        self.encode_mass_balance = encode_mass_balance
        self.encode_mass_poset = bool(encode_mass_poset)
        self.validate_poset_before_exact = bool(validate_poset_before_exact)
        self.cache_exact_checks = bool(cache_exact_checks)
        self.skip_encoded_linear_exact_checks = bool(skip_encoded_linear_exact_checks)
        self.auto_fallback_on_solver_error = bool(auto_fallback_on_solver_error)

        self.forbid_unknown = bool(forbid_unknown)
        self.unique_unknown = bool(unique_unknown)

        self.decompose_disjoint = bool(decompose_disjoint)
        self.decompose_order = str(decompose_order)
        self.decompose_cache = bool(decompose_cache)

        if objective not in {"rank", "zero"}:
            raise ValueError("objective must be either 'rank' or 'zero'")
        self.objective = str(objective)

        self.mip_msg = bool(mip_msg)
        self.time_limit = time_limit
        self.gap_rel = gap_rel
        self.pulp_solver = pulp_solver

        self.last_traces: List[PruningTrace] = []

        self._template_check_cache: Dict[
            Tuple[str, str, Tuple[Tuple[str, str], ...]],
            bool,
        ] = {}
        self._safe_orbit_cache: Dict[
            Tuple[Tuple[str, ...], Tuple[Tuple[str, ...], ...]],
            Tuple[frozenset[str], ...],
        ] = {}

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
    # Public API
    # ------------------------------------------------------------------

    def solve(
        self,
        problem: Problem,
        stop_at_first: bool = False,
        *,
        max_solutions: Optional[int] = None,
        traces: bool = False,
    ) -> SolveResult:
        start = perf_counter()
        self.last_traces = []
        # Template validity depends on the problem's template pool/backend, not
        # only on the reaction text and assignment stored in the cache key.
        # Keeping this cache across solve() calls can therefore reuse stale
        # answers from another problem.
        self._template_check_cache.clear()
        trace_events: List[PruningTrace] = []
        trace_enabled = bool(traces)

        if max_solutions is None and stop_at_first:
            max_solutions = 1

        if self.decompose_disjoint:
            subs = tuple(
                problem.split_disjoint(
                    rebuild_mass_poset=self.use_poset_pruning,
                )
            )
            if len(subs) > 1:
                return self._solve_decomposed(
                    problem,
                    subs,
                    stop_at_first=stop_at_first,
                    max_solutions=max_solutions,
                    traces=trace_enabled,
                    start=start,
                    trace_events=trace_events,
                )

        return self._solve_single(
            problem,
            stop_at_first=stop_at_first,
            max_solutions=max_solutions,
            traces=trace_enabled,
            log_tag="",
        )

    # ------------------------------------------------------------------
    # Decomposed solve
    # ------------------------------------------------------------------

    def _solve_decomposed(
        self,
        problem: Problem,
        subs: Tuple[Problem, ...],
        *,
        stop_at_first: bool,
        max_solutions: Optional[int],
        traces: bool,
        start: float,
        trace_events: List[PruningTrace],
    ) -> SolveResult:
        subs_list = list(subs)

        if self.decompose_order == "large_first":
            subs_list.sort(
                key=lambda p: (-len(p.letters), -len(p.reactions), tuple(p.letters))
            )
        else:
            subs_list.sort(
                key=lambda p: (len(p.letters), len(p.reactions), tuple(p.letters))
            )

        all_pool: Set[str] = set(str(k) for k in problem.fpool.keys())
        solutions: List[Dict[str, str]] = []

        cache: Dict[
            Tuple[Tuple[str, ...], frozenset[str]],
            List[Dict[str, str]],
        ] = {}

        def restrict_pool(p: Problem, allowed: Iterable[str]) -> Problem:
            if hasattr(p, "with_fpool_keys"):
                return p.with_fpool_keys(allowed)  # type: ignore[attr-defined]

            allowed_set = set(str(x) for x in allowed)
            return Problem(
                letters=p.letters,
                reactions=p.reactions,
                fpool={
                    key: value
                    for key, value in p.fpool.items()
                    if str(key) in allowed_set
                },
                spool=p.spool,
                tpool=p.tpool,
                symmetry_orbits=p.symmetry_orbits,
                mass_poset=p.mass_poset,
                allow_unknown=p.allow_unknown,
                unknown_token=p.unknown_token,
                infer_missing_species=p.infer_missing_species,
            )

        def solve_component(comp: Problem, available: Set[str]) -> List[Dict[str, str]]:
            if len(available) < len(comp.letters):
                return []

            key = (tuple(comp.letters), frozenset(available))
            if self.decompose_cache and key in cache:
                return cache[key]

            comp2 = restrict_pool(comp, available)
            res = self._solve_single(
                comp2,
                stop_at_first=False,
                max_solutions=None,
                traces=traces,
                log_tag="[milp-comp] ",
            )

            if traces:
                trace_events.extend(self.last_traces)

            sols = list(res.solutions)
            if self.decompose_cache:
                cache[key] = sols
            return sols

        def dfs(i: int, available: Set[str], partial: Dict[str, str]) -> bool:
            if max_solutions is not None and len(solutions) >= max_solutions:
                return True

            if i == len(subs_list):
                solutions.append(dict(partial))
                return stop_at_first

            comp = subs_list[i]
            comp_sols = solve_component(comp, available)

            for sol in comp_sols:
                used = set(str(v) for v in sol.values())

                if len(used) != len(sol):
                    continue
                if not used <= available:
                    continue

                partial.update(sol)
                should_stop = dfs(i + 1, available - used, partial)
                if should_stop:
                    return True

                for letter in sol:
                    partial.pop(letter, None)

            return False

        dfs(0, all_pool, {})

        elapsed = perf_counter() - start
        info: Dict[str, Any] = {
            "solution_count": len(solutions),
            "backend": "milp",
            "decomposed": True,
            "n_components": len(subs_list),
            "component_sizes": [len(p.letters) for p in subs_list],
            "component_rxn_counts": [len(p.reactions) for p in subs_list],
        }

        if traces:
            self.last_traces = trace_events
            info["trace_count"] = len(trace_events)

        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="milp",
            info=info,
        )

    # ------------------------------------------------------------------
    # Single MILP solve
    # ------------------------------------------------------------------

    def _solve_single(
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

        empty = {letter: values for letter, values in domains.items() if not values}
        if empty:
            elapsed = perf_counter() - start
            info = {
                "reason": "empty domain after pruning",
                "empty_letters": sorted(empty),
                "solution_count": 0,
                "backend": "milp",
            }
            if trace_enabled:
                self.last_traces = trace_events
                info["trace_count"] = len(trace_events)
            return SolveResult([], elapsed, backend="milp", info=info)

        map_rxn2temp = None
        if problem.tpool and any(
            "temp" in str(getattr(c, "name", c.__class__.__name__)).lower()
            for c in self.global_cons
        ):
            map_rxn2temp = rxn2temp(problem.reactions, problem.tpool)

        # Domain propagation often proves every assignment before the MILP is
        # built. Avoid starting CBC (and then starting it again merely to prove
        # that the singleton solution is unique) in that common case.
        if all(len(values) == 1 for values in domains.values()):
            assignment = {
                str(letter): str(values[0])
                for letter, values in domains.items()
            }
            unknown_token = str(
                getattr(problem, "unknown_token", "__UNKNOWN__")
            )
            unique_values = [
                value
                for value in assignment.values()
                if self.unique_unknown or value != unknown_token
            ]
            all_different = len(unique_values) == len(set(unique_values))
            exact_ok = all_different and self._check_full_assignment(
                problem,
                assignment,
                trace_events=trace_events,
                trace_enabled=trace_enabled,
                depth=0,
                map_rxn2temp=map_rxn2temp,
            )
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
                "domain_sizes": {
                    letter: len(values)
                    for letter, values in domains.items()
                },
                "encoded_atom_balance": self._should_encode_atom_balance(),
                "encoded_dbe_identity": self._should_encode_dbe_identity(),
                "encoded_mass_balance": self._should_encode_mass_balance(),
                "encoded_mass_poset": bool(
                    self.encode_mass_poset
                    and getattr(problem, "mass_poset", None) is not None
                ),
                "encoded_symmetry_lex_leader": self.use_symmetry_lex_leader,
                "use_orbit_invariant_nogoods": self.use_orbit_invariant_nogoods,
                "use_symmetry_dominance_detection": (
                    self.use_symmetry_dominance_detection
                ),
                "symmetry_dominance_prunes": 0,
                "symmetry_dominance_seen_classes": int(exact_ok),
                "exact_cache_size": len(self._template_check_cache),
                "singleton_fast_path": True,
                "n_binary_variables": 0,
                "n_letters": len(domains),
                "n_candidates_after_pruning": len(set(assignment.values())),
                "n_initial_nogood_cuts": 0,
                "n_all_different_constraints": 0,
                "n_atom_balance_constraints": 0,
                "n_dbe_identity_constraints": 0,
                "n_mass_balance_constraints": 0,
                "n_mass_poset_constraints": 0,
                "n_orbit_order_constraints": 0,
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

        pulp = self._require_pulp()
        model, x, model_info = self._build_model(
            problem,
            domains,
            nogood_cuts=(),
        )

        solutions: List[Dict[str, str]] = []
        invalid_candidates = 0
        solve_rounds = 0
        nogood_count = 0
        orbit_nogood_count = 0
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
                    and (self.encode_mass_poset or self._should_encode_mass_balance())
                ):
                    logger.warning(
                        "%sMILP solver error with strengthened model; retrying "
                        "without encoded mass-poset/mass-balance constraints: %r",
                        log_tag,
                        exc,
                    )

                    old_auto = self.auto_fallback_on_solver_error
                    old_encode_mass_poset = self.encode_mass_poset
                    old_encode_mass_balance = self.encode_mass_balance
                    try:
                        self.auto_fallback_on_solver_error = False
                        self.encode_mass_poset = False
                        self.encode_mass_balance = False

                        fallback = self._solve_single(
                            problem,
                            stop_at_first=stop_at_first,
                            max_solutions=max_solutions,
                            traces=trace_enabled,
                            log_tag=f"{log_tag}[fallback] ",
                        )
                        fallback.info["fallback_from_solver_error"] = repr(exc)
                        fallback.info["fallback_disabled_mass_poset"] = bool(old_encode_mass_poset)
                        fallback.info["fallback_disabled_mass_balance"] = (
                            old_encode_mass_balance is not False
                        )
                        return fallback
                    finally:
                        self.auto_fallback_on_solver_error = old_auto
                        self.encode_mass_poset = old_encode_mass_poset
                        self.encode_mass_balance = old_encode_mass_balance

                elapsed = perf_counter() - start
                info: Dict[str, Any] = {
                    "solution_count": len(solutions),
                    "status": "SolverError",
                    "solver_error": repr(exc),
                    "solve_rounds": solve_rounds,
                    "invalid_milp_candidates": invalid_candidates,
                    "nogood_cuts": nogood_count,
                    "orbit_invariant_nogood_cuts": orbit_nogood_count,
                    "domain_sizes": {letter: len(domains[letter]) for letter in domains},
                    "encoded_atom_balance": self._should_encode_atom_balance(),
                    "encoded_dbe_identity": self._should_encode_dbe_identity(),
                    "encoded_mass_balance": self._should_encode_mass_balance(),
                    "encoded_mass_poset": bool(
                        self.encode_mass_poset
                        and getattr(problem, "mass_poset", None) is not None
                    ),
                    "encoded_symmetry_lex_leader": self.use_symmetry_lex_leader,
                    "use_orbit_invariant_nogoods": self.use_orbit_invariant_nogoods,
                    "use_symmetry_dominance_detection": self.use_symmetry_dominance_detection,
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

            if status_name not in {"Optimal", "Feasible"}:
                break

            assignment = self._extract_assignment(x, domains)
            if assignment is None:
                last_status = "NoIntegralAssignment"
                break

            dominance_key: Optional[Tuple[Any, ...]] = None
            if self.use_symmetry_dominance_detection:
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

            exact_ok = self._check_full_assignment(
                problem,
                assignment,
                trace_events=trace_events,
                trace_enabled=trace_enabled,
                depth=solve_rounds,
                map_rxn2temp=map_rxn2temp,
            )

            if dominance_key is not None:
                sbdd_seen_keys.add(dominance_key)

            if exact_ok:
                solutions.append(assignment)
                if stop_at_first:
                    break
            else:
                invalid_candidates += 1

        elapsed = perf_counter() - start

        info: Dict[str, Any] = {
            "solution_count": len(solutions),
            "status": last_status,
            "solve_rounds": solve_rounds,
            "invalid_milp_candidates": invalid_candidates,
            "nogood_cuts": nogood_count,
            "orbit_invariant_nogood_cuts": orbit_nogood_count,
            "domain_sizes": {letter: len(domains[letter]) for letter in domains},
            "encoded_atom_balance": self._should_encode_atom_balance(),
            "encoded_dbe_identity": self._should_encode_dbe_identity(),
            "encoded_mass_balance": self._should_encode_mass_balance(),
            "encoded_mass_poset": bool(
                self.encode_mass_poset and getattr(problem, "mass_poset", None) is not None
            ),
            "encoded_symmetry_lex_leader": self.use_symmetry_lex_leader,
            "use_orbit_invariant_nogoods": self.use_orbit_invariant_nogoods,
            "use_symmetry_dominance_detection": self.use_symmetry_dominance_detection,
            "symmetry_dominance_prunes": sbdd_dominance_prunes,
            "symmetry_dominance_seen_classes": len(sbdd_seen_keys),
            "exact_cache_size": len(self._template_check_cache),
            **model_info,
        }

        if trace_enabled:
            self.last_traces = trace_events
            info["trace_count"] = len(trace_events)

        logger.info(
            "%sFinished MILPSolver single: %d solution(s), %s rounds, %.3fs",
            log_tag,
            len(solutions),
            solve_rounds,
            elapsed,
        )

        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="milp",
            info=info,
        )

    # ------------------------------------------------------------------
    # Pruning and prefiltering
    # ------------------------------------------------------------------

    def _initial_pruned_domains(
        self,
        problem: Problem,
        *,
        trace_events: List[PruningTrace],
        trace_enabled: bool,
    ) -> Dict[str, List[str]]:
        domains: Dict[str, List[str]] = problem.domain().as_dict()
        unknown_token = str(getattr(problem, "unknown_token", "__UNKNOWN__"))

        if self.forbid_unknown:
            for letter in list(domains):
                domains[letter] = [
                    str(cid)
                    for cid in domains[letter]
                    if str(cid) != unknown_token
                ]

        pruner = DomainPruner(
            io_pruning=self.isomer_pruning or self.oligomer_pruning,
            split_merge_pruning=self.split_merge_pruning,
            exhaustive_formula_pruning=self.exhaustive_formula_pruning,
            max_formula_sums=self.max_formula_sums,
            mass_pruning=self.use_mass_pruning,
            mass_decimals=self.mass_decimals,
            composition_poset_pruning=self.composition_poset_pruning,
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

        domains = self._unary_prefilter(
            problem,
            domains,
            trace_events=trace_events,
            trace_enabled=trace_enabled,
        )

        if self.forbid_unknown:
            for letter in list(domains):
                domains[letter] = [
                    str(cid)
                    for cid in domains[letter]
                    if str(cid) != unknown_token
                ]

        return {
            str(letter): [str(cid) for cid in values]
            for letter, values in domains.items()
        }

    def _unary_prefilter(
        self,
        problem: Problem,
        domains: Dict[str, List[str]],
        *,
        trace_events: List[PruningTrace],
        trace_enabled: bool,
    ) -> Dict[str, List[str]]:
        if not self.unary_cons:
            return domains

        out = {letter: list(values) for letter, values in domains.items()}

        for letter in problem.letters:
            sletter = str(letter)
            before = {sletter: list(out.get(sletter, []))}
            kept: List[str] = []

            test_rxn = Reaction(
                rxn_str=f"{sletter}>>",
                lhs=(ReactionTerm(1, sletter),),
                rhs=(),
            )

            for cid in out.get(sletter, []):
                if cid not in problem.fpool:
                    continue

                formula = problem.fpool[cid]
                ok = True

                for constraint in self.unary_cons:
                    kwargs: Dict[str, Any] = {}
                    if trace_enabled and self._accepts_kwarg(constraint.check, "traces"):
                        kwargs["traces"] = True
                    if trace_enabled and self._accepts_kwarg(constraint.check, "depth"):
                        kwargs["depth"] = 0

                    if not constraint.check(test_rxn, {sletter: formula}, **kwargs):
                        ok = False

                    self._collect_last_traces(constraint, trace_events, trace_enabled)

                    if not ok:
                        break

                if ok:
                    kept.append(str(cid))

            out[sletter] = kept

            if trace_enabled:
                after = {sletter: list(kept)}
                if len(after[sletter]) != len(before[sletter]):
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

        return out

    # ------------------------------------------------------------------
    # MILP construction
    # ------------------------------------------------------------------

    def _build_model(
        self,
        problem: Problem,
        domains: Mapping[str, Sequence[str]],
        *,
        nogood_cuts: Sequence[Mapping[str, str]],
    ) -> Tuple[Any, Dict[Tuple[str, str], Any], Dict[str, Any]]:
        pulp = self._require_pulp()

        model = pulp.LpProblem("SynDOKU_MILP", pulp.LpMinimize)

        letters = [str(letter) for letter in problem.letters]
        unknown_token = str(getattr(problem, "unknown_token", "__UNKNOWN__"))

        x: Dict[Tuple[str, str], Any] = {}
        for letter in letters:
            values = [str(cid) for cid in domains.get(letter, [])]
            if not values:
                raise ValueError(f"Cannot build MILP: empty domain for {letter!r}")

            for idx, cid in enumerate(values):
                x[(letter, cid)] = pulp.LpVariable(
                    self._var_name("x", letter, str(idx)),
                    lowBound=0,
                    upBound=1,
                    cat=pulp.LpBinary,
                )

        # Exactly one candidate per letter.
        for letter in letters:
            model += (
                pulp.lpSum(x[(letter, cid)] for cid in domains[letter]) == 1,
                self._var_name("assign", letter),
            )

        # Global all-different over candidate IDs.
        all_candidates = sorted({str(cid) for values in domains.values() for cid in values})
        n_all_different_constraints = 0
        for cid in all_candidates:
            if cid == unknown_token and not self.unique_unknown:
                continue

            terms = [
                x[(letter, cid)]
                for letter in letters
                if (letter, cid) in x
            ]
            # A candidate occurring in only one domain is already bounded by
            # that letter's exactly-one constraint and its binary upper bound.
            if len(terms) > 1:
                model += (
                    pulp.lpSum(terms) <= 1,
                    self._var_name("all_diff", cid),
                )
                n_all_different_constraints += 1

        counts = self._candidate_element_counts(problem, domains)
        elements = sorted(
            {
                element
                for cid_counts in counts.values()
                for element in cid_counts
            }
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

        n_dbe_identity_constraints = 0
        if self._should_encode_dbe_identity():
            n_dbe_identity_constraints = self._add_dbe_identity_constraints(
                model,
                x,
                problem,
                domains,
                pulp=pulp,
            )

        candidate_mass = compute_candidate_masses(
            problem.fpool,
            mass_scale=int(10 ** int(self.mass_decimals)),
            unknown_token=unknown_token,
        )

        mass_expr = self._letter_mass_expressions(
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

        n_poset_constraints = 0
        if self.encode_mass_poset and getattr(problem, "mass_poset", None) is not None:
            n_poset_constraints = self._add_mass_poset_constraints(
                model,
                mass_expr,
                problem,
                pulp=pulp,
            )

        n_orbit_order_constraints = 0
        if self.use_symmetry_lex_leader:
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
            "n_letters": len(letters),
            "n_candidates_after_pruning": len(all_candidates),
            "n_initial_nogood_cuts": len(nogood_cuts),
            "n_all_different_constraints": n_all_different_constraints,
            "n_atom_balance_constraints": n_atom_balance_constraints,
            "n_dbe_identity_constraints": n_dbe_identity_constraints,
            "n_mass_balance_constraints": n_mass_balance_constraints,
            "n_mass_poset_constraints": n_poset_constraints,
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
        for rxn_idx, rxn in enumerate(problem.reactions):
            for element in elements:
                lhs = []
                rhs = []

                for term in rxn.lhs:
                    letter = str(term.letter)
                    for cid in domains.get(letter, []):
                        coeff = int(term.coeff) * int(counts.get(cid, {}).get(element, 0))
                        if coeff:
                            lhs.append(coeff * x[(letter, cid)])

                for term in rxn.rhs:
                    letter = str(term.letter)
                    for cid in domains.get(letter, []):
                        coeff = int(term.coeff) * int(counts.get(cid, {}).get(element, 0))
                        if coeff:
                            rhs.append(coeff * x[(letter, cid)])

                if not lhs and not rhs:
                    continue

                model += (
                    pulp.lpSum(lhs) == pulp.lpSum(rhs),
                    self._var_name("atom", str(rxn_idx), element),
                )
                added += 1

        return added

    def _add_dbe_identity_constraints(
        self,
        model: Any,
        x: Mapping[Tuple[str, str], Any],
        problem: Problem,
        domains: Mapping[str, Sequence[str]],
        *,
        pulp: Any,
    ) -> int:
        dbe2 = self._candidate_dbe2(problem, domains)
        added = 0

        for rxn_idx, rxn in enumerate(problem.reactions):
            lhs_terms = []
            rhs_terms = []

            for term in rxn.lhs:
                letter = str(term.letter)
                for cid in domains.get(letter, []):
                    coeff = int(term.coeff) * int(dbe2.get(cid, 0))
                    if coeff:
                        lhs_terms.append(coeff * x[(letter, cid)])

            for term in rxn.rhs:
                letter = str(term.letter)
                for cid in domains.get(letter, []):
                    coeff = int(term.coeff) * int(dbe2.get(cid, 0))
                    if coeff:
                        rhs_terms.append(coeff * x[(letter, cid)])

            n_reactants = sum(int(term.coeff) for term in rxn.lhs)
            n_products = sum(int(term.coeff) for term in rxn.rhs)
            rhs_constant = -2 * (n_reactants - n_products)

            if not lhs_terms and not rhs_terms and rhs_constant == 0:
                continue

            model += (
                pulp.lpSum(rhs_terms) - pulp.lpSum(lhs_terms) == rhs_constant,
                self._var_name("dbe", str(rxn_idx)),
            )
            added += 1

        return added

    def _letter_mass_expressions(
        self,
        x: Mapping[Tuple[str, str], Any],
        domains: Mapping[str, Sequence[str]],
        candidate_mass: Mapping[str, Optional[int]],
        *,
        pulp: Any,
    ) -> Dict[str, Optional[Any]]:
        out: Dict[str, Optional[Any]] = {}

        for letter, values in domains.items():
            terms = []
            ok = True

            for cid in values:
                scid = str(cid)
                mass = candidate_mass.get(scid)

                if mass is None:
                    ok = False
                    break

                terms.append(int(mass) * x[(str(letter), scid)])

            out[str(letter)] = pulp.lpSum(terms) if ok else None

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

        for rxn_idx, rxn in enumerate(problem.reactions):
            involved = {str(t.letter) for t in (*rxn.lhs, *rxn.rhs)}
            if any(mass_expr.get(letter) is None for letter in involved):
                continue

            lhs = pulp.lpSum(
                int(term.coeff) * mass_expr[str(term.letter)]
                for term in rxn.lhs
            )
            rhs = pulp.lpSum(
                int(term.coeff) * mass_expr[str(term.letter)]
                for term in rxn.rhs
            )

            model += (
                lhs == rhs,
                self._var_name("mass_balance", str(rxn_idx)),
            )
            added += 1

        return added

    def _add_mass_poset_constraints(
        self,
        model: Any,
        mass_expr: Mapping[str, Optional[Any]],
        problem: Problem,
        *,
        pulp: Any,
    ) -> int:
        poset = getattr(problem, "mass_poset", None)
        if poset is None:
            return 0

        added = 0

        for U, V in sorted(getattr(poset, "lt_edges", set())):
            U, V = str(U), str(V)
            if mass_expr.get(U) is None or mass_expr.get(V) is None:
                continue

            model += (
                mass_expr[U] + 1 <= mass_expr[V],
                self._var_name("poset_lt", U, V),
            )
            added += 1

        for idx, (U, V, ratio) in enumerate(getattr(poset, "scale_edges", [])):
            U, V = str(U), str(V)
            if mass_expr.get(U) is None or mass_expr.get(V) is None:
                continue

            p = int(ratio.numerator)
            q = int(ratio.denominator)
            if p <= 0 or q <= 0:
                continue

            model += (
                q * mass_expr[V] == p * mass_expr[U],
                self._var_name("poset_scale", str(idx), U, V),
            )
            added += 1

        for idx, raw in enumerate(getattr(poset, "swap_constraints", [])):
            if len(raw) != 4:
                continue

            A, B, C, D = (str(x) for x in raw)
            if any(mass_expr.get(L) is None for L in (A, B, C, D)):
                continue

            model += (
                mass_expr[A] + mass_expr[B] == mass_expr[C] + mass_expr[D],
                self._var_name("poset_swap", str(idx), A, B, C, D),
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
            orbit = tuple(sorted(str(letter) for letter in raw_orbit))
            if len(orbit) < 2:
                continue

            # Safe version: only use orbit-order when current domains are equal.
            domain_sets = [set(domains.get(letter, ())) for letter in orbit]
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
            x[(str(letter), str(cid))]
            for letter, cid in assignment.items()
            if (str(letter), str(cid)) in x
        ]

        if not terms:
            return

        model += (
            pulp.lpSum(terms) <= len(terms) - 1,
            self._var_name("nogood", str(cut_idx)),
        )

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
        assignment under the declared letter orbits.

        For a 2-letter orbit {A, B} with assignment A=u, B=v, the cut uses
        x[A,u] + x[A,v] + x[B,u] + x[B,v]. Any orientation of the same unordered
        pair reaches the same selected count and is eliminated by one cut.
        With 9 independent 2-letter orbits, this can eliminate up to 2^9
        orientation variants after one failed or accepted candidate.
        """
        raw_orbits = self._safe_symmetry_orbits(problem)
        if not raw_orbits:
            return False

        assignment_str = {str(k): str(v) for k, v in assignment.items()}
        terms: List[Any] = []
        target_selected = 0
        handled_letters: Set[str] = set()
        used_orbit = False

        for raw_orbit in raw_orbits:
            orbit = tuple(
                L for L in sorted(str(letter) for letter in raw_orbit)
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
            handled_letters.update(orbit)
            used_orbit = True

        if not used_orbit:
            return False

        for L, value in sorted(assignment_str.items()):
            if L in handled_letters:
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
        stored as an unordered bucket. Non-orbit letters are stored as fixed
        letter/value pairs. Therefore swapped assignments such as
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
                    str(letter)
                    for letter in raw_orbit
                    if str(letter) in assignment_str
                )
            )
            if len(orbit) < 2:
                continue

            values = tuple(sorted(assignment_str[L] for L in orbit))
            orbit_parts.append((orbit, values))
            handled.update(orbit)

        fixed_parts = tuple(
            sorted(
                (L, value)
                for L, value in assignment_str.items()
                if L not in handled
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
        letter_rank = {str(letter): idx + 1 for idx, letter in enumerate(problem.letters)}

        # Deterministic but low-impact objective.
        return pulp.lpSum(
            letter_rank[letter] * candidate_rank[cid] * var
            for (letter, cid), var in x.items()
        )

    # ------------------------------------------------------------------
    # Exact validation
    # ------------------------------------------------------------------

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
        rxns = list(problem.reactions)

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
    ) -> bool:
        assignment_str = {str(k): str(v) for k, v in assignment.items()}

        if (
            self.validate_poset_before_exact
            and self.use_poset_pruning
            and getattr(problem, "mass_poset", None) is not None
        ):
            poset_pruner = PartialOrderPruner(
                problem.mass_poset,
                mass_decimals=self.mass_decimals,
            )
            poset_result = poset_pruner.validate_assigned(
                problem,
                assignment_str,
                depth=depth,
                traces=trace_enabled,
            )

            if isinstance(poset_result, tuple):
                ok_poset, poset_traces = poset_result
                if trace_enabled and poset_traces:
                    trace_events.extend(poset_traces)
            else:
                ok_poset = bool(poset_result)

            if not ok_poset:
                return False

        for rxn in self._ordered_reactions_for_exact(problem, map_rxn2temp):
            present = {
                str(term.letter)
                for term in (*rxn.lhs, *rxn.rhs)
            }

            formula_mapping = {
                letter: problem.fpool[assignment_str[letter]]
                for letter in present
            }
            template_mapping = {
                letter: assignment_str[letter]
                for letter in present
            }

            for constraint in self.global_cons:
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
                    if not problem.tpool:
                        continue

                    if map_rxn2temp is None:
                        map_rxn2temp = rxn2temp(problem.reactions, problem.tpool)

                    cache_key = (
                        cname,
                        str(rxn.rxn_str),
                        tuple(sorted(template_mapping.items())),
                    )

                    if self.cache_exact_checks and cache_key in self._template_check_cache:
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
                                    reason=None if ok else "cached template validation failure",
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
                    return False

        return True

    # ------------------------------------------------------------------
    # Solve/extract helpers
    # ------------------------------------------------------------------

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

        for letter, values in domains.items():
            chosen = [
                str(cid)
                for cid in values
                if (str(letter), str(cid)) in x
                and x[(str(letter), str(cid))].value() is not None
                and float(x[(str(letter), str(cid))].value()) > 0.5
            ]

            if len(chosen) != 1:
                return None

            assignment[str(letter)] = chosen[0]

        return assignment

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------

    def _candidate_element_counts(
        self,
        problem: Problem,
        domains: Mapping[str, Sequence[str]],
    ) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}

        for cid in sorted({str(c) for values in domains.values() for c in values}):
            if cid not in problem.fpool:
                continue
            out[cid] = {
                str(element): int(count)
                for element, count in element_counts(problem.fpool[cid]).items()
                if int(count) != 0
            }

        return out

    def _candidate_dbe2(
        self,
        problem: Problem,
        domains: Mapping[str, Sequence[str]],
    ) -> Dict[str, int]:
        out: Dict[str, int] = {}

        for cid in sorted({str(c) for values in domains.values() for c in values}):
            if cid not in problem.fpool:
                continue
            out[cid] = int(round(2.0 * float(dbe(problem.fpool[cid]))))

        return out

    def _should_encode_atom_balance(self) -> bool:
        if self.encode_atom_balance is not None:
            return bool(self.encode_atom_balance)

        for constraint in self.constraints:
            name = str(getattr(constraint, "name", constraint.__class__.__name__)).lower()
            if "atom" in name and "balance" in name:
                return True

        return False

    def _should_encode_dbe_identity(self) -> bool:
        if self.encode_dbe_identity is not None:
            return bool(self.encode_dbe_identity)

        for constraint in self.constraints:
            name = str(getattr(constraint, "name", constraint.__class__.__name__)).lower()
            if "dbe" in name:
                return True

        return False

    def _should_encode_mass_balance(self) -> bool:
        if self.encode_mass_balance is not None:
            return bool(self.encode_mass_balance)

        # Redundant when atom balance is encoded exactly.
        return bool(self.use_mass_pruning and not self._should_encode_atom_balance())

    def _is_skippable_encoded_constraint(self, constraint_name: str) -> bool:
        name = str(constraint_name).lower()

        if self._should_encode_atom_balance() and "atom" in name and "balance" in name:
            return True

        if self._should_encode_dbe_identity() and "dbe" in name:
            return True

        return False

    def _safe_symmetry_orbits(
        self,
        problem: Problem,
    ) -> Tuple[frozenset[str], ...]:
        """Return only independently swappable symmetry blocks.

        ``Problem.symmetry_orbits`` contains full automorphism-group orbits.
        Members of such an orbit can require simultaneous movement in another
        orbit, which is insufficient for per-orbit lex leaders and no-good
        cuts. Rechecking pure transpositions keeps the MILP symmetry reductions
        solution-preserving.
        """
        raw_orbits = tuple(
            tuple(sorted(str(letter) for letter in orbit))
            for orbit in (
                getattr(problem, "symmetry_orbits", tuple()) or tuple()
            )
            if len(orbit) >= 2
        )
        if not raw_orbits:
            return tuple()

        reaction_strings = tuple(
            str(getattr(reaction, "rxn_str", reaction))
            for reaction in problem.reactions
        )
        key = (reaction_strings, raw_orbits)
        cached = self._safe_orbit_cache.get(key)
        if cached is not None:
            return cached

        safe = Problem._independent_symmetry_blocks(
            reaction_strings,
            raw_orbits,
        )
        self._safe_orbit_cache[key] = safe
        return safe

    # ------------------------------------------------------------------
    # Trace compatibility helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _accepts_kwarg(fn: Any, name: str) -> bool:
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

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    @staticmethod
    def _require_pulp() -> Any:
        try:
            import pulp
        except ImportError as exc:
            raise ImportError(
                "MILPSolver requires PuLP. Install it with: pip install pulp"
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
