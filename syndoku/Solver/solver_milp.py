from __future__ import annotations
import hashlib
import logging
import re
from inspect import Parameter, signature
from time import perf_counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .solver import SolveResult
from .solver_milp_symmetry_sbdd import MILPSolver
from ..Chem.formula import dbe
from ..Chem.reaction import Reaction, ReactionTerm
from ..Chem.utils import element_counts
from ..Constraint.base import Constraint
from ..Domain.domain_pruner import DomainPruner
from ..Opt.problem import Problem
from ..TempConstraint.applicability import rxn2temp
from ..Utils.trace import PruningTrace
from ..PartialOrder.partial_order_pruner import PartialOrderPruner



logger = logging.getLogger("syndoku.milp")


class BasicMILPSolver:
    """
    MILP/0-1 ILP solver for SynDOKU full-assignment mode.

    The solver keeps the same pipeline as the current backtracking solver where
    possible:

    1. Build initial domains from :class:`~syndoku.Opt.problem.Problem`.
    2. Apply :class:`~syndoku.Domain.domain_pruner.DomainPruner`.
    3. Optionally apply :class:`~syndoku.PartialOrder.partial_order_pruner.PartialOrderPruner`.
    4. Apply unary constraints as a prefilter.
    5. Build a binary assignment ILP:

       ``x[L, c] = 1`` iff letter ``L`` is assigned candidate ``c``.

    6. Encode linear constraints:

       - exactly one candidate per letter
       - global all-different over candidates
       - atom balance, when requested or detected from constraints
       - DBE identity, when requested or detected from constraints
       - optional orbit-order / lex-leader constraints

    7. Enumerate MILP solutions and validate each full assignment using the
       original exact constraints. Nonlinear constraints such as
       ``TemplateValidation`` are handled here by adding a no-good cut when a
       MILP candidate fails exact validation.

    Notes
    -----
    This is a full-assignment solver. By default, the unknown token is removed
    from domains before the MILP is built.

    :param constraints: Exact constraints used for final validation. Formula-level
        constraints such as ``AtomBalance`` and ``DBEIdentity`` can also be
        encoded linearly.
    :type constraints: Sequence[Constraint]
    :param use_mass_pruning: Whether :class:`DomainPruner` should use mass
        propagation.
    :type use_mass_pruning: bool
    :param mass_decimals: Decimal precision used by mass pruning.
    :type mass_decimals: int
    :param isomer_pruning: Enable isomer pruning in :class:`DomainPruner`.
    :type isomer_pruning: bool
    :param oligomer_pruning: Enable oligomer pruning in :class:`DomainPruner`.
    :type oligomer_pruning: bool
    :param split_merge_pruning: Enable split/merge pruning in
        :class:`DomainPruner`.
    :type split_merge_pruning: bool
    :param exhaustive_formula_pruning: Enable exhaustive formula pruning in
        :class:`DomainPruner`.
    :type exhaustive_formula_pruning: bool
    :param max_formula_sums: Exhaustive formula-pruning cap.
    :type max_formula_sums: int
    :param use_poset_pruning: Whether to call ``PartialOrderPruner`` before
        building the MILP.
    :type use_poset_pruning: bool
    :param poset_max_iters: Maximum poset pruning iterations.
    :type poset_max_iters: int
    :param use_symmetry_lex_leader: Encode simple orbit-order constraints for
        safe symmetry orbits.
    :type use_symmetry_lex_leader: bool
    :param encode_atom_balance: If ``None``, encode atom balance only when an
        ``AtomBalance``-like constraint is present. If bool, force on/off.
    :type encode_atom_balance: Optional[bool]
    :param encode_dbe_identity: If ``None``, encode DBE identity only when a
        ``DBEIdentity``-like constraint is present. If bool, force on/off.
    :type encode_dbe_identity: Optional[bool]
    :param forbid_unknown: Remove ``problem.unknown_token`` from all domains.
    :type forbid_unknown: bool
    :param unique_unknown: If unknown is allowed, whether it must also obey
        all-different.
    :type unique_unknown: bool
    :param decompose_disjoint: Whether to solve disconnected components first,
        mirroring the backtracking solver.
    :type decompose_disjoint: bool
    :param decompose_order: Component order: ``"small_first"`` or
        ``"large_first"``.
    :type decompose_order: str
    :param decompose_cache: Cache component solutions under restricted pools.
    :type decompose_cache: bool
    :param objective: ``"rank"`` for deterministic rank objective, or ``"zero"``.
    :type objective: str
    :param mip_msg: Whether PuLP/CBC should print solver logs.
    :type mip_msg: bool
    :param time_limit: Optional MILP time limit in seconds.
    :type time_limit: Optional[float]
    :param gap_rel: Optional relative MILP gap for CBC.
    :type gap_rel: Optional[float]
    :param pulp_solver: Optional custom PuLP solver instance.
    :type pulp_solver: Any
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
        exhaustive_formula_pruning: bool = False,
        max_formula_sums: int = 200_000,
        use_poset_pruning: bool = True,
        poset_max_iters: int = 3,
        use_symmetry_lex_leader: bool = True,
        encode_atom_balance: Optional[bool] = None,
        encode_dbe_identity: Optional[bool] = None,
        forbid_unknown: bool = True,
        unique_unknown: bool = False,
        decompose_disjoint: bool = True,
        decompose_order: str = "small_first",
        decompose_cache: bool = True,
        objective: str = "rank",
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
        self.exhaustive_formula_pruning = bool(exhaustive_formula_pruning)
        self.max_formula_sums = int(max_formula_sums)

        self.use_poset_pruning = bool(use_poset_pruning)
        self.poset_max_iters = int(poset_max_iters)
        self.use_symmetry_lex_leader = bool(use_symmetry_lex_leader)

        self.encode_atom_balance = encode_atom_balance
        self.encode_dbe_identity = encode_dbe_identity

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
        """
        Solve a SynDOKU assignment problem using a MILP model.

        :param problem: SynDOKU problem.
        :type problem: Problem
        :param stop_at_first: Stop after the first exact-valid solution.
        :type stop_at_first: bool
        :param max_solutions: Optional maximum number of solutions to return.
        :type max_solutions: Optional[int]
        :param traces: Whether to collect pruning and validation traces.
        :type traces: bool
        :return: Solve result.
        :rtype: SolveResult
        """
        start = perf_counter()
        self.last_traces = []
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
                result = self._solve_decomposed(
                    problem,
                    subs,
                    stop_at_first=stop_at_first,
                    max_solutions=max_solutions,
                    traces=trace_enabled,
                    start=start,
                    trace_events=trace_events,
                )
                return result

        result = self._solve_single(
            problem,
            stop_at_first=stop_at_first,
            max_solutions=max_solutions,
            traces=trace_enabled,
            log_tag="",
        )

        return result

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

        empty = {
            letter: values
            for letter, values in domains.items()
            if not values
        }
        if empty:
            elapsed = perf_counter() - start
            info = {
                "reason": "empty domain after pruning",
                "empty_letters": sorted(empty),
                "solution_count": 0,
            }
            if trace_enabled:
                self.last_traces = trace_events
                info["trace_count"] = len(trace_events)
            return SolveResult([], elapsed, backend="milp", info=info)

        solutions: List[Dict[str, str]] = []
        nogood_cuts: List[Dict[str, str]] = []
        invalid_candidates = 0
        solve_rounds = 0
        last_status = None

        while True:
            if max_solutions is not None and len(solutions) >= max_solutions:
                break

            solve_rounds += 1
            model, x, model_info = self._build_model(
                problem,
                domains,
                nogood_cuts=nogood_cuts,
            )

            status_name = self._solve_model(model)
            last_status = status_name

            if status_name not in {"Optimal", "Feasible"}:
                break

            assignment = self._extract_assignment(x, domains)
            if assignment is None:
                last_status = "NoIntegralAssignment"
                break

            # Always add a no-good cut so the next solve enumerates a new point.
            nogood_cuts.append(assignment)

            exact_ok = self._check_full_assignment(
                problem,
                assignment,
                trace_events=trace_events,
                trace_enabled=trace_enabled,
                depth=solve_rounds,
            )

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
            "nogood_cuts": len(nogood_cuts),
            "domain_sizes": {letter: len(domains[letter]) for letter in domains},
            "encoded_atom_balance": self._should_encode_atom_balance(),
            "encoded_dbe_identity": self._should_encode_dbe_identity(),
            "encoded_symmetry_lex_leader": self.use_symmetry_lex_leader,
            **(model_info if "model_info" in locals() else {}),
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
                    kept.append(cid)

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
        all_candidates = sorted({cid for values in domains.values() for cid in values})
        for cid in all_candidates:
            if cid == unknown_token and not self.unique_unknown:
                continue

            terms = [
                x[(letter, cid)]
                for letter in letters
                if (letter, cid) in x
            ]
            if terms:
                model += (
                    pulp.lpSum(terms) <= 1,
                    self._var_name("all_diff", cid),
                )

        counts = self._candidate_element_counts(problem, domains)
        elements = sorted(
            {
                element
                for cid_counts in counts.values()
                for element in cid_counts
            }
        )

        if self._should_encode_atom_balance():
            self._add_atom_balance_constraints(
                model,
                x,
                problem,
                domains,
                counts,
                elements,
                pulp=pulp,
            )

        if self._should_encode_dbe_identity():
            self._add_dbe_identity_constraints(
                model,
                x,
                problem,
                domains,
                pulp=pulp,
            )

        if self.use_symmetry_lex_leader:
            self._add_orbit_order_constraints(
                model,
                x,
                problem,
                domains,
                pulp=pulp,
            )

        for cut_idx, assignment in enumerate(nogood_cuts):
            terms = [
                x[(str(letter), str(cid))]
                for letter, cid in assignment.items()
                if (str(letter), str(cid)) in x
            ]
            if terms:
                model += (
                    pulp.lpSum(terms) <= len(terms) - 1,
                    self._var_name("nogood", str(cut_idx)),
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
            "n_nogood_cuts": len(nogood_cuts),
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
    ) -> None:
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

                model += (
                    pulp.lpSum(lhs) == pulp.lpSum(rhs),
                    self._var_name("atom", str(rxn_idx), element),
                )

    def _add_dbe_identity_constraints(
        self,
        model: Any,
        x: Mapping[Tuple[str, str], Any],
        problem: Problem,
        domains: Mapping[str, Sequence[str]],
        *,
        pulp: Any,
    ) -> None:
        dbe2 = self._candidate_dbe2(problem, domains)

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

            model += (
                pulp.lpSum(rhs_terms) - pulp.lpSum(lhs_terms) == rhs_constant,
                self._var_name("dbe", str(rxn_idx)),
            )

    def _add_orbit_order_constraints(
        self,
        model: Any,
        x: Mapping[Tuple[str, str], Any],
        problem: Problem,
        domains: Mapping[str, Sequence[str]],
        *,
        pulp: Any,
    ) -> None:
        orbits = tuple(getattr(problem, "symmetry_orbits", tuple()) or tuple())
        if not orbits:
            return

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

    def _check_full_assignment(
        self,
        problem: Problem,
        assignment: Mapping[str, str],
        *,
        trace_events: List[PruningTrace],
        trace_enabled: bool,
        depth: int,
    ) -> bool:
        map_rxn2temp = None

        for rxn in problem.reactions:
            present = {
                str(term.letter)
                for term in (*rxn.lhs, *rxn.rhs)
            }

            formula_mapping = {
                letter: problem.fpool[assignment[letter]]
                for letter in present
            }
            template_mapping = {
                letter: assignment[letter]
                for letter in present
            }

            for constraint in self.global_cons:
                cname = getattr(constraint, "name", constraint.__class__.__name__)
                is_template = "temp" in str(cname).lower()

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

                    ok = constraint.check(
                        rxn,
                        template_mapping,
                        rxn2temp=map_rxn2temp,
                        **kwargs,
                    )
                else:
                    ok = constraint.check(
                        rxn,
                        formula_mapping,
                        **kwargs,
                    )

                self._collect_last_traces(constraint, trace_events, trace_enabled)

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
        """
        Build a PuLP-safe variable/constraint name.

        The sanitized text is not always unique because different chemical strings
        can collapse to the same underscore-only form. Therefore, append a short
        deterministic hash of the original unsanitized name.

        :param parts: Name components.
        :type parts: str
        :return: PuLP-safe unique-ish name.
        :rtype: str
        """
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


__all__ = ["MILPSolver", "BasicMILPSolver"]
