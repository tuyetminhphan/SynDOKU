from __future__ import annotations

import logging
from time import perf_counter
from typing import Dict, List, Sequence, Tuple, Optional, Set, Iterable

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

logger = logging.getLogger("syndoku.backtrack")


class BacktrackSolver:
    """
    Constraint-solving backtracker with optional range-based pruning.

    - solve() first asks Problem to split into disjoint components.
    - If multiple components exist, solve() runs a component-level DFS that
      maintains an `available_pool` to preserve global all-different across
      components.
    - Each component is solved by _solve_single() (the original solver).
    """

    def __init__(
        self,
        *,
        constraints: Sequence[Constraint],
        use_range_pruning: bool = True,
        use_frequency: bool = True,
        use_mass_pruning: bool = True,
        mass_decimals: int = 5,
        use_symmetry_no_good: bool = True,  # SBDS
        use_symmetry_dominance: bool = True,  # SBDD
        use_symmetry_lex_leader: bool = True,  # orbit-order / lex-leader
        use_poset_pruning: bool = True,
        poset_max_iters: int = 3,
        decompose_disjoint: bool = True,
        decompose_order: str = "small_first",  # small_first | large_first
        decompose_cache: bool = True,  # cache component solutions by (letters, avail_pool)
    ) -> None:
        self.constraints: Tuple[Constraint, ...] = tuple(constraints)
        self.use_range_pruning: bool = bool(use_range_pruning)
        self.use_frequency: bool = bool(use_frequency)
        self.use_mass_pruning: bool = bool(use_mass_pruning)
        self.mass_decimals: int = int(mass_decimals)
        self.use_symmetry_no_good: bool = bool(use_symmetry_no_good)
        self.use_symmetry_dominance: bool = bool(use_symmetry_dominance)
        self.use_symmetry_lex_leader: bool = bool(use_symmetry_lex_leader)
        self.symmetry: Optional[SymmetryBreaking] = None
        self.use_poset_pruning: bool = bool(use_poset_pruning)
        self.poset_max_iters: int = int(poset_max_iters)

        self.decompose_disjoint: bool = bool(decompose_disjoint)
        self.decompose_order: str = str(decompose_order)
        self.decompose_cache: bool = bool(decompose_cache)

        # Consider constraints with names that suggest unary behaviour.
        self.unary_cons: List[Constraint] = [
            c
            for c in self.constraints
            if any(tag in getattr(c, "name", "").lower() for tag in ("required", "chx"))
        ]
        self.global_cons: List[Constraint] = [
            c for c in self.constraints if c not in self.unary_cons
        ]

    # ------------------------------------------------------------------
    # Public solve (with in-solver disjoint decomposition)
    # ------------------------------------------------------------------

    def solve(self, problem: Problem, stop_at_first: bool = False) -> SolveResult:
        """
        Solve the assignment problem using backtracking.

        If Problem is disconnected (letter co-occurrence graph), split it into
        independent subproblems FIRST, then solve components via DFS with
        global pool availability.
        """
        start = perf_counter()

        if not self.decompose_disjoint:
            return self._solve_single(problem, stop_at_first=stop_at_first, log_tag="")

        # Ask Problem to split itself
        subs = tuple(problem.split_disjoint(rebuild_mass_poset=self.use_poset_pruning))
        if len(subs) <= 1:
            return self._solve_single(problem, stop_at_first=stop_at_first, log_tag="")

        # order components
        subs_list = list(subs)
        if self.decompose_order == "large_first":
            subs_list.sort(
                key=lambda p: (-len(p.letters), -len(p.reactions), tuple(p.letters))
            )
        else:
            subs_list.sort(
                key=lambda p: (len(p.letters), len(p.reactions), tuple(p.letters))
            )

        logger.info(
            "Disjoint decomposition: %d component(s) | order=%s | sizes=%s",
            len(subs_list),
            self.decompose_order,
            [(len(p.letters), len(p.reactions)) for p in subs_list],
        )

        # global pool availability (preserve all-different across components)
        all_pool: Set[str] = set(problem.fpool.keys())
        solutions: List[Dict[str, str]] = []

        # cache: (component letters tuple, frozenset(available_pool)) -> list[assignment_dict]
        cache: Dict[Tuple[Tuple[str, ...], frozenset], List[Dict[str, str]]] = {}

        def restrict_pool(p: Problem, allowed: Iterable[str]) -> Problem:
            # prefer Problem.with_fpool_keys if you added it
            if hasattr(p, "with_fpool_keys"):
                return p.with_fpool_keys(allowed)  # type: ignore[attr-defined]
            # fallback (should not be needed if you implemented with_fpool_keys)
            allowed_set = set(allowed)
            sub_fpool = {k: v for k, v in p.fpool.items() if k in allowed_set}
            return Problem(
                letters=p.letters,
                reactions=p.reactions,
                fpool=sub_fpool,
                spool=p.spool,
                tpool=p.tpool,
                symmetry_orbits=p.symmetry_orbits,
                mass_poset=p.mass_poset,
            )

        def solve_component(
            comp: Problem, available: Set[str], idx: int
        ) -> List[Dict[str, str]]:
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
                comp2, stop_at_first=False, log_tag=f"[comp{idx}] "
            )
            sols = list(res.solutions)

            logger.info(
                "[decomp] done comp=%d |sols|=%d (under avail=%d)",
                idx,
                len(sols),
                len(available),
            )

            if self.decompose_cache:
                cache[key] = sols
            return sols

        def dfs(i: int, available: Set[str], partial: Dict[str, str]) -> bool:
            """
            Component-level DFS.
            Return True if we should stop early (stop_at_first).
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

            # iterate component assignments, update pool, recurse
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

                for k in sol.keys():
                    partial.pop(k, None)

            return False

        dfs(0, all_pool, {})
        elapsed = perf_counter() - start

        logger.info(
            "Finished BacktrackSolver (decomposed): %d solution(s) in %.3f s",
            len(solutions),
            elapsed,
        )

        info = {
            "solution_count": len(solutions),
            "decomposed": True,
            "n_components": len(subs_list),
            "component_sizes": [len(p.letters) for p in subs_list],
            "component_rxn_counts": [len(p.reactions) for p in subs_list],
        }

        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="backtrack",
            info=info,
        )

    # ------------------------------------------------------------------
    # Original solver logic (single component)
    # ------------------------------------------------------------------

    def _solve_single(
        self, problem: Problem, stop_at_first: bool = False, *, log_tag: str = ""
    ) -> SolveResult:
        start = perf_counter()
        logger.info("%sStarting BacktrackSolver (single)", log_tag)

        # IMPORTANT: reset symmetry per solve call (avoids cross-call leakage under decomposition)
        self.symmetry = None

        pool_names: List[str] = list(problem.fpool.keys())
        letters: List[str] = list(problem.letters)

        # Initial domain (will be overwritten by iterative_prune, but keep explicit and correct)
        domains: Dict[str, List[str]] = problem.domain().as_dict()

        # Global domain pruning
        pruner = DomainPruner(
            mass_pruning=self.use_mass_pruning, mass_decimals=self.mass_decimals
        )
        domains = pruner.iterative_prune(problem)
        logger.info(
            "%sInitial domain sizes after mass pruning: %s",
            log_tag,
            {L: len(domains[L]) for L in letters},
        )

        # poset pruning
        poset_pruner: Optional[PartialOrderPruner] = None
        if self.use_poset_pruning and getattr(problem, "mass_poset", None) is not None:
            poset_pruner = PartialOrderPruner(
                problem.mass_poset,
                mass_decimals=self.mass_decimals,
            )
            domains = poset_pruner.iterative_prune(
                problem,
                domains=domains,
                assigned=None,
                max_iters=self.poset_max_iters,
            )
            logger.info(
                "%sInitial domain sizes after poset pruning: %s",
                log_tag,
                {L: len(domains[L]) for L in letters},
            )

        # Unary prefilter
        for L in letters:
            new_domains: List[str] = []
            for cand in domains[L]:
                formula = problem.fpool[cand]
                ok = True
                from ..Chem.reaction import Reaction as _Reaction

                test_rxn = _Reaction(lhs=(ReactionTerm(1, L),), rhs=())
                for uc in self.unary_cons:
                    if not uc.check(test_rxn, {L: formula}):
                        ok = False
                        break
                if ok:
                    new_domains.append(cand)
            domains[L] = new_domains
            if not domains[L]:
                elapsed = perf_counter() - start
                return SolveResult(
                    [],
                    elapsed,
                    backend="backtrack",
                    info={"reason": f"empty domain {L}"},
                )

        # symmetry init
        symmetry_enabled = (
            self.use_symmetry_no_good
            or self.use_symmetry_dominance
            or self.use_symmetry_lex_leader
        )

        if symmetry_enabled:
            maybe_orbits = getattr(problem, "symmetry_orbits", None)
            if maybe_orbits:

                def value_key(cid: str):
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

        # range pruning precompute
        pool_C = {n: problem.fpool[n].count("C") for n in pool_names}
        pool_H = {n: problem.fpool[n].count("H") for n in pool_names}

        expanded_rxs = [(r.lhs_expanded, r.rhs_expanded, r) for r in problem.reactions]

        assigned: Dict[str, str] = {}
        solutions: List[Dict[str, str]] = []
        depth = 0

        def min_max_sum_C(letter_list: Sequence[str]) -> Tuple[int, int]:
            mn = mx = 0
            for L in letter_list:
                if L in assigned:
                    c = pool_C[assigned[L]]
                    mn += c
                    mx += c
                else:
                    vals = [pool_C[n] for n in domains[L]]
                    mn += min(vals)
                    mx += max(vals)
            return mn, mx

        def min_max_sum_H(letter_list: Sequence[str]) -> Tuple[int, int]:
            mn = mx = 0
            for L in letter_list:
                if L in assigned:
                    h = pool_H[assigned[L]]
                    mn += h
                    mx += h
                else:
                    vals = [pool_H[n] for n in domains[L]]
                    mn += min(vals)
                    mx += max(vals)
            return mn, mx

        def partial_ranges(lhs_letters: List[str], rhs_letters: List[str]) -> bool:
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
            unassigned = [L for L in letters if L not in assigned]
            if not unassigned:
                return None
            dom_obj = Domain({L: tuple(domains[L]) for L in letters})
            selector = LetterSelector(problem, dom_obj, use_frequency)
            return selector.next_letter(unassigned)

        def order_values(L: str) -> List[str]:
            score = {}
            for v in domains[L]:
                s = sum(1 for M in letters if M != L and v in domains[M])
                score[v] = s
            return sorted(domains[L], key=lambda v: score[v])

        def check_full_reaction(rxn: Reaction) -> bool:
            present = {t.letter for t in (*rxn.lhs, *rxn.rhs)}
            mapping = {L: problem.fpool[assigned[L]] for L in present}
            temp_mapping = {L: assigned[L] for L in present}

            map_rxn2temp = None
            for c in self.global_cons:
                is_temp = "temp" in getattr(c, "name", "").lower()
                if is_temp:
                    if not problem.tpool:
                        continue
                    if map_rxn2temp is None:
                        map_rxn2temp = rxn2temp(problem.reactions, problem.tpool)
                    if not c.check(rxn, temp_mapping, rxn2temp=map_rxn2temp):
                        return False
                else:
                    if not c.check(rxn, mapping):
                        return False
            return True

        def recurse() -> bool:
            nonlocal domains
            nonlocal depth
            depth += 1

            if len(assigned) == len(letters):
                logger.info(
                    "%s%sSolution found: %s", log_tag, "  " * (depth - 1), assigned
                )
                solutions.append(dict(assigned))
                depth -= 1
                return stop_at_first

            L = select_unassigned(self.use_frequency)
            if L is None:
                depth -= 1
                return False

            logger.debug(
                "%s%sSelect letter %s (domain=%d)",
                log_tag,
                "  " * (depth - 1),
                L,
                len(domains[L]),
            )

            for val in order_values(L):
                logger.debug("%s%sTry %s = %s", log_tag, "  " * (depth - 1), L, val)
                assigned[L] = val

                orig_domains = {M: domains[M][:] for M in letters}

                # forward check
                failed = False
                for M in letters:
                    if M == L:
                        continue
                    if val in domains[M]:
                        domains[M] = [x for x in domains[M] if x != val]
                        if not domains[M]:
                            failed = True
                            break

                if failed:
                    logger.debug(
                        "%s%sForward-check failed at %s = %s",
                        log_tag,
                        "  " * (depth - 1),
                        L,
                        val,
                    )
                    if self.symmetry is not None:
                        self.symmetry.post_failure(assigned, focus_letter=L)
                    for M in letters:
                        domains[M] = orig_domains[M]
                    assigned.pop(L, None)
                    continue

                # symmetry pre-branch pruning
                if self.symmetry is not None:
                    if not self.symmetry.pre_branch(domains, assigned, focus_letter=L):
                        if self.use_symmetry_no_good:
                            self.symmetry.post_failure(assigned, focus_letter=L)
                        for M in letters:
                            domains[M] = orig_domains[M]
                        assigned.pop(L, None)
                        continue

                    if any(M not in assigned and not domains[M] for M in letters):
                        if self.use_symmetry_no_good:
                            self.symmetry.post_failure(assigned, focus_letter=L)
                        for M in letters:
                            domains[M] = orig_domains[M]
                        assigned.pop(L, None)
                        continue

                # mass/pattern pruning
                domains = pruner.iterative_prune(
                    problem,
                    domains=domains,
                    assigned=assigned,
                    max_iters=5,
                )

                # poset pruning
                if poset_pruner is not None:
                    domains = poset_pruner.iterative_prune(
                        problem,
                        domains=domains,
                        assigned=assigned,
                        max_iters=self.poset_max_iters,
                    )

                # orbit-order pruning after tightening
                if self.symmetry is not None and self.use_symmetry_lex_leader:
                    self.symmetry.forward_prune_orbit_order(domains, assigned)

                # wipe-out check
                if any(M not in assigned and not domains[M] for M in letters):
                    logger.debug(
                        "%s%sWipe-out after pruning at %s = %s",
                        log_tag,
                        "  " * (depth - 1),
                        L,
                        val,
                    )
                    for M in letters:
                        domains[M] = orig_domains[M]
                    assigned.pop(L, None)
                    continue

                # constraints + recurse
                ok = True
                for lhs_list, rhs_list, rx in expanded_rxs:
                    letters_in_rx = set(lhs_list + rhs_list)
                    if L not in letters_in_rx:
                        continue

                    if all(letter in assigned for letter in letters_in_rx):
                        if not check_full_reaction(rx):
                            logger.debug(
                                "%s%sFull check failed in %s at %s = %s",
                                log_tag,
                                "  " * (depth - 1),
                                rx,
                                L,
                                val,
                            )
                            ok = False
                            break
                    else:
                        if self.use_range_pruning:
                            if not partial_ranges(lhs_list, rhs_list):
                                logger.debug(
                                    "%s%sRange prune failed in %s at %s = %s",
                                    log_tag,
                                    "  " * (depth - 1),
                                    rx,
                                    L,
                                    val,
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
                        "%s%sBacktrack %s = %s", log_tag, "  " * (depth - 1), L, val
                    )
                    if self.symmetry is not None and self.use_symmetry_no_good:
                        self.symmetry.post_failure(assigned, focus_letter=L)

                if self.symmetry is not None and self.use_symmetry_dominance:
                    self.symmetry.mark_done(assigned)

                for M in letters:
                    domains[M] = orig_domains[M]
                assigned.pop(L, None)

            depth -= 1
            return False

        recurse()
        elapsed = perf_counter() - start
        logger.info(
            "%sFinished BacktrackSolver (single): %d solution(s) in %.3f s",
            log_tag,
            len(solutions),
            elapsed,
        )

        info = {"solution_count": len(solutions)}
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
            info["poset_eq_classes"] = (
                len(problem.mass_poset.eq_classes)
                if problem.mass_poset is not None
                else 0
            )

        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="backtrack",
            info=info,
        )
