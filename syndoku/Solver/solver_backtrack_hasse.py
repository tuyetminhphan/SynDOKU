from __future__ import annotations

import logging
from time import perf_counter
from typing import Dict, List, Sequence, Tuple, Optional

from .solver import SolveResult
from ..Domain.domain import Domain
from ..Domain.domain_pruner import DomainPruner
from ..Archive.letter_selector_old import LetterSelector
from ..Opt.problem import Problem
from ..Chem.reaction import Reaction, ReactionTerm
from ..TempConstraint.applicability import rxn2temp
from ..Constraint.base import Constraint
from ..Symmetry import SymmetryBreaking
from ..Topo.hasse import PartialOrderPruner

logger = logging.getLogger("syndoku.backtrack")


class BacktrackSolver:
    """
    Constraint-solving backtracker with optional range-based pruning.

    The solver performs a depth-first backtracking search over assignments of
    pool entries to letter labels. It uses a combination of techniques to
    reduce search effort:

    - Unary prefilter: constraints that are effectively unary (e.g., name
      contains "required", "chx") are applied to each letter independently
      to shrink initial domains.
    - Variable ordering: selects the unassigned letter with the smallest
      current domain (Minimum Remaining Values heuristic), breaking ties by
      descending frequency in the reaction network and then alphabetically.
    - Value ordering: prefers values that appear least often in other domains
      first (approximate least-constraining value heuristic).
    - Forward-checking: once a letter is assigned, that value is removed from
      other letters' domains for the remainder of the branch.
    - Optional range pruning: uses per-pool C/H counts to compute per-side
      minimum/maximum possible atom counts for partially assigned reactions.
      If the C/H ranges for LHS and RHS cannot overlap, the partial
      assignment is pruned early.
    - Optional symmetry breaking:
        * SBDS no-good learning (use_symmetry_no_good)
        * SBDD dominance pruning (use_symmetry_dominance)
        * Lex-leader / orbit-order pruning (use_symmetry_lex_leader)
    - Optional poset pruning: uses a partial order on mass to prune domains.

    :param constraints: Sequence of Constraint objects to enforce. Constraints
        whose `name` attribute contains any of the tags 'required', 'chx', are
        treated as unary and used for initial per-letter filtering; all remaining
        constraints are treated as global checks applied to full reactions.
    :type constraints: Sequence[Constraint]
    :param use_range_pruning: Whether to enable C/H range-based pruning for
        partially assigned reactions (default True). Range pruning is a cheap
        necessary check and does not replace full constraint checking.
    :type use_range_pruning: bool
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

        # Consider constraints with names that suggest unary behaviour.
        self.unary_cons: List[Constraint] = [
            c
            for c in self.constraints
            if any(tag in getattr(c, "name", "").lower() for tag in ("required", "chx"))
        ]
        self.global_cons: List[Constraint] = [
            c for c in self.constraints if c not in self.unary_cons
        ]

    def solve(self, problem: Problem, stop_at_first: bool = False) -> SolveResult:
        """
        Solve the assignment problem using backtracking.

        :param problem: Problem instance containing `letters`, `pool`
            (mapping pool-name -> HillFormula), and `reactions` (tuple of
            Reaction objects).
        :type problem: Problem
        :param stop_at_first: If True, stop search after finding the first solution.
            Otherwise, collect all solutions.
        :type stop_at_first: bool

        :returns: SolveResult containing solutions, elapsed time and metadata.
        :rtype: SolveResult
        """
        start = perf_counter()
        logger.info("Starting BacktrackSolver")

        pool_names: List[str] = list(problem.fpool.keys())
        letters: List[str] = list(problem.letters)

        # Initial domain: letter -> list of candidate pool names
        domains: Dict[str, List[str]] = problem.domain()

        # Global domain pruning
        pruner = DomainPruner(
            mass_pruning=self.use_mass_pruning, mass_decimals=self.mass_decimals
        )
        domains = pruner.iterative_prune(problem)
        logger.info(
            "Initial domain sizes after mass pruning: %s",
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
                "Initial domain sizes after poset pruning: %s",
                {L: len(domains[L]) for L in letters},
            )

        # Unary prefilter: apply unary-like constraints to each letter separately
        for L in letters:
            new_domains: List[str] = []
            for cand in domains[L]:
                formula = problem.fpool[cand]
                ok = True
                # small synthetic reaction for unary check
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

        # initialize symmetry breaker (if user provided orbits)
        # Expect: problem.symmetry_orbits = [{"A","B"}, ...]  (letter-only)
        symmetry_enabled = (
            self.use_symmetry_no_good
            or self.use_symmetry_dominance
            or self.use_symmetry_lex_leader
        )

        if symmetry_enabled:
            maybe_orbits = getattr(problem, "symmetry_orbits", None)
            if maybe_orbits:

                def value_key(cid: str):
                    # strict total order; uses mass if possible, else string id
                    try:
                        return (float(problem.fpool[cid].monoisotopic_mass()), cid)
                    except Exception:
                        return (cid,)

                self.symmetry = SymmetryBreaking.from_orbits(
                    maybe_orbits,
                    domains_at_init=domains,  # safety gate
                    value_key=value_key,
                    enforce_orbit_order=self.use_symmetry_lex_leader,
                    sbds_enabled=self.use_symmetry_no_good,
                    sbdd_enabled=self.use_symmetry_dominance,
                    require_equal_init_domains=True,  # prevents over-pruning
                )
                logger.info(
                    "Symmetry enabled with %d orbit(s) | SBDS=%s SBDD=%s LEX=%s",
                    len(maybe_orbits),
                    self.use_symmetry_no_good,
                    self.use_symmetry_dominance,
                    self.use_symmetry_lex_leader,
                )

        # Precompute element counts per pool entry for cheap range pruning.
        pool_C = {n: problem.fpool[n].count("C") for n in pool_names}
        pool_H = {n: problem.fpool[n].count("H") for n in pool_names}

        expanded_rxs = [(r.lhs_expanded, r.rhs_expanded, r) for r in problem.reactions]

        assigned: Dict[str, str] = {}
        solutions: List[Dict[str, str]] = []
        depth = 0

        def min_max_sum_C(letter_list: Sequence[str]) -> Tuple[int, int]:
            """
            Compute minimal and maximal possible total C-count for the given letters
            under the current (partially assigned) domains.
            """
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
            """
            Compute minimal and maximal possible total H-count for the given letters
            under the current domains / assignments.
            """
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
            """
            Cheap necessary check using C/H min/max ranges for partially assigned reactions.
            """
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
            """
            Select the next unassigned letter using MRV + frequency heuristic.
            """
            unassigned = [L for L in letters if L not in assigned]
            if not unassigned:
                return None

            # Rebuild a Domain reflecting the current (possibly pruned) domains
            dom_obj = Domain({L: tuple(domains[L]) for L in letters})
            selector = LetterSelector(problem, dom_obj, use_frequency)
            return selector.next_letter(unassigned)

        def order_values(L: str) -> List[str]:
            """
            Order candidate values for letter `L`. Prefer values that appear less
            often in other domains (approximate least-constraining heuristic).
            """
            score = {}
            for v in domains[L]:
                s = sum(1 for M in letters if M != L and v in domains[M])
                score[v] = s
            return sorted(domains[L], key=lambda v: score[v])

        def check_full_reaction(rxn: Reaction) -> bool:
            """
            Evaluate all global constraints for a fully-instantiated reaction.
            """

            present = {t.letter for t in (*rxn.lhs, *rxn.rhs)}
            mapping = {
                L: problem.fpool[assigned[L]] for L in present
            }  # letter -> HillFormula
            temp_mapping = {
                L: assigned[L] for L in present
            }  # letter -> SMILES (fpool keys)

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
            """
            Inner recursive backtracking routine.
            """
            nonlocal domains
            nonlocal depth
            depth += 1

            if len(assigned) == len(letters):
                logger.info("%sSolution found: %s", "  " * (depth - 1), assigned)
                solutions.append(dict(assigned))
                depth -= 1
                return stop_at_first

            L = select_unassigned(self.use_frequency)
            logger.debug(
                "%sSelect letter %s (domain=%d)",
                "  " * (depth - 1),
                L,
                len(domains[L]),
            )
            if L is None:
                depth -= 1
                return False

            # orig_domains stores original domains modified during forward-check

            for val in order_values(L):
                logger.debug(
                    "%sTry %s = %s",
                    "  " * (depth - 1),
                    L,
                    val,
                )

                assigned[L] = val

                # snapshot domains
                orig_domains = {M: domains[M][:] for M in letters}

                # forward check: remove chosen value from other domains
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
                        "%sForward-check failed at %s = %s",
                        "  " * (depth - 1),
                        L,
                        val,
                    )
                    # SBDS can learn from this failure (if enabled)
                    if self.symmetry is not None:
                        self.symmetry.post_failure(assigned, focus_letter=L)
                    # restore forward-check domains
                    for M in letters:
                        domains[M] = orig_domains[M]
                    assigned.pop(L, None)
                    continue

                # symmetry pre-branch pruning: SBDS nogoods, orbit-order, SBDD dominance
                if self.symmetry is not None:
                    if not self.symmetry.pre_branch(domains, assigned, focus_letter=L):
                        if self.use_symmetry_no_good:
                            self.symmetry.post_failure(assigned, focus_letter=L)
                        for M in letters:
                            domains[M] = orig_domains[M]
                        assigned.pop(L, None)
                        continue

                    # wipe-out after symmetry orbit-order pruning
                    if any(M not in assigned and not domains[M] for M in letters):
                        if self.use_symmetry_no_good:
                            self.symmetry.post_failure(assigned, focus_letter=L)
                        for M in letters:
                            domains[M] = orig_domains[M]
                        assigned.pop(L, None)
                        continue

                # unified pattern + mass pruning
                domains = pruner.iterative_prune(
                    problem,
                    domains=domains,
                    assigned=assigned,
                    max_iters=5,
                )

                # poset pruning in-branch
                if poset_pruner is not None:
                    domains = poset_pruner.iterative_prune(
                        problem,
                        domains=domains,
                        assigned=assigned,
                        max_iters=self.poset_max_iters,
                    )

                # optional: re-apply orbit-order pruning after domain tightening
                if self.symmetry is not None and self.use_symmetry_lex_leader:
                    self.symmetry.forward_prune_orbit_order(domains, assigned)

                # wipe-out check
                if any(M not in assigned and not domains[M] for M in letters):
                    logger.debug(
                        "%sWipe-out after pruning at %s = %s",
                        "  " * (depth - 1),
                        L,
                        val,
                    )
                    for M in letters:
                        domains[M] = orig_domains[M]
                    assigned.pop(L, None)
                    continue

                # Constraint checks + recursion
                ok = True
                for lhs_list, rhs_list, rx in expanded_rxs:
                    letters_in_rx = set(lhs_list + rhs_list)
                    # Only consider reactions that actually involve the freshly assigned letter L
                    if L not in letters_in_rx:
                        continue

                    # Fully instantiated reaction → run full global checks
                    if all(letter in assigned for letter in letters_in_rx):
                        if not check_full_reaction(rx):
                            logger.debug(
                                "%sFull check failed in %s at %s = %s",
                                "  " * (depth - 1),
                                rx,
                                L,
                                val,
                            )
                            ok = False
                            break
                    else:
                        # Partially instantiated reaction → optionally run cheap range pruning
                        if self.use_range_pruning:
                            if not partial_ranges(lhs_list, rhs_list):
                                logger.debug(
                                    "%sRange prune failed in %s at %s = %s",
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
                        "%sBacktrack %s = %s",
                        "  " * (depth - 1),
                        L,
                        val,
                    )
                    # learn symmetric nogood for failing branch
                    if self.symmetry is not None and self.use_symmetry_no_good:
                        self.symmetry.post_failure(assigned, focus_letter=L)

                # dominance state is "done" after exploring this subtree
                if self.symmetry is not None and self.use_symmetry_dominance:
                    self.symmetry.mark_done(assigned)

                # restore domains and unassign L for next candidate
                for M in letters:
                    domains[M] = orig_domains[M]
                assigned.pop(L, None)

            depth -= 1
            return False

        recurse()
        elapsed = perf_counter() - start
        logger.info(
            "Finished BacktrackSolver: %d solution(s) in %.3f s | Solutions: %s",
            len(solutions),
            elapsed,
            solutions,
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
