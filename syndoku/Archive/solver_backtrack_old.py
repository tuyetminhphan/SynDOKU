from __future__ import annotations

import logging
from time import perf_counter
from typing import Dict, List, Sequence, Tuple, Optional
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

    :param constraints: Sequence of Constraint objects to enforce. Constraints
        whose `name` attribute contains any of the tags 'required', 'chx', are
        treated as unary and used for initial per-letter filtering; all remaining
        constraints are treated as global checks applied to full reactions.
    :type constraints: Sequence[Constraint]
    :param use_range_pruning: Whether to enable C/H range-based pruning for
        partially assigned reactions (default True). Range pruning is a cheap
        necessary check and does not replace full constraint checking.
    :type use_range_pruning: bool
    :param prefer_singletons: If True (default), prefer assigning letters that
        occur in singleton reactions before MRV; if False, use pure MRV.
    :type prefer_singletons: bool
    """

    def __init__(
        self,
        constraints: Sequence[Constraint],
        use_range_pruning: bool = True,
        use_frequency: bool = True,
        use_mass_pruning: bool = True,
    ) -> None:
        self.constraints: Tuple[Constraint, ...] = tuple(constraints)
        self.use_range_pruning: bool = bool(use_range_pruning)
        self.use_frequency: bool = bool(use_frequency)
        self.use_mass_pruning: bool = bool(use_mass_pruning)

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

        pool_names: List[str] = list(problem.fpool.keys())
        letters: List[str] = list(problem.letters)

        # domains: letter -> list of candidate pool names
        domains: Dict[str, List[str]] = problem.domain()

        # Initial domain: letter -> list of candidate pool names
        domains: Dict[str, List[str]] = problem.domain()

        # Global domain pruning
        pruner = DomainPruner(
            mass_pruning=self.use_mass_pruning,
        )
        domains = pruner.iterative_prune(problem)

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
        # Precompute element counts per pool entry for cheap range pruning.
        pool_C = {n: problem.fpool[n].count("C") for n in pool_names}
        pool_H = {n: problem.fpool[n].count("H") for n in pool_names}

        expanded_rxs = [(r.lhs_expanded, r.rhs_expanded, r) for r in problem.reactions]

        assigned: Dict[str, str] = {}
        solutions: List[Dict[str, str]] = []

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
            if len(assigned) == len(letters):
                solutions.append(dict(assigned))
                return stop_at_first

            L = select_unassigned(self.use_frequency)
            if L is None:
                return False

            # orig_domains stores original domains modified during forward-check
            orig_domains: Dict[str, List[str]] = {}
            for val in order_values(L):
                assigned[L] = val
                # forward check: remove chosen value from other domains
                failed = False
                for M in letters:
                    if M == L:
                        continue
                    if val in domains[M]:
                        if M not in orig_domains:
                            orig_domains[M] = domains[M][:]
                        domains[M] = [x for x in domains[M] if x != val]
                        if not domains[M]:
                            failed = True
                            break
                if failed:
                    # restore and continue with next value
                    for k, v in orig_domains.items():
                        domains[k] = v
                    orig_domains.clear()
                    assigned.pop(L, None)
                    continue

                ok = True
                for lhs_list, rhs_list, rx in expanded_rxs:
                    letters_in_rx = set(lhs_list + rhs_list)
                    # Only consider reactions that actually involve the freshly assigned letter L
                    if L not in letters_in_rx:
                        continue

                    # Fully instantiated reaction → run full global checks
                    if all(letter in assigned for letter in letters_in_rx):
                        if not check_full_reaction(rx):
                            ok = False
                            break
                        continue  # nothing else to do for fully assigned reactions

                    # Partially instantiated reaction → optionally run cheap range pruning
                    if self.use_range_pruning:
                        if not partial_ranges(lhs_list, rhs_list):
                            ok = False
                            break

                if ok:
                    stop = recurse()
                    if stop:
                        return True

                # restore domains and unassign L for next candidate
                for k, v in orig_domains.items():
                    domains[k] = v
                orig_domains.clear()
                assigned.pop(L, None)

            return False

        recurse()
        elapsed = perf_counter() - start
        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="backtrack",
            info={"count": len(solutions)},
        )
