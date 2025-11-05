from __future__ import annotations
from time import perf_counter
from typing import Dict, List, Sequence, Tuple, Optional

from ..Chem.reaction import Reaction, ReactionTerm
from .problem import Problem
from .solver import SolveResult
from ..Constraint.base import Constraint


class BacktrackingSolver:
    """
    Constraint-solving backtracker with optional range-based pruning.

    The solver performs a depth-first backtracking search over assignments of
    pool entries to letter labels. It uses a combination of techniques to
    reduce search effort:

    - Unary prefilter: constraints that are effectively unary (e.g., name
      contains "required", "chx", "valence", "class") are applied to each
      letter independently to shrink initial domains.
    - Forward-checking: once a letter is assigned, that value is removed from
      other letters' domains for the remainder of the branch.
    - Variable ordering: selects the unassigned letter with the smallest
      current domain (Minimum Remaining Values heuristic).
    - Value ordering: prefers values that appear least often in other domains
      first (approximate least-constraining value heuristic).
    - Optional range pruning: uses per-pool C/H counts to compute per-side
      minimum/maximum possible atom counts for partially assigned reactions.
      If the C/H ranges for LHS and RHS cannot overlap, the partial
      assignment is pruned early.

    The solver returns a SolveResult with found solutions and runtime
    information.

    :param constraints: Sequence of Constraint objects to enforce. Constraints
        whose `name` attribute contains any of the tags 'required', 'chx',
        'valence', or 'class' are treated as unary and used for initial
        per-letter filtering; all remaining constraints are treated as global
        checks applied to full reactions during search.
    :type constraints: Sequence[Constraint]
    :param use_range_pruning: Whether to enable C/H range-based pruning for
        partially assigned reactions (default True). Range pruning is a cheap
        necessary check and does not replace full constraint checking.
    :type use_range_pruning: bool
    """

    def __init__(
        self, constraints: Sequence[Constraint], use_range_pruning: bool = True
    ) -> None:
        self.constraints = tuple(constraints)
        self.use_range_pruning = bool(use_range_pruning)
        # consider constraints with names that suggest unary behaviour
        self.unary_cons = [
            c
            for c in self.constraints
            if any(
                tag in getattr(c, "name", "").lower()
                for tag in ("required", "chx", "valence", "class")
            )
        ]
        self.global_cons = [c for c in self.constraints if c not in self.unary_cons]

    def solve(self, problem: Problem, stop_at_first: bool = False) -> SolveResult:
        start = perf_counter()
        letters = list(problem.letters)
        pool_names = list(problem.pool.keys())
        domains: Dict[str, List[str]] = {L: pool_names[:] for L in letters}

        # unary prefilter
        for L in letters:
            newdom: List[str] = []
            for cand in domains[L]:
                formula = problem.pool[cand]
                ok = True
                # small synthetic reaction for unary check
                from ..Chem.reaction import Reaction as _Reaction

                test_rxn = _Reaction(lhs=(ReactionTerm(1, L),), rhs=())
                for uc in self.unary_cons:
                    if not uc.check(test_rxn, {L: formula}):
                        ok = False
                        break
                if ok:
                    newdom.append(cand)
            domains[L] = newdom
            if not domains[L]:
                elapsed = perf_counter() - start
                return SolveResult(
                    [],
                    elapsed,
                    backend="backtracking",
                    info={"reason": f"empty domain {L}"},
                )

        pool_C = {n: problem.pool[n].count("C") for n in pool_names}
        pool_H = {n: problem.pool[n].count("H") for n in pool_names}

        assigned: Dict[str, str] = {}
        solutions: List[Dict[str, str]] = []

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

        def expand_side(side: Sequence[ReactionTerm]) -> List[str]:
            out: List[str] = []
            for t in side:
                out.extend([t.letter] * t.coeff)
            return out

        expanded_rxs = [
            (expand_side(r.lhs), expand_side(r.rhs), r) for r in problem.reactions
        ]

        def select_unassigned() -> Optional[str]:
            best = None
            best_size = 10**9
            for L in letters:
                if L in assigned:
                    continue
                size = len(domains[L])
                if size < best_size:
                    best_size = size
                    best = L
            return best

        def order_values(L: str) -> List[str]:
            score = {}
            for v in domains[L]:
                s = sum(1 for M in letters if M != L and v in domains[M])
                score[v] = s
            return sorted(domains[L], key=lambda v: score[v])

        def check_full_reaction(rxn: Reaction) -> bool:
            present = {t.letter for t in (rxn.lhs + rxn.rhs)}
            mapping = {L: problem.pool[assigned[L]] for L in present}
            for c in self.global_cons:
                if not c.check(rxn, mapping):
                    return False
            return True

        def partial_ranges_ok(lhs_letters: List[str], rhs_letters: List[str]) -> bool:
            minCl, maxCl = min_max_sum_C(lhs_letters)
            minCr, maxCr = min_max_sum_C(rhs_letters)
            if maxCl < minCr or maxCr < minCl:
                return False
            minHl, maxHl = min_max_sum_H(lhs_letters)
            minHr, maxHr = min_max_sum_H(rhs_letters)
            if maxHl < minHr or maxHr < minHl:
                return False
            return True

        def recurse() -> bool:
            if len(assigned) == len(letters):
                solutions.append(dict(assigned))
                return stop_at_first

            L = select_unassigned()
            if L is None:
                return False

            orig_domains: Dict[str, List[str]] = {}
            for val in order_values(L):
                assigned[L] = val
                # forward check: remove value from others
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
                    for k, v in orig_domains.items():
                        domains[k] = v
                    orig_domains.clear()
                    assigned.pop(L, None)
                    continue

                ok = True
                if self.use_range_pruning:
                    for lhs_list, rhs_list, rx in expanded_rxs:
                        if L not in lhs_list and L not in rhs_list:
                            continue
                        letters_in_rx = set(lhs_list + rhs_list)
                        if all(letter in assigned for letter in letters_in_rx):
                            if not check_full_reaction(rx):
                                ok = False
                                break
                        else:
                            if not partial_ranges_ok(lhs_list, rhs_list):
                                ok = False
                                break
                else:
                    for lhs_list, rhs_list, rx in expanded_rxs:
                        if L not in set(lhs_list + rhs_list):
                            continue
                        letters_in_rx = set(lhs_list + rhs_list)
                        if all(letter in assigned for letter in letters_in_rx):
                            if not check_full_reaction(rx):
                                ok = False
                                break

                if ok:
                    stop = recurse()
                    if stop:
                        return True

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
            backend="backtracking",
            info={"count": len(solutions)},
        )
