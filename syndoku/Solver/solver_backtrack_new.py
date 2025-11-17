from __future__ import annotations
from time import perf_counter
from typing import Dict, List, Sequence, Tuple, Optional
from collections import Counter

from .domain import Domain
from .domain_pruner import DomainPruner
from .letter_selector import LetterSelector
from .problem import Problem
from .solver import SolveResult
from ..Chem.reaction import Reaction, ReactionTerm
from ..Constraint.base import Constraint

# <<< NEW: import MechanisticConstraint + MechanisticRuleSet + RuleSearcher
from ..Rule.rule_constraint import MechanisticConstraint
from ..Rule.rule_searcher import RuleSearcher
from ..Rule.rule import MechanisticRuleSet


class BacktrackSolver:
    """
    Constraint-solving backtracker with optional range-based pruning
    and optional mechanistic rule-based pruning.
    """

    def __init__(
        self,
        constraints: Sequence[Constraint],
        use_range_pruning: bool = True,
        use_frequency: bool = True,
        mechanistic_rules: Optional[MechanisticRuleSet] = None,   # <<< NEW
        rule_searcher: Optional[RuleSearcher] = None,             # <<< NEW (optional hook)
    ) -> None:
        self.constraints: Tuple[Constraint, ...] = tuple(constraints)
        self.use_range_pruning: bool = bool(use_range_pruning)
        self.use_frequency: bool = bool(use_frequency)

        # <<< NEW: store rule set + rule searcher
        self.mechanistic_rules: Optional[MechanisticRuleSet] = mechanistic_rules
        self.rule_searcher: Optional[RuleSearcher] = rule_searcher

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
        """
        start = perf_counter()

        pool_names: List[str] = list(problem.fpool.keys())
        letters: List[str] = list(problem.letters)

        # domains: letter -> list of candidate pool names
        domains: Dict[str, List[str]] = problem.domain()

        # DomainPruner
        pruner = DomainPruner()
        domain_pruned = pruner.iterative_prune(problem)
        domains = domain_pruned.as_dict()

        # <<< NEW: construct a MechanisticConstraint wrapper, if rules are provided.
        # We pass a dummy Domain here; we will replace its internal mapping
        # on each recursive step from `domains`.
        mech_constraint: Optional[MechanisticConstraint] = None
        if self.mechanistic_rules is not None:
            # Domain takes mapping letter -> tuple(values)
            dom_obj = Domain({L: tuple(domains[L]) for L in letters})
            mech_constraint = MechanisticConstraint(
                problem=problem,
                domain=dom_obj,
                rules=self.mechanistic_rules,
                spool=problem.spool,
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

        # Precompute element counts per pool entry for cheap range pruning.
        pool_C = {n: problem.fpool[n].count("C") for n in pool_names}
        pool_H = {n: problem.fpool[n].count("H") for n in pool_names}

        assigned: Dict[str, str] = {}
        solutions: List[Dict[str, str]] = []

        # ----------------- helper functions (unchanged) ----------------- #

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

        def expand_side(side: Sequence[ReactionTerm]) -> List[str]:
            out: List[str] = []
            for t in side:
                out.extend([t.letter] * t.coeff)
            return out

        expanded_rxs = [
            (expand_side(r.lhs), expand_side(r.rhs), r) for r in problem.reactions
        ]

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
            present = {t.letter for t in (rxn.lhs + rxn.rhs)}
            mapping = {L: problem.fpool[assigned[L]] for L in present}
            for c in self.global_cons:
                if not c.check(rxn, mapping):
                    return False
            return True

        # ----------------- recursion with mechanistic pruning ----------------- #

        def recurse() -> bool:
            """
            Inner recursive backtracking routine.
            """
            nonlocal mech_constraint, domains

            if len(assigned) == len(letters):
                solutions.append(dict(assigned))
                return stop_at_first

            L = select_unassigned(self.use_frequency)
            if L is None:
                return False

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
                    for k, v in orig_domains.items():
                        domains[k] = v
                    orig_domains.clear()
                    assigned.pop(L, None)
                    continue

                # <<< NEW: mechanistic domain pruning (if configured)
                if mech_constraint is not None:
                    # Re-sync the Domain inside MechanisticConstraint with current `domains`
                    mech_constraint.domain = Domain(
                        {LL: tuple(domains[LL]) for LL in letters}
                    )
                    changed = mech_constraint.prune_all()

                    # Push pruned domains back into our local `domains` dict.
                    new_dom_dict = mech_constraint.domain.as_dict()
                    domains = {L0: list(v) for L0, v in new_dom_dict.items()}

                    # If any letter now has empty domain, this branch is dead.
                    if any(not domains[LL] for LL in letters):
                        ok = False
                    else:
                        ok = True
                else:
                    ok = True

                # If still OK, check reactions (range + global constraints)
                if ok:
                    for lhs_list, rhs_list, rx in expanded_rxs:
                        letters_in_rx = set(lhs_list + rhs_list)
                        if L not in letters_in_rx:
                            continue

                        if all(letter in assigned for letter in letters_in_rx):
                            if not check_full_reaction(rx):
                                ok = False
                                break
                            continue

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
