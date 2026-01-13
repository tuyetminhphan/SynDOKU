from __future__ import annotations

import logging
from time import perf_counter
from typing import Dict, List, Sequence, Tuple, Optional, Mapping

from .solver import SolveResult
from ..Opt.domain import Domain
from ..Opt.domain_pruner import DomainPruner
from ..Opt.letter_selector import LetterSelector
from ..Opt.problem import Problem
from ..Chem.reaction import Reaction, ReactionTerm
from ..Chem.template import rxn2temp
from ..Constraint.base import Constraint

from syndoku.Topo.hasse import PartialOrderPruner

logger = logging.getLogger("syndoku.backtrack")


class BacktrackSolver:
    def __init__(
        self,
        constraints: Sequence[Constraint],
        use_range_pruning: bool = True,
        use_frequency: bool = True,
        use_mass_pruning: bool = True,
        mass_decimals: int = 2,
        use_poset_pruning: bool = True,
        poset_max_iters: int = 3,
    ) -> None:
        self.constraints: Tuple[Constraint, ...] = tuple(constraints)
        self.use_range_pruning: bool = bool(use_range_pruning)
        self.use_frequency: bool = bool(use_frequency)
        self.use_mass_pruning: bool = bool(use_mass_pruning)
        self.mass_decimals: int = int(mass_decimals)

        self.use_poset_pruning: bool = bool(use_poset_pruning)
        self.poset_max_iters: int = int(poset_max_iters)

        self.unary_cons: List[Constraint] = [
            c for c in self.constraints
            if any(tag in getattr(c, "name", "").lower() for tag in ("required", "chx"))
        ]
        self.global_cons: List[Constraint] = [c for c in self.constraints if c not in self.unary_cons]

    def solve(self, problem: Problem, stop_at_first: bool = False) -> SolveResult:
        start = perf_counter()
        logger.info("Starting BacktrackSolver")

        pool_names: List[str] = list(problem.fpool.keys())
        letters: List[str] = list(problem.letters)

        domains: Dict[str, List[str]] = problem.domain()

        pruner = DomainPruner(mass_pruning=self.use_mass_pruning, mass_decimals=self.mass_decimals)
        domains = pruner.iterative_prune(problem)

        # NEW: poset pruner (built from problem.mass_poset)
        poset_pruner: Optional[PartialOrderPruner] = None
        if self.use_poset_pruning and problem.mass_poset is not None:
            poset_pruner = PartialOrderPruner(problem.mass_poset, mass_decimals=self.mass_decimals)
            domains = poset_pruner.iterative_prune(problem, domains, assigned=None, max_iters=self.poset_max_iters)

        logger.info("Initial domain sizes: %s", {L: len(domains[L]) for L in letters})

        # Unary prefilter (unchanged)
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
                return SolveResult([], elapsed, backend="backtrack", info={"reason": f"empty domain {L}"})

        assigned: Dict[str, str] = {}
        solutions: List[Dict[str, str]] = []
        depth = 0

        expanded_rxs = [(r.lhs_expanded, r.rhs_expanded, r) for r in problem.reactions]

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
                logger.info("%sSolution found: %s", "  " * (depth - 1), assigned)
                solutions.append(dict(assigned))
                depth -= 1
                return stop_at_first

            L = select_unassigned(self.use_frequency)
            if L is None:
                depth -= 1
                return False

            for val in order_values(L):
                assigned[L] = val
                orig_domains = {M: domains[M][:] for M in letters}

                # one-to-one forward-check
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
                    for M in letters:
                        domains[M] = orig_domains[M]
                    assigned.pop(L, None)
                    continue

                # DomainPruner (your existing pruning)
                domains = pruner.iterative_prune(problem, domains=domains, assigned=assigned, max_iters=5)

                # NEW: poset pruning after each local prune
                if poset_pruner is not None:
                    domains = poset_pruner.iterative_prune(
                        problem,
                        domains,
                        assigned=assigned,
                        max_iters=self.poset_max_iters,
                    )

                # wipe-out check
                if any(M not in assigned and not domains[M] for M in letters):
                    for M in letters:
                        domains[M] = orig_domains[M]
                    assigned.pop(L, None)
                    continue

                # constraint checks + recursion (unchanged)
                ok = True
                for lhs_list, rhs_list, rx in expanded_rxs:
                    letters_in_rx = set(lhs_list + rhs_list)
                    if L not in letters_in_rx:
                        continue

                    if all(letter in assigned for letter in letters_in_rx):
                        if not check_full_reaction(rx):
                            ok = False
                            break
                    else:
                        # keep your cheap range pruning if you want; poset is separate
                        if self.use_range_pruning:
                            pass

                if ok:
                    stop = recurse()
                    if stop:
                        depth -= 1
                        return True

                for M in letters:
                    domains[M] = orig_domains[M]
                assigned.pop(L, None)

            depth -= 1
            return False

        recurse()
        elapsed = perf_counter() - start
        logger.info("Finished BacktrackSolver: %d solution(s) in %.3f s", len(solutions), elapsed)

        return SolveResult(
            solutions=solutions,
            elapsed_sec=elapsed,
            backend="backtrack",
            info={"count": len(solutions)},
        )
