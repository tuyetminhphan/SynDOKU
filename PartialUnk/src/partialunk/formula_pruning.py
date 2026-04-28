from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from .chem import formula_counter
from .model import Problem, ReactionSpec

logger = logging.getLogger("partialunk.formula_pruning")

Formula = Tuple[Tuple[str, int], ...]


def _to_counter(formula: Formula) -> Dict[str, int]:
    return dict(formula)


def _clean(counter: Mapping[str, int]) -> Formula:
    return tuple(sorted((k, int(v)) for k, v in counter.items() if v))


@lru_cache(maxsize=500_000)
def add_formula(a: Formula, b: Formula) -> Formula:
    out: Dict[str, int] = dict(a)
    for k, v in b:
        out[k] = out.get(k, 0) + int(v)
    return _clean(out)


@lru_cache(maxsize=500_000)
def sub_formula(a: Formula, b: Formula) -> Formula | None:
    out: Dict[str, int] = dict(a)
    for k, v in b:
        nv = out.get(k, 0) - int(v)
        if nv < 0:
            return None
        out[k] = nv
    return _clean(out)


def sum_formulae(values: Sequence[Formula]) -> Formula:
    total: Formula = ()
    for f in values:
        total = add_formula(total, f)
    return total


def side_sum_formulas(formula_domains: Sequence[Set[Formula]], *, max_sums: int = 200_000) -> Set[Formula]:
    """Return possible formula sums for one reaction side.

    The implementation is dynamic over formula domains, not molecule domains.
    This is much cheaper for carbohydrate/formose pools because many structures
    share formulas.
    """
    sums: Set[Formula] = {()}
    for domain in formula_domains:
        new: Set[Formula] = set()
        for base in sums:
            for f in domain:
                new.add(add_formula(base, f))
                if len(new) >= max_sums:
                    # The pruner remains sound if we stop pruning this reaction,
                    # but returning a truncated set would be unsound. Signal by
                    # returning an empty sentinel handled by caller?  Simpler:
                    # return all currently known and let caller skip if too big.
                    return set()
        sums = new
    return sums


@dataclass
class FormulaPruneEvent:
    kind: str
    reaction: str
    letter: str | None = None
    before: int | None = None
    after: int | None = None
    removed_preview: List[str] | None = None
    detail: str | None = None

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "kind": self.kind,
            "reaction": self.reaction,
        }
        if self.letter is not None:
            out["letter"] = self.letter
        if self.before is not None:
            out["before"] = self.before
        if self.after is not None:
            out["after"] = self.after
        if self.removed_preview is not None:
            out["removed_preview"] = self.removed_preview
        if self.detail is not None:
            out["detail"] = self.detail
        return out


class FormulaBalancePruner:
    """Domain-level pruning from atom-balance equations.

    For every abstract reaction, the pruner enforces

        sum(formula(lhs molecules)) == sum(formula(rhs molecules))

    as a generalized arc-consistency approximation.  It is exact for the common
    SynDOKU/Formose cases where each side has one or two species, and still
    provides conservative pruning for larger arities.

    This pruner is independent of the reaction-rule backend.  It is therefore a
    cheap precondition before expensive SynReactor calls.
    """

    def __init__(self, problem: Problem, *, max_side_formula_sums: int = 200_000):
        self.problem = problem
        self.max_side_formula_sums = max_side_formula_sums
        all_values = set(problem.pool)
        self.value_formula: Dict[str, Formula] = {v: formula_counter(v) for v in all_values}

    def _formula_domain(self, values: Iterable[str]) -> Set[Formula]:
        return {self.value_formula.setdefault(v, formula_counter(v)) for v in values if not v.startswith("__")}

    def prune_once(self, domains: Dict[str, Set[str]]) -> Tuple[bool, bool, List[FormulaPruneEvent]]:
        changed = False
        events: List[FormulaPruneEvent] = []

        for reaction in self.problem.reactions:
            ok, changed_r, events_r = self._prune_reaction(reaction, domains)
            events.extend(events_r)
            if not ok:
                return False, changed, events
            changed = changed or changed_r

        return True, changed, events

    def prune_fixpoint(self, domains: Dict[str, Set[str]], *, max_rounds: int = 20) -> Tuple[bool, bool, List[FormulaPruneEvent]]:
        any_changed = False
        all_events: List[FormulaPruneEvent] = []
        for _ in range(max_rounds):
            ok, changed, events = self.prune_once(domains)
            all_events.extend(events)
            if not ok:
                return False, any_changed, all_events
            any_changed = any_changed or changed
            if not changed:
                return True, any_changed, all_events
        return True, any_changed, all_events

    def _prune_reaction(self, reaction: ReactionSpec, domains: Dict[str, Set[str]]) -> Tuple[bool, bool, List[FormulaPruneEvent]]:
        events: List[FormulaPruneEvent] = []
        lhs_fds = [self._formula_domain(domains[x]) for x in reaction.lhs]
        rhs_fds = [self._formula_domain(domains[x]) for x in reaction.rhs]

        if any(not d for d in lhs_fds + rhs_fds):
            events.append(FormulaPruneEvent("formula_empty_domain", reaction.name, detail="one formula domain is empty"))
            return False, False, events

        lhs_sums = side_sum_formulas(lhs_fds, max_sums=self.max_side_formula_sums)
        rhs_sums = side_sum_formulas(rhs_fds, max_sums=self.max_side_formula_sums)
        if not lhs_sums or not rhs_sums:
            # Too many formula sums; skip this reaction conservatively.
            return True, False, events

        allowed_sums = lhs_sums & rhs_sums
        if not allowed_sums:
            events.append(
                FormulaPruneEvent(
                    "formula_reaction_unsat",
                    reaction.name,
                    detail=f"no common formula sum for {reaction.text()}",
                )
            )
            return False, False, events

        changed = False
        for side_name, letters in (("lhs", reaction.lhs), ("rhs", reaction.rhs)):
            side_letters = tuple(letters)
            for idx, letter in enumerate(side_letters):
                old = domains[letter]
                new = self._filter_letter_by_allowed_side_sums(
                    old,
                    idx,
                    side_letters,
                    domains,
                    allowed_sums,
                )
                if not new:
                    events.append(
                        FormulaPruneEvent(
                            "formula_domain_wipeout",
                            reaction.name,
                            letter=letter,
                            before=len(old),
                            after=0,
                            removed_preview=sorted(old)[:20],
                            detail=f"{letter} has no value compatible with atom balance in {reaction.text()}",
                        )
                    )
                    return False, changed, events
                if new != old:
                    domains[letter] = new
                    changed = True
                    removed = sorted(old - new)
                    events.append(
                        FormulaPruneEvent(
                            "formula_prune",
                            reaction.name,
                            letter=letter,
                            before=len(old),
                            after=len(new),
                            removed_preview=removed[:20],
                            detail=f"atom-balance pruning on {side_name} of {reaction.text()}",
                        )
                    )
                    logger.debug(
                        "formula prune %s/%s: %s %d -> %d",
                        reaction.name,
                        side_name,
                        letter,
                        len(old),
                        len(new),
                    )

        return True, changed, events

    def _filter_letter_by_allowed_side_sums(
        self,
        values: Set[str],
        idx: int,
        side_letters: Tuple[str, ...],
        domains: Dict[str, Set[str]],
        allowed_sums: Set[Formula],
    ) -> Set[str]:
        if len(side_letters) == 1:
            return {
                v for v in values
                if v.startswith("__") or self.value_formula.setdefault(v, formula_counter(v)) in allowed_sums
            }

        # Fast exact case for binary sides.
        if len(side_letters) == 2:
            other_idx = 1 - idx
            other = side_letters[other_idx]
            other_formulas = self._formula_domain(domains[other])
            kept: Set[str] = set()
            for v in values:
                if v.startswith("__"):
                    kept.add(v)
                    continue
                fv = self.value_formula.setdefault(v, formula_counter(v))
                if any(add_formula(fv, fo) in allowed_sums for fo in other_formulas):
                    kept.add(v)
            return kept

        # Generic fallback for arity >2.  Compute all possible sums of the other
        # letters and keep values that can complete to an allowed side sum.
        other_domains: List[Set[Formula]] = []
        for j, other in enumerate(side_letters):
            if j == idx:
                continue
            other_domains.append(self._formula_domain(domains[other]))

        other_sums = side_sum_formulas(other_domains, max_sums=self.max_side_formula_sums)
        if not other_sums:
            return values  # too large; skip conservatively

        kept: Set[str] = set()
        for v in values:
            if v.startswith("__"):
                kept.add(v)
                continue
            fv = self.value_formula.setdefault(v, formula_counter(v))
            if any(add_formula(fv, rest) in allowed_sums for rest in other_sums):
                kept.add(v)
        return kept

    def formula_domain_summary(self, domains: Mapping[str, Set[str]]) -> Dict[str, Dict[str, object]]:
        """Small diagnostics for current domains grouped by formula."""
        out: Dict[str, Dict[str, object]] = {}
        for letter, vals in domains.items():
            buckets: Dict[str, int] = defaultdict(int)
            for v in vals:
                if v.startswith("__"):
                    buckets[v] += 1
                else:
                    f = self.value_formula.setdefault(v, formula_counter(v))
                    buckets[self._formula_to_string(f)] += 1
            out[letter] = {
                "domain_size": len(vals),
                "formula_count": len(buckets),
                "formulas": dict(sorted(buckets.items())[:20]),
            }
        return out

    @staticmethod
    def _formula_to_string(f: Formula) -> str:
        return "".join(f"{el}{n if n != 1 else ''}" for el, n in f)
