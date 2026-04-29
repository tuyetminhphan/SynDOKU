from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import permutations
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from .backend import ReactionBackend
from .chem import canonical_smiles
from .model import ReactionSpec, RuleSpec

logger = logging.getLogger("partialunk.applicability")


@dataclass(frozen=True)
class RuleUse:
    rule_name: str
    direction: str
    input_side: str
    output_side: str

    def label(self) -> str:
        arrow = "->" if self.direction == "forward" else "<-"
        return f"{self.rule_name}{arrow}{self.input_side}"


def compatible_rule_uses(
    reaction: ReactionSpec,
    rule: RuleSpec,
    input_side: str,
    *,
    allow_rule_reverse: bool = True,
    allow_separate_inverse_rules: bool = False,
) -> List[RuleUse]:
    """Return rule uses compatible with a complete abstract side.

    The rule pool can be interpreted in two complementary ways.

    1. Directional rule execution:
       a rule is applied forward when its left side matches the complete
       abstract lhs.  Product-side inference through separate inverse templates
       is optional because arity alone cannot prove semantic inverse support.

    2. Reversible execution:
       if ``allow_rule_reverse=True``, the same rule may also be executed
       backwards when its right side matches the complete side.

    For benchmarks where the rule pool intentionally contains explicit forward
    and reverse rules, set ``allow_rule_reverse=False`` to make removal of the
    reverse rule observable in the certificate as a rule gap.
    """
    lhs_len = len(reaction.lhs)
    rhs_len = len(reaction.rhs)
    uses: List[RuleUse] = []

    if input_side == "lhs":
        # Ordinary graph direction: abstract lhs -> abstract rhs.
        if rule.lhs_count == lhs_len and rule.rhs_count == rhs_len:
            uses.append(RuleUse(rule.name, "forward", "lhs", "rhs"))
        # Optional implicit inverse of a rule whose RHS matches the graph LHS.
        if allow_rule_reverse and rule.rhs_count == lhs_len and rule.lhs_count == rhs_len:
            uses.append(RuleUse(rule.name, "reverse", "lhs", "rhs"))

    elif input_side == "rhs":
        # Explicit inverse rule: abstract rhs -> abstract lhs.
        if allow_separate_inverse_rules and rule.lhs_count == rhs_len and rule.rhs_count == lhs_len:
            uses.append(RuleUse(rule.name, "forward", "rhs", "lhs"))
        # Optional implicit reverse of an ordinary graph-direction rule.
        if allow_rule_reverse and rule.rhs_count == rhs_len and rule.lhs_count == lhs_len:
            uses.append(RuleUse(rule.name, "reverse", "rhs", "lhs"))
    else:
        raise ValueError(f"Unknown side: {input_side!r}")

    # Deduplicate when a 1->1 rule can be seen both ways.
    seen = set()
    unique: List[RuleUse] = []
    for use in uses:
        key = (use.rule_name, use.direction, use.input_side, use.output_side)
        if key not in seen:
            seen.add(key)
            unique.append(use)
    return unique


class RuleExecutionCache:
    """Memoized rule execution.

    Repeated partial assignments often trigger the same rule/input call. This
    cache makes the solver much faster on graphs with cycles and symmetric
    pool choices.
    """

    def __init__(
        self,
        backend: ReactionBackend,
        allow_output_permutations: bool = True,
        max_tuples: int = 200,
    ) -> None:
        self.backend = backend
        self.allow_output_permutations = allow_output_permutations
        self.max_tuples = max_tuples
        self._cache: Dict[Tuple[str, str, Tuple[str, ...]], Set[Tuple[str, ...]]] = {}
        self.hits = 0
        self.misses = 0

    def apply(self, rule: RuleSpec, input_values: Sequence[str], direction: str) -> Set[Tuple[str, ...]]:
        """Apply a rule, trying input permutations and optional output permutations."""
        output: Set[Tuple[str, ...]] = set()
        input_perms = set(permutations(tuple(input_values), len(input_values)))

        for inp in input_perms:
            key = (rule.name, direction, tuple(canonical_smiles(x) for x in inp))
            if key in self._cache:
                generated = self._cache[key]
                self.hits += 1
            else:
                self.misses += 1
                generated = set()
                raw = self.backend.apply(rule, key[2], direction=direction)
                for tup in raw:
                    tup = tuple(canonical_smiles(x) for x in tup)
                    if self.allow_output_permutations and len(tup) > 1:
                        for p in set(permutations(tup, len(tup))):
                            generated.add(tuple(p))
                            if len(generated) >= self.max_tuples:
                                break
                    else:
                        generated.add(tup)
                    if len(generated) >= self.max_tuples:
                        break
                self._cache[key] = generated
                logger.debug("rule cache miss %s direction=%s input=%s generated=%d", rule.name, direction, key[2], len(generated))
            output |= generated
            if len(output) >= self.max_tuples:
                return set(list(output)[: self.max_tuples])
        return output

    @property
    def size(self) -> int:
        return len(self._cache)


class RuleUseIndex:
    """Precomputed compatible rule uses per reaction and complete side."""

    def __init__(
        self,
        reactions: Iterable[ReactionSpec],
        rules: Iterable[RuleSpec],
        *,
        allow_rule_reverse: bool = True,
        allow_separate_inverse_rules: bool = False,
    ):
        self._uses: Dict[Tuple[str, str], List[Tuple[RuleSpec, RuleUse]]] = {}
        rules = list(rules)
        for reaction in reactions:
            for input_side in ("lhs", "rhs"):
                entries: List[Tuple[RuleSpec, RuleUse]] = []
                for rule in rules:
                    for use in compatible_rule_uses(
                        reaction,
                        rule,
                        input_side,
                        allow_rule_reverse=allow_rule_reverse,
                        allow_separate_inverse_rules=allow_separate_inverse_rules,
                    ):
                        entries.append((rule, use))
                self._uses[(reaction.name, input_side)] = entries

    def get(self, reaction: ReactionSpec, input_side: str) -> List[Tuple[RuleSpec, RuleUse]]:
        return self._uses.get((reaction.name, input_side), [])
