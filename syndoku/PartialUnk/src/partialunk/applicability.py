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
    """
    A concrete way to use a reaction rule against one complete side of a reaction.

    A :class:`RuleUse` records whether a rule is applied in its forward or
    reverse direction, and which side of the abstract reaction is treated as the
    known input.

    :param rule_name: Name of the rule being used.
    :type rule_name: str
    :param direction: Rule execution direction, either ``"forward"`` or ``"reverse"``.
    :type direction: str
    :param input_side: Complete reaction side used as input, either ``"lhs"`` or ``"rhs"``.
    :type input_side: str
    :param output_side: Reaction side inferred from the rule use, either ``"lhs"`` or ``"rhs"``.
    :type output_side: str

    **Example**

    .. code-block:: python

        >>> use = RuleUse(
        ...     rule_name="hydrogenation",
        ...     direction="forward",
        ...     input_side="lhs",
        ...     output_side="rhs",
        ... )
        >>> use.label()
        'hydrogenation->lhs'
    """

    rule_name: str
    direction: str
    input_side: str
    output_side: str

    def label(self) -> str:
        """
        Return a compact display label for this rule use.

        Forward rule uses are formatted with ``"->"`` and reverse rule uses are
        formatted with ``"<-"``.

        :return: Compact rule-use label.
        :rtype: str

        **Example**

        .. code-block:: python

            >>> RuleUse("r1", "forward", "lhs", "rhs").label()
            'r1->lhs'

            >>> RuleUse("r1", "reverse", "rhs", "lhs").label()
            'r1<-rhs'
        """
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
    """
    Return all arity-compatible uses of a rule for a complete reaction side.

    A rule is considered compatible when its input and output arities match the
    known side and the side to be inferred.

    The rule pool can be interpreted in two complementary ways:

    1. Directional rule execution:
       a rule is applied forward when its left-hand side matches the complete
       abstract left-hand side. Product-side inference through separate inverse
       templates is optional because arity alone cannot prove semantic inverse
       support.

    2. Reversible execution:
       if ``allow_rule_reverse=True``, the same rule may also be executed
       backwards when its right-hand side matches the complete side.

    For benchmarks where the rule pool intentionally contains explicit forward
    and reverse rules, set ``allow_rule_reverse=False`` to make removal of the
    reverse rule observable in the certificate as a rule gap.

    :param reaction: Abstract reaction whose complete side is being matched.
    :type reaction: ReactionSpec
    :param rule: Rule specification to test for compatibility.
    :type rule: RuleSpec
    :param input_side: Complete side of ``reaction`` to use as input.
        Must be either ``"lhs"`` or ``"rhs"``.
    :type input_side: str
    :param allow_rule_reverse: Whether a rule may be executed in the reverse
        direction when its output arity matches the input side.
    :type allow_rule_reverse: bool
    :param allow_separate_inverse_rules: Whether explicit inverse rules may be
        used from the reaction right-hand side back to the left-hand side.
    :type allow_separate_inverse_rules: bool
    :raises ValueError: If ``input_side`` is not ``"lhs"`` or ``"rhs"``.
    :return: Compatible rule-use descriptions.
    :rtype: List[RuleUse]

    **Example**

    .. code-block:: python

        >>> from partialunk.model import ReactionSpec, RuleSpec
        >>> reaction = ReactionSpec(name="rxn1", lhs=("A", "B"), rhs=("C",))
        >>> rule = RuleSpec(name="combine", lhs_count=2, rhs_count=1)
        >>> uses = compatible_rule_uses(reaction, rule, "lhs")
        >>> [use.label() for use in uses]
        ['combine->lhs']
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
    seen: Set[Tuple[str, str, str, str]] = set()
    unique: List[RuleUse] = []
    for use in uses:
        key = (use.rule_name, use.direction, use.input_side, use.output_side)
        if key not in seen:
            seen.add(key)
            unique.append(use)

    return unique


class RuleExecutionCache:
    """
    Memoized rule-execution wrapper around a reaction backend.

    Repeated partial assignments often trigger the same rule/input call. This
    cache avoids redundant backend calls and can make the solver much faster on
    graphs with cycles, repeated motifs, and symmetric pool choices.

    The cache key is based on rule name, execution direction, and canonicalized
    input SMILES.

    :param backend: Rule execution backend.
    :type backend: ReactionBackend
    :param allow_output_permutations: Whether to add all permutations of
        multi-product outputs to the generated tuple set.
    :type allow_output_permutations: bool
    :param max_tuples: Maximum number of generated output tuples to keep per
        backend call or merged application result.
    :type max_tuples: int

    :ivar backend: Rule execution backend.
    :vartype backend: ReactionBackend
    :ivar allow_output_permutations: Whether output permutations are generated.
    :vartype allow_output_permutations: bool
    :ivar max_tuples: Maximum number of tuples retained.
    :vartype max_tuples: int
    :ivar hits: Number of cache hits.
    :vartype hits: int
    :ivar misses: Number of cache misses.
    :vartype misses: int

    **Example**

    .. code-block:: python

        >>> from partialunk.backend import ReactionBackend
        >>> from partialunk.model import RuleSpec
        >>> backend = ReactionBackend()
        >>> cache = RuleExecutionCache(backend, max_tuples=100)
        >>> rule = RuleSpec(name="r1", lhs_count=1, rhs_count=1)
        >>> outputs = cache.apply(rule, ["CCO"], "forward")
        >>> isinstance(outputs, set)
        True
        >>> cache.size >= 0
        True
    """

    backend: ReactionBackend
    allow_output_permutations: bool
    max_tuples: int
    _cache: Dict[Tuple[str, str, Tuple[str, ...]], Set[Tuple[str, ...]]]
    hits: int
    misses: int

    def __init__(
        self,
        backend: ReactionBackend,
        allow_output_permutations: bool = True,
        max_tuples: int = 200,
    ) -> None:
        """
        Initialize a rule execution cache.

        :param backend: Rule execution backend.
        :type backend: ReactionBackend
        :param allow_output_permutations: Whether to add all permutations of
            multi-product outputs.
        :type allow_output_permutations: bool
        :param max_tuples: Maximum number of generated tuples to keep.
        :type max_tuples: int

        **Example**

        .. code-block:: python

            >>> from partialunk.backend import ReactionBackend
            >>> backend = ReactionBackend()
            >>> cache = RuleExecutionCache(backend, allow_output_permutations=True)
            >>> cache.hits
            0
            >>> cache.misses
            0
        """
        self.backend = backend
        self.allow_output_permutations = allow_output_permutations
        self.max_tuples = max_tuples
        self._cache = {}
        self.hits = 0
        self.misses = 0

    def apply(
        self,
        rule: RuleSpec,
        input_values: Sequence[str],
        direction: str,
    ) -> Set[Tuple[str, ...]]:
        """
        Apply a rule to input values with memoization.

        Input values are canonicalized and all input permutations are attempted.
        Backend outputs are also canonicalized. If
        ``allow_output_permutations=True``, permutations of multi-output tuples
        are added to the generated result set.

        :param rule: Rule specification to execute.
        :type rule: RuleSpec
        :param input_values: Input molecule values, usually SMILES strings.
        :type input_values: Sequence[str]
        :param direction: Execution direction, usually ``"forward"`` or
            ``"reverse"``.
        :type direction: str
        :return: Set of generated output tuples.
        :rtype: Set[Tuple[str, ...]]

        **Example**

        .. code-block:: python

            >>> from partialunk.backend import ReactionBackend
            >>> from partialunk.model import RuleSpec
            >>> backend = ReactionBackend()
            >>> cache = RuleExecutionCache(backend)
            >>> rule = RuleSpec(name="r1", lhs_count=1, rhs_count=1)
            >>> result = cache.apply(rule, ["CCO"], "forward")
            >>> isinstance(result, set)
            True
        """
        output: Set[Tuple[str, ...]] = set()
        input_perms = set(permutations(tuple(input_values), len(input_values)))

        for inp in input_perms:
            key = (rule.name, direction, tuple(canonical_smiles(x) for x in inp))

            if key in self._cache:
                generated = self._cache[key]
                self.hits += 1
            else:
                self.misses += 1
                generated: Set[Tuple[str, ...]] = set()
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
                logger.debug(
                    "rule cache miss %s direction=%s input=%s generated=%d",
                    rule.name,
                    direction,
                    key[2],
                    len(generated),
                )

            output |= generated

            if len(output) >= self.max_tuples:
                return set(list(output)[: self.max_tuples])

        return output

    @property
    def size(self) -> int:
        """
        Return the number of cached rule/input calls.

        :return: Number of entries in the internal cache.
        :rtype: int

        **Example**

        .. code-block:: python

            >>> from partialunk.backend import ReactionBackend
            >>> cache = RuleExecutionCache(ReactionBackend())
            >>> cache.size
            0
        """
        return len(self._cache)


class RuleUseIndex:
    """
    Precomputed index of compatible rule uses by reaction and complete side.

    The index maps ``(reaction.name, input_side)`` to a list of
    ``(RuleSpec, RuleUse)`` pairs. It is useful when the solver repeatedly asks
    which rules can be used for the same reaction side.

    :param reactions: Reactions to index.
    :type reactions: Iterable[ReactionSpec]
    :param rules: Rules to test against each reaction side.
    :type rules: Iterable[RuleSpec]
    :param allow_rule_reverse: Whether implicit reverse execution of rules is
        allowed.
    :type allow_rule_reverse: bool
    :param allow_separate_inverse_rules: Whether explicit inverse rules may be
        used from reaction right-hand side to left-hand side.
    :type allow_separate_inverse_rules: bool

    **Example**

    .. code-block:: python

        >>> from partialunk.model import ReactionSpec, RuleSpec
        >>> reaction = ReactionSpec(name="rxn1", lhs=("A", "B"), rhs=("C",))
        >>> rule = RuleSpec(name="combine", lhs_count=2, rhs_count=1)
        >>> index = RuleUseIndex([reaction], [rule])
        >>> entries = index.get(reaction, "lhs")
        >>> [(r.name, use.label()) for r, use in entries]
        [('combine', 'combine->lhs')]
    """

    _uses: Dict[Tuple[str, str], List[Tuple[RuleSpec, RuleUse]]]

    def __init__(
        self,
        reactions: Iterable[ReactionSpec],
        rules: Iterable[RuleSpec],
        *,
        allow_rule_reverse: bool = True,
        allow_separate_inverse_rules: bool = False,
    ) -> None:
        """
        Build the rule-use index.

        :param reactions: Reactions to index.
        :type reactions: Iterable[ReactionSpec]
        :param rules: Rules to test against each reaction side.
        :type rules: Iterable[RuleSpec]
        :param allow_rule_reverse: Whether implicit reverse execution of rules
            is allowed.
        :type allow_rule_reverse: bool
        :param allow_separate_inverse_rules: Whether explicit inverse rules may
            be used from the right-hand side to the left-hand side.
        :type allow_separate_inverse_rules: bool

        **Example**

        .. code-block:: python

            >>> from partialunk.model import ReactionSpec, RuleSpec
            >>> reactions = [ReactionSpec(name="rxn1", lhs=("A",), rhs=("B",))]
            >>> rules = [RuleSpec(name="convert", lhs_count=1, rhs_count=1)]
            >>> index = RuleUseIndex(reactions, rules)
            >>> len(index.get(reactions[0], "lhs")) >= 1
            True
        """
        self._uses = {}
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

    def get(
        self,
        reaction: ReactionSpec,
        input_side: str,
    ) -> List[Tuple[RuleSpec, RuleUse]]:
        """
        Return indexed compatible rule uses for a reaction side.

        :param reaction: Reaction whose indexed rule uses should be returned.
        :type reaction: ReactionSpec
        :param input_side: Complete side used as input, either ``"lhs"`` or
            ``"rhs"``.
        :type input_side: str
        :return: Compatible ``(RuleSpec, RuleUse)`` pairs. Returns an empty list
            if no entries are indexed.
        :rtype: List[Tuple[RuleSpec, RuleUse]]

        **Example**

        .. code-block:: python

            >>> from partialunk.model import ReactionSpec, RuleSpec
            >>> reaction = ReactionSpec(name="rxn1", lhs=("A",), rhs=("B",))
            >>> rule = RuleSpec(name="convert", lhs_count=1, rhs_count=1)
            >>> index = RuleUseIndex([reaction], [rule])
            >>> [(r.name, use.direction) for r, use in index.get(reaction, "lhs")]
            [('convert', 'forward'), ('convert', 'reverse')]
        """
        return self._uses.get((reaction.name, input_side), [])