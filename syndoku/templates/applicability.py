"""Implementation helpers for :mod:`syndoku.templates.applicability`."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import permutations
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple, Union
from collections import defaultdict
from ..chem.reaction import Reaction
from ..chem.template import Template, TemplateLike, _template_from_tpool_item
from ..chem.utils import canonicalize_smiles

from .backend import ReactionBackend

logger = logging.getLogger(__name__)


def _reverse_reaction_for_template_index(reaction: Reaction) -> Reaction:
    """
    Build a temporary reaction with lhs/rhs swapped for arity indexing.

    The returned reaction is only used as an internal key for :func:`rxn2temp`.
    Its ``rxn_str`` does not need to be parseable because :func:`rxn2temp`
    reads the reaction arity from the ``Reaction`` object.

    :param reaction: Reaction to reverse.
    :type reaction: Reaction
    :return: Temporary reversed reaction.
    :rtype: Reaction
    """
    return Reaction(
        rxn_str=f"{reaction.rxn_str}::__reversed_for_template_index__",
        lhs=reaction.rhs,
        rhs=reaction.lhs,
    )


def rxn2temp(
    reactions: Iterable[Union[Reaction, str]],
    tpool: Mapping[str, TemplateLike],
    *,
    relaxed: bool = True,
    filter: bool = True,
) -> Dict[str, List[Template]]:
    """
    Map each reaction string to applicable Template objects.

    The returned dictionary uses ``Reaction.rxn_str`` as the key and returns
    full :class:`Template` objects as values.

    ``tpool`` may contain old-style or new-style entries:

    - ``tid -> rule_string``
    - ``tid -> nx.Graph``
    - ``tid -> Template``
    - ``tid -> {"id": ..., "rule": ..., "rc": ...}``

    If ``filter=False``, every reaction is mapped to the whole template pool,
    without rule/arity filtering.

    If ``filter=True``, matching can be done in two modes:

    - strict arity match, when ``relaxed=False``:

      ``arity(template) == arity(reaction)``

    - relaxed arity compatibility, when ``relaxed=True``:

      ``n_L(template) >= n_L(reaction)`` and
      ``n_R(template) >= n_R(reaction)``

    :param reactions: Reactions to match.
    :type reactions: Iterable[Union[Reaction, str]]
    :param tpool: Mapping from template ID to rule/template/record.
    :type tpool: Mapping[str, TemplateLike]
    :param relaxed: Whether to use relaxed arity compatibility.
    :type relaxed: bool
    :param filter: Whether to filter templates by rule availability and arity.
        If ``False``, every reaction receives the whole template pool.
    :type filter: bool
    :return: Mapping from reaction string to matching Template objects.
    :rtype: Dict[str, List[Template]]

    **Example**

    .. code-block:: python

        >>> rxns = [Reaction.parse("2A>>B")]
        >>> tpool = {
        ...     "T1": "[C:1].[C:2]>>[C:1][C:2]",
        ...     "T2": "[C:1]>>[C:1]",
        ... }
        >>> matches = rxn2temp(rxns, tpool, relaxed=True)
        >>> [tmpl.tid for tmpl in matches["2A>>B"]]
        ['T1']

        >>> matches = rxn2temp(rxns, tpool, filter=False)
        >>> [tmpl.tid for tmpl in matches["2A>>B"]]
        ['T1', 'T2']
    """
    rxn_objs = [
        Reaction.parse(rxn) if isinstance(rxn, str) else rxn for rxn in reactions
    ]

    templates = [
        _template_from_tpool_item(str(tid), value) for tid, value in tpool.items()
    ]

    if not filter:
        return {rxn.rxn_str: list(templates) for rxn in rxn_objs}

    # Keep only templates that can be arity-matched.
    templates = [tmpl for tmpl in templates if tmpl.get_rule() is not None]

    if not relaxed:
        arity_index: Dict[Tuple[int, int], List[Template]] = defaultdict(list)

        for tmpl in templates:
            arity_index[tmpl.arity].append(tmpl)

        return {rxn.rxn_str: list(arity_index.get(rxn.arity, [])) for rxn in rxn_objs}

    mapping: Dict[str, List[Template]] = {}

    for rxn in rxn_objs:
        n_l, n_r = rxn.arity

        mapping[rxn.rxn_str] = [
            tmpl
            for tmpl in templates
            if tmpl.n_reactants >= n_l and tmpl.n_products >= n_r
        ]

    return mapping


def template_arity_compatible(
    template_arity: Tuple[int, int],
    reaction_arity: Tuple[int, int],
    *,
    relaxed: bool = True,
) -> bool:
    """
    Return whether a template arity is compatible with a reaction arity.

    In strict mode, both sides must match exactly.

    In relaxed mode, both template sides may contain at least as many components
    as the corresponding reaction sides.

    :param template_arity: Template arity as ``(n_reactants, n_products)``.
    :type template_arity: Tuple[int, int]
    :param reaction_arity: Reaction arity as ``(n_lhs, n_rhs)``.
    :type reaction_arity: Tuple[int, int]
    :param relaxed: Whether to use relaxed arity compatibility.
    :type relaxed: bool
    :return: Whether the arities are compatible.
    :rtype: bool
    """
    tmpl_l, tmpl_r = template_arity
    rxn_l, rxn_r = reaction_arity

    if relaxed:
        return tmpl_l >= rxn_l and tmpl_r >= rxn_r

    return tmpl_l == rxn_l and tmpl_r == rxn_r


def compatible_templates(
    reaction: Reaction,
    template: Template,
    input_side: str,
    *,
    relaxed: bool = True,
    invert_template: bool = True,
    map_backwards: bool = False,
) -> List[TemplateUse]:
    """
    Return all arity-compatible uses of a template for a complete reaction side.

    Stoichiometric coefficients in :class:`Reaction` are included through
    ``reaction.arity``. Template arity is counted from dot-separated SMIRKS
    components.

    Matching follows the same arity logic:

    - strict compatibility, when ``relaxed=False``:

      ``arity(template) == arity(reaction)``

    - relaxed compatibility, when ``relaxed=True``:

      ``n_L(template) >= n_L(reaction)`` and
      ``n_R(template) >= n_R(reaction)``

    The arity comparison is applied in the execution direction being tested.

    :param reaction: Reaction whose complete side is being matched.
    :type reaction: Reaction
    :param template: Template to test for compatibility.
    :type template: Template
    :param input_side: Complete side of ``reaction`` to use as input.
        Must be either ``"lhs"`` or ``"rhs"``.
    :type input_side: str
    :param relaxed: Whether to use relaxed arity compatibility.
    :type relaxed: bool
    :param invert_template: Whether the same template may be executed in
        reverse when its arity matches.
    :type invert_template: bool
    :param map_backwards: Whether explicit inverse templates
        may be used from reaction RHS back to LHS.
    :type map_backwards: bool
    :raises ValueError: If ``input_side`` is not ``"lhs"`` or ``"rhs"``.
    :return: Compatible template-use descriptions.
    :rtype: List[TemplateUse]

    **Example**

    .. code-block:: python

        >>> rxn = Reaction.parse("A+B>>C")
        >>> tmpl = Template.from_smirks("T1", "[C:1].[O:2]>>[C:1][O:2]")
        >>> uses = compatible_template(rxn, tmpl, "lhs")
        >>> [use.label() for use in uses]
        ['T1->lhs']
    """
    lhs_len, rhs_len = reaction.arity
    tmpl_lhs_len, tmpl_rhs_len = template.arity

    uses: List[TemplateUse] = []

    if input_side == "lhs":
        reaction_arity = (lhs_len, rhs_len)

        if template_arity_compatible(
            (tmpl_lhs_len, tmpl_rhs_len),
            reaction_arity,
            relaxed=relaxed,
        ):
            uses.append(TemplateUse(template.tid, "forward", "lhs", "rhs"))

        if invert_template and template_arity_compatible(
            (tmpl_rhs_len, tmpl_lhs_len),
            reaction_arity,
            relaxed=relaxed,
        ):
            uses.append(TemplateUse(template.tid, "reverse", "lhs", "rhs"))

    elif input_side == "rhs":
        reaction_arity = (rhs_len, lhs_len)

        if map_backwards and template_arity_compatible(
            (tmpl_lhs_len, tmpl_rhs_len),
            reaction_arity,
            relaxed=relaxed,
        ):
            uses.append(TemplateUse(template.tid, "forward", "rhs", "lhs"))

        if invert_template and template_arity_compatible(
            (tmpl_rhs_len, tmpl_lhs_len),
            reaction_arity,
            relaxed=relaxed,
        ):
            uses.append(TemplateUse(template.tid, "reverse", "rhs", "lhs"))

    else:
        raise ValueError(f"Unknown side: {input_side!r}")

    seen: Set[Tuple[str, str, str, str]] = set()
    unique: List[TemplateUse] = []

    for use in uses:
        key = (use.template_id, use.direction, use.input_side, use.output_side)
        if key not in seen:
            seen.add(key)
            unique.append(use)

    return unique


@dataclass(frozen=True)
class TemplateUse:
    """
    A concrete way to use a reaction template against one complete side of a reaction.

    :param template_id: Template identifier.
    :type template_id: str
    :param direction: Template execution direction, either ``"forward"`` or ``"reverse"``.
    :type direction: str
    :param input_side: Complete reaction side used as input, either ``"lhs"`` or ``"rhs"``.
    :type input_side: str
    :param output_side: Reaction side inferred from the template use, either ``"lhs"`` or ``"rhs"``.
    :type output_side: str

    **Example**

    .. code-block:: python

        >>> use = TemplateUse("T1", "forward", "lhs", "rhs")
        >>> use.label()
        'T1->lhs'
    """

    template_id: str
    direction: str
    input_side: str
    output_side: str

    def label(self) -> str:
        """
        Return a compact display label for this template use.

        :return: Compact template-use label.
        :rtype: str

        **Example**

        .. code-block:: python

            >>> TemplateUse("T1", "reverse", "rhs", "lhs").label()
            'T1<-rhs'
        """
        arrow = "->" if self.direction == "forward" else "<-"
        return f"{self.template_id}{arrow}{self.input_side}"


class TemplateExecutionCache:
    """
    Memoized template-execution wrapper around a reaction backend.

    :param backend: Template execution backend.
    :type backend: ReactionBackend
    :param output_permutations: Whether to add all permutations of
        multi-product outputs.
    :type output_permutations: bool
    :param max_tuples: Maximum number of generated output tuples to keep.
    :type max_tuples: int

    **Example**

    .. code-block:: python

        >>> backend = ReactionBackend()
        >>> cache = TemplateExecutionCache(backend)
        >>> tmpl = Template.from_smirks("T1", "[C:1]>>[C:1]")
        >>> isinstance(cache.size, int)
        True
    """

    backend: ReactionBackend
    output_permutations: bool
    max_tuples: Union[int, None]
    _cache: Dict[Tuple[str, str, Tuple[str, ...]], Set[Tuple[str, ...]]]
    hits: int
    misses: int

    def __init__(
        self,
        backend: ReactionBackend,
        output_permutations: bool = True,
        max_tuples: Union[int, None] = 200,
    ) -> None:
        """Initialize the instance.

        :param backend: Value for ``backend``.
        :type backend: ReactionBackend
        :param output_permutations: Value for ``output_permutations``.
        :type output_permutations: bool
        :param max_tuples: Value for ``max_tuples``.
        :type max_tuples: Union[int, None]
        :return: Result of the operation.
        :rtype: None
        """
        if max_tuples is not None and max_tuples <= 0:
            raise ValueError("max_tuples must be positive")

        self.backend = backend
        self.output_permutations = output_permutations
        self.max_tuples = max_tuples
        self._cache = {}
        self.hits = 0
        self.misses = 0

    def apply_use(
        self,
        template: Template,
        input_values: Sequence[str],
        use: TemplateUse,
    ) -> Set[Tuple[str, ...]]:
        """
        Apply a template according to a concrete :class:`TemplateUse`.

        :param template: Template to execute.
        :type template: Template
        :param input_values: Input molecule values, usually SMILES strings.
        :type input_values: Sequence[str]
        :param use: Template-use description returned by
            :func:`compatible_templates`.
        :type use: TemplateUse
        :raises ValueError: If ``use`` refers to a different template.
        :return: Set of generated output tuples.
        :rtype: Set[Tuple[str, ...]]

        **Example**

        .. code-block:: python

            >>> backend = ReactionBackend()
            >>> cache = TemplateExecutionCache(backend)
            >>> tmpl = Template.from_smirks("T1", "[C:1]>>[C:1]")
            >>> use = TemplateUse("T1", "forward", "lhs", "rhs")
            >>> result = cache.apply_use(tmpl, ["CCO"], use)
            >>> isinstance(result, set)
            True
        """
        if use.template_id != template.tid:
            raise ValueError(
                f"TemplateUse {use.template_id!r} does not match "
                f"template {template.tid!r}"
            )

        return self.apply(template, input_values, use.direction)

    def apply(
        self,
        template: Template,
        input_values: Sequence[str],
        direction: str,
    ) -> Set[Tuple[str, ...]]:
        """
        Apply a template to input values with memoization.

        :param template: Template to execute.
        :type template: Template
        :param input_values: Input molecule values, usually SMILES strings.
        :type input_values: Sequence[str]
        :param direction: Execution direction, either ``"forward"`` or
            ``"reverse"``.
        :type direction: str
        :raises ValueError: If ``direction`` is not ``"forward"`` or
            ``"reverse"``.
        :return: Set of generated output tuples.
        :rtype: Set[Tuple[str, ...]]

        **Example**

        .. code-block:: python

            >>> backend = ReactionBackend()
            >>> cache = TemplateExecutionCache(backend)
            >>> tmpl = Template.from_smirks("T1", "[C:1]>>[C:1]")
            >>> result = cache.apply(tmpl, ["CCO"], "forward")
            >>> isinstance(result, set)
            True
        """
        self._validate_direction(direction)

        output: Set[Tuple[str, ...]] = set()
        canonical_values = tuple(canonicalize_smiles(value) for value in input_values)

        expected_input_len = self._expected_input_arity(template, direction)

        if len(canonical_values) > expected_input_len:
            logger.debug(
                "skipping template %s direction=%s input_len=%d expected_max=%d",
                template.tid,
                direction,
                len(canonical_values),
                expected_input_len,
            )
            return set()

        input_perms = set(permutations(canonical_values, len(canonical_values)))

        for canonical_input in input_perms:
            key = (template.tid, direction, canonical_input)

            if key in self._cache:
                generated = self._cache[key]
                self.hits += 1
            else:
                self.misses += 1
                generated = self._apply_uncached(
                    template,
                    canonical_input,
                    direction,
                )
                self._cache[key] = generated

                logger.debug(
                    "template cache miss %s direction=%s input=%s generated=%d",
                    template.tid,
                    direction,
                    canonical_input,
                    len(generated),
                )

            output |= generated

            if self.max_tuples is not None and len(output) >= self.max_tuples:
                return set(sorted(output)[: self.max_tuples])

        return output

    def _apply_uncached(
        self,
        template: Template,
        canonical_input: Tuple[str, ...],
        direction: str,
    ) -> Set[Tuple[str, ...]]:
        """
        Apply a template once without reading from or writing to the cache.

        :param template: Template to execute.
        :type template: Template
        :param canonical_input: Canonicalized input SMILES tuple.
        :type canonical_input: Tuple[str, ...]
        :param direction: Execution direction.
        :type direction: str
        :return: Canonicalized generated output tuples.
        :rtype: Set[Tuple[str, ...]]
        """
        generated: Set[Tuple[str, ...]] = set()

        try:
            raw_outputs = self.backend.apply(
                template,
                canonical_input,
                direction=direction,
            )
        except Exception:
            logger.debug(
                "template execution failed %s direction=%s input=%s",
                template.tid,
                direction,
                canonical_input,
                exc_info=True,
            )
            return set()

        for raw_tuple in raw_outputs:
            output_tuple = tuple(canonicalize_smiles(value) for value in raw_tuple)

            if self.output_permutations and len(output_tuple) > 1:
                for permuted_tuple in set(
                    permutations(output_tuple, len(output_tuple))
                ):
                    generated.add(tuple(permuted_tuple))

                    if (
                        self.max_tuples is not None
                        and len(generated) >= self.max_tuples
                    ):
                        return generated
            else:
                generated.add(output_tuple)

            if self.max_tuples is not None and len(generated) >= self.max_tuples:
                return generated

        return generated

    def _validate_direction(self, direction: str) -> None:
        """
        Validate a template execution direction.

        :param direction: Execution direction.
        :type direction: str
        :raises ValueError: If ``direction`` is invalid.
        :return: None
        :rtype: None
        """
        if direction not in {"forward", "reverse"}:
            raise ValueError(f"Unknown template direction: {direction!r}")

    def _expected_input_arity(
        self,
        template: Template,
        direction: str,
    ) -> int:
        """
        Return the expected template-side input arity for a direction.

        :param template: Template being executed.
        :type template: Template
        :param direction: Execution direction.
        :type direction: str
        :return: Number of template-side input components.
        :rtype: int
        """
        self._validate_direction(direction)

        if direction == "forward":
            return template.n_reactants

        return template.n_products

    @property
    def size(self) -> int:
        """
        Return the number of cached template/input calls.

        :return: Number of entries in the internal cache.
        :rtype: int
        """
        return len(self._cache)


class TemplateUseIndex:
    """
    Precomputed index of compatible template uses by reaction and complete side.

    This class uses :func:`rxn2temp` to first collect candidate templates for
    each reaction, then stores compatible ``(Template, TemplateUse)`` pairs for
    each reaction side.

    When reverse execution or backward mapping is enabled, this class also
    indexes templates against the reversed reaction arity. This is necessary
    because a template may be incompatible with ``lhs >> rhs`` but compatible
    with ``rhs >> lhs``.

    :param reactions: Reactions to index.
    :type reactions: Iterable[Union[Reaction, str]]
    :param tpool: Mapping from template ID to SMIRKS string.
    :type tpool: Mapping[str, str]
    :param relaxed: Whether :func:`rxn2temp` and :func:`compatible_templates`
        should use relaxed arity matching.
    :type relaxed: bool
    :param invert_template: Whether implicit reverse execution of templates is
        allowed.
    :type invert_template: bool
    :param map_backwards: Whether explicit inverse templates may be used from
        reaction RHS to LHS.
    :type map_backwards: bool

    **Example**

    .. code-block:: python

        >>> rxn = Reaction.parse("A+B>>C")
        >>> tpool = {"T1": "[C:1].[O:2]>>[C:1][O:2]"}
        >>> index = TemplateUseIndex([rxn], tpool)
        >>> [(tmpl.tid, use.label()) for tmpl, use in index.get(rxn, "lhs")]
        [('T1', 'T1->lhs')]
    """

    _uses: Dict[Tuple[str, str], List[Tuple[Template, TemplateUse]]]

    def __init__(
        self,
        reactions: Iterable[Union[Reaction, str]],
        tpool: Mapping[str, str],
        *,
        relaxed: bool = True,
        invert_template: bool = True,
        map_backwards: bool = False,
    ) -> None:
        """Initialize the instance.

        :param reactions: Value for ``reactions``.
        :type reactions: Iterable[Union[Reaction, str]]
        :param tpool: Value for ``tpool``.
        :type tpool: Mapping[str, str]
        :param relaxed: Value for ``relaxed``.
        :type relaxed: bool
        :param invert_template: Value for ``invert_template``.
        :type invert_template: bool
        :param map_backwards: Value for ``map_backwards``.
        :type map_backwards: bool
        :return: Result of the operation.
        :rtype: None
        """
        self._uses = {}

        reaction_list = [
            Reaction.parse(reaction) if isinstance(reaction, str) else reaction
            for reaction in reactions
        ]

        forward_template_map = rxn2temp(
            reaction_list,
            tpool,
            relaxed=relaxed,
        )

        reversed_reaction_map: Dict[str, Reaction] = {}
        reversed_template_map: Dict[str, List[Template]] = {}

        if invert_template or map_backwards:
            reversed_reactions = [
                _reverse_reaction_for_template_index(reaction)
                for reaction in reaction_list
            ]

            reversed_reaction_map = {
                original.rxn_str: reversed_reaction
                for original, reversed_reaction in zip(
                    reaction_list,
                    reversed_reactions,
                )
            }

            reversed_template_map = rxn2temp(
                reversed_reactions,
                tpool,
                relaxed=relaxed,
            )

        for reaction in reaction_list:
            candidate_by_tid: Dict[str, Template] = {}

            for template in forward_template_map.get(reaction.rxn_str, []):
                candidate_by_tid[template.tid] = template

            if invert_template or map_backwards:
                reversed_reaction = reversed_reaction_map[reaction.rxn_str]

                for template in reversed_template_map.get(
                    reversed_reaction.rxn_str,
                    [],
                ):
                    candidate_by_tid.setdefault(template.tid, template)

            for input_side in ("lhs", "rhs"):
                entries: List[Tuple[Template, TemplateUse]] = []

                for template in candidate_by_tid.values():
                    uses = compatible_templates(
                        reaction,
                        template,
                        input_side,
                        relaxed=relaxed,
                        invert_template=invert_template,
                        map_backwards=map_backwards,
                    )

                    for use in uses:
                        entries.append((template, use))

                self._uses[(reaction.rxn_str, input_side)] = entries

    def get(
        self,
        reaction: Union[Reaction, str],
        input_side: str,
    ) -> List[Tuple[Template, TemplateUse]]:
        """
        Return indexed compatible template uses for a reaction side.

        :param reaction: Reaction whose indexed template uses should be returned.
        :type reaction: Union[Reaction, str]
        :param input_side: Complete side used as input, either ``"lhs"`` or
            ``"rhs"``.
        :type input_side: str
        :raises ValueError: If ``input_side`` is not ``"lhs"`` or ``"rhs"``.
        :return: Compatible ``(Template, TemplateUse)`` pairs.
        :rtype: List[Tuple[Template, TemplateUse]]

        **Example**

        .. code-block:: python

            >>> rxn = Reaction.parse("A>>B")
            >>> tpool = {"T1": "[C:1]>>[C:1]"}
            >>> index = TemplateUseIndex([rxn], tpool)
            >>> [(tmpl.tid, use.direction) for tmpl, use in index.get(rxn, "lhs")]
            [('T1', 'forward'), ('T1', 'reverse')]
        """
        if input_side not in {"lhs", "rhs"}:
            raise ValueError(f"Unknown side: {input_side!r}")

        reaction_obj = (
            Reaction.parse(reaction) if isinstance(reaction, str) else reaction
        )

        return self._uses.get((reaction_obj.rxn_str, input_side), [])
