from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import permutations
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from ..Chem.reaction import Reaction
from ..Chem.template import Template, rxn2temp
from ..Chem.utils import canonicalize_smiles

from .backend import ReactionBackend

logger = logging.getLogger("syndoku.TempConstraint.applicability")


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


def compatible_template_uses(
    reaction: Reaction,
    template: Template,
    input_side: str,
    *,
    allow_template_reverse: bool = True,
    allow_separate_inverse_templates: bool = False,
) -> List[TemplateUse]:
    """
    Return all arity-compatible uses of a template for a complete reaction side.

    Stoichiometric coefficients in :class:`Reaction` are included through
    ``reaction.arity``. Template arity is counted from dot-separated SMIRKS
    components.

    :param reaction: Reaction whose complete side is being matched.
    :type reaction: Reaction
    :param template: Template to test for compatibility.
    :type template: Template
    :param input_side: Complete side of ``reaction`` to use as input.
        Must be either ``"lhs"`` or ``"rhs"``.
    :type input_side: str
    :param allow_template_reverse: Whether the same template may be executed in
        reverse when its arity matches.
    :type allow_template_reverse: bool
    :param allow_separate_inverse_templates: Whether explicit inverse templates
        may be used from reaction RHS back to LHS.
    :type allow_separate_inverse_templates: bool
    :raises ValueError: If ``input_side`` is not ``"lhs"`` or ``"rhs"``.
    :return: Compatible template-use descriptions.
    :rtype: List[TemplateUse]

    **Example**

    .. code-block:: python

        >>> rxn = Reaction.parse("A+B>>C")
        >>> tmpl = Template.from_smirks("T1", "[C:1].[O:2]>>[C:1][O:2]")
        >>> uses = compatible_template_uses(rxn, tmpl, "lhs")
        >>> [use.label() for use in uses]
        ['T1->lhs']
    """
    lhs_len, rhs_len = reaction.arity
    tmpl_lhs_len, tmpl_rhs_len = template.arity

    uses: List[TemplateUse] = []

    if input_side == "lhs":
        if tmpl_lhs_len == lhs_len and tmpl_rhs_len == rhs_len:
            uses.append(TemplateUse(template.tid, "forward", "lhs", "rhs"))

        if allow_template_reverse and tmpl_rhs_len == lhs_len and tmpl_lhs_len == rhs_len:
            uses.append(TemplateUse(template.tid, "reverse", "lhs", "rhs"))

    elif input_side == "rhs":
        if allow_separate_inverse_templates and tmpl_lhs_len == rhs_len and tmpl_rhs_len == lhs_len:
            uses.append(TemplateUse(template.tid, "forward", "rhs", "lhs"))

        if allow_template_reverse and tmpl_rhs_len == rhs_len and tmpl_lhs_len == lhs_len:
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


class TemplateExecutionCache:
    """
    Memoized template-execution wrapper around a reaction backend.

    :param backend: Template execution backend.
    :type backend: ReactionBackend
    :param allow_output_permutations: Whether to add all permutations of
        multi-product outputs.
    :type allow_output_permutations: bool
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
        self.backend = backend
        self.allow_output_permutations = allow_output_permutations
        self.max_tuples = max_tuples
        self._cache = {}
        self.hits = 0
        self.misses = 0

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
        :param direction: Execution direction, usually ``"forward"`` or
            ``"reverse"``.
        :type direction: str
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
        output: Set[Tuple[str, ...]] = set()
        input_perms = set(permutations(tuple(input_values), len(input_values)))

        for inp in input_perms:
            canonical_input = tuple(canonicalize_smiles(value) for value in inp)
            key = (template.tid, direction, canonical_input)

            if key in self._cache:
                generated = self._cache[key]
                self.hits += 1
            else:
                self.misses += 1
                generated = self._apply_uncached(template, canonical_input, direction)
                self._cache[key] = generated

                logger.debug(
                    "template cache miss %s direction=%s input=%s generated=%d",
                    template.tid,
                    direction,
                    canonical_input,
                    len(generated),
                )

            output |= generated

            if len(output) >= self.max_tuples:
                return set(list(output)[: self.max_tuples])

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
        raw_outputs = self.backend.apply(template, canonical_input, direction=direction)

        for raw_tuple in raw_outputs:
            output_tuple = tuple(canonicalize_smiles(value) for value in raw_tuple)

            if self.allow_output_permutations and len(output_tuple) > 1:
                for permuted_tuple in set(permutations(output_tuple, len(output_tuple))):
                    generated.add(tuple(permuted_tuple))

                    if len(generated) >= self.max_tuples:
                        return generated
            else:
                generated.add(output_tuple)

            if len(generated) >= self.max_tuples:
                return generated

        return generated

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

    :param reactions: Reactions to index.
    :type reactions: Iterable[Reaction]
    :param tpool: Mapping from template ID to SMIRKS string.
    :type tpool: Mapping[str, str]
    :param relaxed: Whether :func:`rxn2temp` should use relaxed arity matching.
    :type relaxed: bool
    :param allow_template_reverse: Whether implicit reverse execution of
        templates is allowed.
    :type allow_template_reverse: bool
    :param allow_separate_inverse_templates: Whether explicit inverse templates
        may be used from reaction RHS to LHS.
    :type allow_separate_inverse_templates: bool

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
        reactions: Iterable[Reaction],
        tpool: Mapping[str, str],
        *,
        relaxed: bool = True,
        allow_template_reverse: bool = True,
        allow_separate_inverse_templates: bool = False,
    ) -> None:
        self._uses = {}

        reaction_list = list(reactions)
        template_map = rxn2temp(reaction_list, tpool, relaxed=relaxed)

        for reaction in reaction_list:
            templates = template_map.get(reaction.rxn_str, [])

            for input_side in ("lhs", "rhs"):
                entries: List[Tuple[Template, TemplateUse]] = []

                for template in templates:
                    uses = compatible_template_uses(
                        reaction,
                        template,
                        input_side,
                        allow_template_reverse=allow_template_reverse,
                        allow_separate_inverse_templates=allow_separate_inverse_templates,
                    )

                    for use in uses:
                        entries.append((template, use))

                self._uses[(reaction.rxn_str, input_side)] = entries

    def get(
        self,
        reaction: Reaction,
        input_side: str,
    ) -> List[Tuple[Template, TemplateUse]]:
        """
        Return indexed compatible template uses for a reaction side.

        :param reaction: Reaction whose indexed template uses should be returned.
        :type reaction: Reaction
        :param input_side: Complete side used as input, either ``"lhs"`` or
            ``"rhs"``.
        :type input_side: str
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
        return self._uses.get((reaction.rxn_str, input_side), [])