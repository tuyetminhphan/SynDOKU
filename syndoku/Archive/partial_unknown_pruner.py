from __future__ import annotations

import logging
from itertools import product
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..Chem.reaction import Reaction
from ..Chem.utils import formulas_equal
from ..TempConstraint.applicability import TemplateExecutionCache, TemplateUseIndex
from ..Utils.trace import PruningTrace

logger = logging.getLogger("syndoku.partial_unknown.pruner")


class RuleSupportPruner:
    """
    Closed-domain SynReactor/template support pruner for partial-unknown search.

    For each selected reaction side that has compatible template uses, this
    pruner keeps a candidate value for each involved letter only if it
    participates in at least one domain tuple that can be transformed by a
    compatible template into a tuple from the opposite-side domains.

    The pruner does **not** generate new candidates. It should normally be used
    only when the current domains are considered closed, because a value that is
    unsupported now may become supported later after generated molecules are
    added by :class:`PartialUnknownSolver`.

    :param template_index: Precomputed template-use index.
    :type template_index: TemplateUseIndex
    :param template_cache: Memoized template execution cache.
    :type template_cache: TemplateExecutionCache
    :param max_domain_product: Maximum number of input tuples to enumerate for a
        reaction side before skipping that side conservatively.
    :type max_domain_product: int
    :param allow_reuse: Whether two different letters may use the same concrete
        candidate value.
    :type allow_reuse: bool
    :param preserve_unknown: Whether the unknown token should be kept when a
        domain is pruned by rule support.
    :type preserve_unknown: bool
    :param formula_prefilter: Whether to prefilter input tuples by formula
        balance against current output-domain tuples.
    :type formula_prefilter: bool
    :param unknown_token: Token used for unknown assignments.
    :type unknown_token: str
    :param template_arity_mode: Template arity mode used by the upstream
        :class:`TemplateUseIndex`. Supported values are ``"exact"`` and
        ``"relaxed_intramolecular"``. This pruner never slices generated
        outputs; generated tuples must exactly match the abstract output side.
    :type template_arity_mode: str

    **Example**

    .. code-block:: python

        >>> pruner = RuleSupportPruner(index, cache, max_domain_product=10_000)
        >>> ok, changed = pruner.prune(problem, domains, assignment={})
    """

    def __init__(
        self,
        template_index: TemplateUseIndex,
        template_cache: TemplateExecutionCache,
        *,
        max_domain_product: int = 20_000,
        allow_reuse: bool = False,
        preserve_unknown: bool = True,
        formula_prefilter: bool = True,
        unknown_token: str = "__UNKNOWN__",
        template_arity_mode: str = "relaxed_intramolecular",
    ) -> None:
        self.template_index = template_index
        self.template_cache = template_cache
        self.max_domain_product = int(max_domain_product)
        self.allow_reuse = bool(allow_reuse)
        self.preserve_unknown = bool(preserve_unknown)
        self.formula_prefilter = bool(formula_prefilter)
        self.unknown_token = str(unknown_token)
        if template_arity_mode not in {"exact", "relaxed_intramolecular"}:
            raise ValueError(
                "template_arity_mode must be one of: 'exact', "
                "'relaxed_intramolecular'"
            )
        self.template_arity_mode = str(template_arity_mode)
        self._formula_tuple_cache: Dict[Tuple[int, Tuple[str, ...]], Optional[Tuple[Any, ...]]] = {}

    @staticmethod
    def expanded_side_letters(reaction: Reaction, side: str) -> Tuple[str, ...]:
        """
        Return a reaction side as letters expanded by stoichiometric coefficient.

        :param reaction: Reaction object.
        :type reaction: Reaction
        :param side: Either ``"lhs"`` or ``"rhs"``.
        :type side: str
        :return: Expanded side letters.
        :rtype: Tuple[str, ...]

        **Example**

        .. code-block:: python

            >>> rxn = Reaction.parse("2A+B>>C")
            >>> RuleSupportPruner.expanded_side_letters(rxn, "lhs")
            ('A', 'A', 'B')
        """
        out: List[str] = []
        for term in reaction.side(side):
            out.extend([str(term.letter)] * int(term.coeff))
        return tuple(out)

    @staticmethod
    def _tuple_consistent_with_repeated_letters(
        letters: Sequence[str],
        values: Sequence[str],
    ) -> bool:
        """
        Check that repeated letters receive the same value in an expanded tuple.

        :param letters: Expanded letters.
        :type letters: Sequence[str]
        :param values: Candidate values aligned with ``letters``.
        :type values: Sequence[str]
        :return: Whether repeated letters are value-consistent.
        :rtype: bool
        """
        seen: Dict[str, str] = {}
        for letter, value in zip(letters, values):
            key = str(letter)
            old = seen.get(key)
            if old is None:
                seen[key] = str(value)
            elif old != str(value):
                return False
        return True

    @staticmethod
    def _tuple_respects_all_different(
        letters: Sequence[str],
        values: Sequence[str],
        *,
        allow_reuse: bool,
    ) -> bool:
        """
        Check the all-different policy for distinct letters.

        Repeated stoichiometric occurrences of the same letter may share the
        same value. Distinct letters may share a value only when
        ``allow_reuse=True``.

        :param letters: Expanded letters.
        :type letters: Sequence[str]
        :param values: Candidate values aligned with ``letters``.
        :type values: Sequence[str]
        :param allow_reuse: Whether distinct letters may reuse a value.
        :type allow_reuse: bool
        :return: Whether the tuple satisfies the all-different policy.
        :rtype: bool
        """
        if allow_reuse:
            return True
        by_letter: Dict[str, str] = {}
        for letter, value in zip(letters, values):
            by_letter[str(letter)] = str(value)
        vals = list(by_letter.values())
        return len(vals) == len(set(vals))

    @staticmethod
    def _domain_product_size(value_lists: Sequence[Sequence[str]], limit: int) -> int:
        """
        Compute a Cartesian-product size with early cutoff.

        :param value_lists: Candidate lists to multiply.
        :type value_lists: Sequence[Sequence[str]]
        :param limit: Cutoff value.
        :type limit: int
        :return: Product size, possibly just above ``limit``.
        :rtype: int
        """
        total = 1
        for vals in value_lists:
            total *= max(1, len(vals))
            if total > limit:
                return total
        return total

    def _domain_values_for_letters(
        self,
        domains: Mapping[str, Set[str]],
        assignment: Mapping[str, str],
        letters: Sequence[str],
    ) -> List[List[str]]:
        """
        Build concrete candidate lists aligned with expanded letters.

        Unknown values are skipped because they cannot be executed by the
        chemistry backend. Assigned letters contribute singleton lists.

        :param domains: Current domains.
        :type domains: Mapping[str, Set[str]]
        :param assignment: Current partial assignment.
        :type assignment: Mapping[str, str]
        :param letters: Expanded side letters.
        :type letters: Sequence[str]
        :return: Candidate lists aligned with ``letters``.
        :rtype: List[List[str]]
        """
        values: List[List[str]] = []
        for letter in letters:
            sletter = str(letter)
            if sletter in assignment:
                value = str(assignment[sletter])
                values.append([] if value == self.unknown_token else [value])
            else:
                vals = [
                    str(v)
                    for v in domains.get(sletter, set())
                    if str(v) != self.unknown_token
                ]
                values.append(sorted(vals))
        return values

    def _formula_tuple(
        self,
        problem: object,
        values: Sequence[str],
    ) -> Optional[Tuple[Any, ...]]:
        """
        Return formula objects for candidate values, using a small local cache.

        If any value is missing from ``problem.fpool``, ``None`` is returned so
        callers can remain conservative.

        :param problem: Problem-like object exposing ``fpool``.
        :type problem: object
        :param values: Candidate IDs.
        :type values: Sequence[str]
        :return: Formula tuple or ``None``.
        :rtype: Optional[Tuple[Any, ...]]
        """
        key = (id(problem), tuple(str(v) for v in values))
        if key in self._formula_tuple_cache:
            return self._formula_tuple_cache[key]

        fpool = getattr(problem, "fpool", {})
        formulas: List[Any] = []
        for value in values:
            formula = fpool.get(str(value))
            if formula is None:
                self._formula_tuple_cache[key] = None
                return None
            formulas.append(formula)

        out = tuple(formulas)
        self._formula_tuple_cache[key] = out
        return out

    def _tuple_formula_possible(
        self,
        problem: object,
        reaction: Reaction,
        input_side: str,
        input_tuple: Sequence[str],
        output_domain_tuples: Set[Tuple[str, ...]],
    ) -> bool:
        """
        Conservative formula-balance prefilter for one input tuple.

        If formula information is missing, this method returns ``True`` so that
        support pruning does not become unsound.

        :param problem: Problem-like object exposing ``fpool``.
        :type problem: object
        :param reaction: Reaction being pruned.
        :type reaction: Reaction
        :param input_side: Complete side being used as input.
        :type input_side: str
        :param input_tuple: Candidate tuple for the input side.
        :type input_tuple: Sequence[str]
        :param output_domain_tuples: Candidate tuples for the opposite side.
        :type output_domain_tuples: Set[Tuple[str, ...]]
        :return: Whether at least one formula-balanced output tuple is possible.
        :rtype: bool
        """
        if not self.formula_prefilter:
            return True

        in_formulas = self._formula_tuple(problem, input_tuple)
        if in_formulas is None:
            return True

        for out_tuple in output_domain_tuples:
            out_formulas = self._formula_tuple(problem, out_tuple)
            if out_formulas is None:
                return True
            if input_side == "lhs":
                if formulas_equal(in_formulas, out_formulas):
                    return True
            else:
                if formulas_equal(out_formulas, in_formulas):
                    return True
        return False

    def prune(
        self,
        problem: object,
        domains: Dict[str, Set[str]],
        assignment: Mapping[str, str],
        *,
        reactions: Optional[Iterable[Reaction]] = None,
        allow_rhs_inference: bool = False,
        trace_events: Optional[List[PruningTrace]] = None,
        depth: Optional[int] = None,
        preview_limit: int = 10,
    ) -> Tuple[bool, bool]:
        """
        Prune domains using closed-domain template support.

        :param problem: SynDOKU problem-like object.
        :type problem: object
        :param domains: Mutable domains as ``letter -> set(candidate_id)``.
        :type domains: Dict[str, Set[str]]
        :param assignment: Current partial assignment.
        :type assignment: Mapping[str, str]
        :param reactions: Optional subset of reactions to inspect. Passing only
            dirty/incident reactions is the incremental mode used by
            :class:`PartialUnknownSolver`.
        :type reactions: Optional[Iterable[Reaction]]
        :param allow_rhs_inference: Whether RHS-complete sides may be used as
            pruning sources.
        :type allow_rhs_inference: bool
        :param trace_events: Optional trace-event sink.
        :type trace_events: Optional[List[PruningTrace]]
        :param depth: Optional search depth.
        :type depth: Optional[int]
        :param preview_limit: Maximum number of removed values per trace event.
        :type preview_limit: int
        :return: ``(ok, changed)``.
        :rtype: Tuple[bool, bool]
        """
        changed = False
        input_sides = ("lhs", "rhs") if allow_rhs_inference else ("lhs",)
        reaction_iterable = tuple(reactions) if reactions is not None else tuple(problem.reactions)

        for reaction in reaction_iterable:
            for input_side in input_sides:
                ok, changed_side = self._prune_reaction_side(
                    problem,
                    reaction,
                    input_side,
                    domains,
                    assignment,
                    trace_events=trace_events,
                    depth=depth,
                    preview_limit=preview_limit,
                )
                if not ok:
                    return False, changed
                changed = changed or changed_side

        return True, changed

    def _prune_reaction_side(
        self,
        problem: object,
        reaction: Reaction,
        input_side: str,
        domains: Dict[str, Set[str]],
        assignment: Mapping[str, str],
        *,
        trace_events: Optional[List[PruningTrace]],
        depth: Optional[int],
        preview_limit: int,
    ) -> Tuple[bool, bool]:
        """
        Prune one reaction side by template support.

        :param problem: Problem-like object.
        :type problem: object
        :param reaction: Reaction to inspect.
        :type reaction: Reaction
        :param input_side: Complete side used as input.
        :type input_side: str
        :param domains: Mutable domain mapping.
        :type domains: Dict[str, Set[str]]
        :param assignment: Current assignment.
        :type assignment: Mapping[str, str]
        :param trace_events: Optional trace sink.
        :type trace_events: Optional[List[PruningTrace]]
        :param depth: Optional search depth.
        :type depth: Optional[int]
        :param preview_limit: Removed-candidate preview limit.
        :type preview_limit: int
        :return: ``(ok, changed)``.
        :rtype: Tuple[bool, bool]
        """
        entries = self.template_index.get(reaction, input_side)
        if not entries:
            return True, False

        output_side = reaction.opposite_side(input_side)
        input_letters = self.expanded_side_letters(reaction, input_side)
        output_letters = self.expanded_side_letters(reaction, output_side)

        input_values_by_pos = self._domain_values_for_letters(domains, assignment, input_letters)
        output_values_by_pos = self._domain_values_for_letters(domains, assignment, output_letters)

        if any(not vals for vals in input_values_by_pos + output_values_by_pos):
            return False, False

        prod_size = self._domain_product_size(input_values_by_pos, self.max_domain_product)
        if prod_size > self.max_domain_product:
            logger.debug(
                "rule-support pruning skipped reaction=%s side=%s product=%d max=%d",
                reaction.rxn_str,
                input_side,
                prod_size,
                self.max_domain_product,
            )
            return True, False

        output_domain_tuples: Set[Tuple[str, ...]] = set()
        for tup in product(*output_values_by_pos):
            st = tuple(str(x) for x in tup)
            if not self._tuple_consistent_with_repeated_letters(output_letters, st):
                continue
            if not self._tuple_respects_all_different(
                output_letters,
                st,
                allow_reuse=self.allow_reuse,
            ):
                continue
            output_domain_tuples.add(st)

        if not output_domain_tuples:
            return False, False

        supported_by_letter: Dict[str, Set[str]] = {
            str(letter): set()
            for letter in set(input_letters) | set(output_letters)
        }
        any_support = False

        for input_tuple_raw in product(*input_values_by_pos):
            input_tuple = tuple(str(x) for x in input_tuple_raw)

            if not self._tuple_consistent_with_repeated_letters(input_letters, input_tuple):
                continue
            if not self._tuple_respects_all_different(
                input_letters,
                input_tuple,
                allow_reuse=self.allow_reuse,
            ):
                continue
            if not self._tuple_formula_possible(
                problem,
                reaction,
                input_side,
                input_tuple,
                output_domain_tuples,
            ):
                continue

            for template, use in entries:
                generated = self.template_cache.apply_use(template, input_tuple, use)
                matches = {
                    tuple(str(x) for x in out_tuple)
                    for out_tuple in generated
                    if len(out_tuple) == len(output_letters)
                    and tuple(str(x) for x in out_tuple) in output_domain_tuples
                    and self._tuple_consistent_with_repeated_letters(
                        output_letters,
                        tuple(str(x) for x in out_tuple),
                    )
                }
                if not matches:
                    continue

                any_support = True
                for letter, value in zip(input_letters, input_tuple):
                    supported_by_letter[str(letter)].add(str(value))
                for out_tuple in matches:
                    for letter, value in zip(output_letters, out_tuple):
                        supported_by_letter[str(letter)].add(str(value))

        if not any_support:
            return False, False

        changed = False
        for letter, supported in supported_by_letter.items():
            old = set(domains.get(letter, set()))
            if letter in assignment:
                if str(assignment[letter]) not in supported:
                    return False, changed
                continue

            new_domain = old & supported
            if self.preserve_unknown and self.unknown_token in old:
                new_domain.add(self.unknown_token)

            if not new_domain:
                return False, changed

            if new_domain != old:
                before = {letter: sorted(old)}
                domains[letter] = set(new_domain)
                changed = True
                if trace_events is not None:
                    trace_events.append(
                        PruningTrace.domain(
                            event="rule_support_prune",
                            reaction=reaction,
                            before=before,
                            after={letter: sorted(new_domain)},
                            depth=depth,
                            assignment=assignment,
                            reason="domain pruned by closed-domain template support",
                            meta={"side": input_side},
                            preview_limit=preview_limit,
                        )
                    )

        return True, changed
