"""Validate assignments against reaction transformation rules."""

from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Tuple, List, Optional, Sequence
from collections import Counter
from functools import lru_cache
from inspect import signature

from .base import Constraint
from ..chem.reaction import Reaction, ReactionTerm
from ..chem.template import Template
from ..chem.utils import canonicalize_smiles, standardize_rsmi
from ..utils.trace import PruningTrace
from synkit.Synthesis.Reactor.syn_reactor import SynReactor
from synkit.IO import rsmi_to_its
from synkit.Rule import SynRule

_SUPPORTS_EXPLICIT_ITS_FORMAT = "format" in signature(rsmi_to_its).parameters
_SYNREACTOR_PARAMETERS = signature(SynReactor).parameters
logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _legacy_typesgh_rule(rule: str) -> str | SynRule:
    """Parse one legacy string rule as a reusable ``typesGH`` SynRule."""
    if not _SUPPORTS_EXPLICIT_ITS_FORMAT:
        # Preserve the original SynKit <= 1.1 execution path. Reusing a
        # pre-built SynRule is slower with that implementation.
        return rule

    graph = rsmi_to_its(rule, format="typesGH")
    return SynRule(graph, format="typesGH")


def clear_template_validation_caches() -> None:
    """
    Clear the process-global legacy rule-conversion cache.
    Execution and signature caches already start empty on every new
    :class:`TemplateValidation` instance. This resets the remaining cache that
    otherwise persists across benchmark configurations.

    **Example**

    .. code-block:: pycon

        >>> from syndoku.validation.template_validation import clear_template_validation_caches
        >>> clear_template_validation_caches() is None
        True
    """
    _legacy_typesgh_rule.cache_clear()


@dataclass(frozen=True)
class TemplateValidation(Constraint):
    """
    Validate that a fully assigned reaction is realizable by at least one
    candidate Template provided by
    :func:`~syndoku.templates.applicability.rxn2temp`.

    The validation uses SynReactor to apply each candidate template to the
    assigned reaction substrate, then uses Standardize to compare generated
    reactions against the expected reaction.

    - If any entity label in the reaction is unassigned, return ``True``.
    - If fully assigned:

      * Build expected reaction SMILES, using ``LHS>>RHS``.
      * Expand coefficients before building the SMILES string.
      * For each candidate Template:

        - Run SynReactor with ``substrate=LHS`` and ``template=template.smirks``.
        - For each generated reaction string in ``smarts_list``:

          + Standardize both expected and generated reactions.
          + Compare LHS and RHS multisets.
          + Accept on the first match.

    :param name: Constraint name shown in validation traces.
    :param explicit_h: Override SynReactor's explicit-hydrogen mode.
    :param implicit_temp: Override SynReactor's implicit-template mode.
    :param automorphism: Enable SynReactor's automorphism handling during execution.
    :param dedup_its: Request ITS deduplication when supported by the SynReactor version.
    :param suppress_synkit_info: Suppress SynReactor INFO output while a
        template is executed.
    :param serialization_errors: SynReactor raw ITS serialization failure
        policy. The default ``"skip"`` ignores unserializable applications.
    :param last_traces: Storage for trace events from the latest traced check.
    :param execution_cache: Cached outputs from previous template applications.
    :param signature_cache: Cached reactant and product signatures for reaction strings.
    :param cache_hits: Mutable counter for execution cache hits.
    :param cache_misses: Mutable counter for execution cache misses.

    **Example**

    .. code-block:: pycon

        >>> from syndoku.models import ProblemBuilder
        >>> from syndoku.templates.applicability import rxn2temp
        >>> problem = ProblemBuilder.from_strings(
        ...     reactions=["A>>A"],
        ...     molecular_structures=["C"],
        ...     rules={"T1": "[C:1]>>[C:1]"},
        ... )
        >>> candidates = rxn2temp(problem.network, problem.rules)
        >>> reaction = problem.network.reactions[0]
        >>> TemplateValidation().check(reaction, {"A": "C"}, candidates)
        True
    """

    name: str = "TemplateValidation"
    explicit_h: Optional[bool] = None
    implicit_temp: Optional[bool] = None
    automorphism: bool = False
    dedup_its: bool = False
    serialization_errors: str = "skip"
    suppress_synkit_info: bool = True
    last_traces: List[PruningTrace] = field(
        default_factory=list,
        compare=False,
        repr=False,
    )
    execution_cache: Dict[
        Tuple[Any, ...],
        Tuple[Tuple[str, Tuple[Counter, Counter]], ...],
    ] = field(
        default_factory=dict,
        compare=False,
        repr=False,
    )
    signature_cache: Dict[str, Tuple[Counter, Counter]] = field(
        default_factory=dict,
        compare=False,
        repr=False,
    )
    cache_hits: List[int] = field(
        default_factory=lambda: [0],
        compare=False,
        repr=False,
    )
    cache_misses: List[int] = field(
        default_factory=lambda: [0],
        compare=False,
        repr=False,
    )

    def check(  # noqa: C901
        self,
        reaction: Reaction,
        assignment: Mapping[str, str],
        rxn2temp: Mapping[str, Sequence[Template]],
        *,
        traces: bool = False,
        depth: Optional[int] = None,
        **kwargs: Any,
    ) -> bool:
        """
        Check whether a reaction assignment is compatible with at least one
        candidate template.

        :param reaction: Reaction to validate.
        :param assignment: Mapping from reaction entity labels to concrete SMILES.
        :param rxn2temp: Candidate templates keyed by ``Reaction.rxn_str``.
        :param traces: Whether to record pruning trace events.
        :param depth: Optional search depth for trace events.
        :param kwargs: Additional options passed to SynReactor.
        :return: ``True`` if the reaction is valid or not fully assigned.

        **Example**

        .. code-block:: pycon

            >>> template = Template.from_rule("T1", "[C:1]>>[C:1]")
            >>> reaction = Reaction.parse("A>>A")
            >>> candidates = {reaction.rxn_str: [template]}
            >>> TemplateValidation().check(reaction, {"A": "C"}, candidates)
            True
        """
        if traces:
            self.last_traces.clear()

        # If any entity_label in the reaction is unassigned -> non-restrictive
        # (guard in case caller passes partial assignments)
        for term in (*reaction.lhs, *reaction.rhs):
            if term.entity_label not in assignment:
                if traces:
                    self.last_traces.append(
                        PruningTrace.exact(
                            event="template_validation_skipped",
                            reaction=reaction,
                            constraint=self.name,
                            assignment={
                                str(entity_label): str(value)
                                for entity_label, value in assignment.items()
                            },
                            result=True,
                            depth=depth,
                            reason="reaction is not fully assigned",
                            meta={
                                "missing_entity_label": str(term.entity_label),
                                "missing_letter": str(term.entity_label),
                            },
                        )
                    )
                return True

        templates = rxn2temp.get(reaction.rxn_str, [])
        if not templates:
            logger.debug(
                "Template validation rejected assignment | reaction=%s "
                "reason=no_templates",
                reaction.rxn_str,
            )
            if traces:
                self.last_traces.append(
                    PruningTrace.exact(
                        event="template_validation_failed",
                        reaction=reaction,
                        constraint=self.name,
                        assignment={
                            str(entity_label): str(value)
                            for entity_label, value in assignment.items()
                        },
                        result=False,
                        depth=depth,
                        reason="no candidate templates for reaction",
                        meta={
                            "template_count": 0,
                        },
                    )
                )
            return False

        exp_rsmi = self._exp_rsmi(reaction, assignment)
        lhs_substrate = exp_rsmi.split(">>", 1)[0]
        expected_signature = self._rxn_counter(exp_rsmi)

        base_kwargs: Dict[str, Any] = dict(
            invert=False,
            strategy="bt",
            automorphism=self.automorphism,
        )

        if "serialization_errors" in _SYNREACTOR_PARAMETERS:
            base_kwargs["serialization_errors"] = self.serialization_errors

        if "dedup_its" in _SYNREACTOR_PARAMETERS:
            base_kwargs["dedup_its"] = self.dedup_its
        elif "deduplicate_its" in _SYNREACTOR_PARAMETERS:
            base_kwargs["deduplicate_its"] = self.dedup_its

        explicit_h = kwargs.pop("explicit_h", self.explicit_h)
        implicit_temp = kwargs.pop("implicit_temp", self.implicit_temp)
        configured_h = explicit_h is not None or implicit_temp is not None

        if configured_h:
            if explicit_h is None:
                explicit_h = not bool(implicit_temp)
            if implicit_temp is None:
                implicit_temp = not bool(explicit_h)
            if explicit_h and implicit_temp:
                raise ValueError("explicit_h and implicit_temp cannot both be True.")
            configs = [
                dict(
                    base_kwargs,
                    explicit_h=bool(explicit_h),
                    implicit_temp=bool(implicit_temp),
                    **kwargs,
                )
            ]
        else:
            configs = [
                dict(base_kwargs, explicit_h=False, implicit_temp=False, **kwargs),
                dict(base_kwargs, explicit_h=False, implicit_temp=True, **kwargs),
            ]

        checked_templates = 0
        checked_reactions = 0

        for tmpl in templates:
            template_payload = self._template_payload(tmpl)
            if template_payload is None:
                continue

            checked_templates += 1

            for synreactor_kwargs in configs:
                cache_key = self._execution_cache_key(
                    lhs_substrate,
                    tmpl,
                    template_payload,
                    synreactor_kwargs,
                )
                generated = self.execution_cache.get(cache_key)

                if generated is None:
                    previous_disable = logging.root.manager.disable
                    try:
                        if self.suppress_synkit_info:
                            logging.disable(max(previous_disable, logging.INFO))
                        reactor = SynReactor(
                            substrate=lhs_substrate,
                            template=template_payload,
                            **synreactor_kwargs,
                        )
                        generated = tuple(
                            (rsmi, self._rxn_counter(rsmi))
                            for rsmi in reactor.smarts_list
                        )
                    finally:
                        if self.suppress_synkit_info:
                            logging.disable(previous_disable)
                    self.execution_cache[cache_key] = generated
                    self.cache_misses[0] += 1
                    logger.debug(
                        "Template execution cache miss | reaction=%s " "generated=%d",
                        reaction.rxn_str,
                        len(generated),
                    )
                else:
                    self.cache_hits[0] += 1
                    logger.debug(
                        "Template execution cache hit | reaction=%s " "generated=%d",
                        reaction.rxn_str,
                        len(generated),
                    )

                for rsmi, generated_signature in generated:
                    checked_reactions += 1

                    if expected_signature == generated_signature:
                        logger.debug(
                            "Template validation passed | reaction=%s "
                            "templates_checked=%d reactions_checked=%d",
                            reaction.rxn_str,
                            checked_templates,
                            checked_reactions,
                        )
                        if traces:
                            self.last_traces.append(
                                PruningTrace.exact(
                                    event="template_validation_passed",
                                    reaction=reaction,
                                    constraint=self.name,
                                    assignment={
                                        str(entity_label): str(value)
                                        for entity_label, value in assignment.items()
                                    },
                                    result=True,
                                    depth=depth,
                                    reason=None,
                                    meta={
                                        "expected_rsmi": exp_rsmi,
                                        "matched_rsmi": rsmi,
                                        "matched_template": getattr(
                                            tmpl,
                                            "tid",
                                            str(tmpl),
                                        ),
                                        "checked_templates": checked_templates,
                                        "checked_reactions": checked_reactions,
                                    },
                                )
                            )
                        return True

        logger.debug(
            "Template validation rejected assignment | reaction=%s "
            "templates_checked=%d reactions_checked=%d",
            reaction.rxn_str,
            checked_templates,
            checked_reactions,
        )

        if traces:
            self.last_traces.append(
                PruningTrace.exact(
                    event="template_validation_failed",
                    reaction=reaction,
                    constraint=self.name,
                    assignment={
                        str(label): str(value) for label, value in assignment.items()
                    },
                    result=False,
                    depth=depth,
                    reason="no generated reaction matched expected reaction",
                    meta={
                        "expected_rsmi": exp_rsmi,
                        "template_count": len(templates),
                        "checked_templates": checked_templates,
                        "checked_reactions": checked_reactions,
                    },
                )
            )

        return False

    @staticmethod
    def _execution_cache_key(
        substrate: str,
        tmpl: Any,
        payload: Any,
        reactor_kwargs: Mapping[str, Any],
    ) -> Tuple[Any, ...]:
        """Return a stable key for one template execution."""
        template_id = getattr(tmpl, "tid", None)
        payload_key = payload if isinstance(payload, str) else id(payload)
        options = tuple(
            sorted((str(key), repr(value)) for key, value in reactor_kwargs.items())
        )
        return (str(substrate), str(template_id), payload_key, options)

    # ---------- helpers ----------

    @staticmethod
    def _expand_side(
        side: Tuple[ReactionTerm, ...],
        assignment: Mapping[str, str],
    ) -> List[str]:
        """
        Expand a reaction side by stoichiometric coefficients.

        :param side: Reaction side.
        :param assignment: Mapping from entity labels to SMILES.
        :return: Expanded list of SMILES.
        """
        out: List[str] = []

        for term in side:
            smi = assignment[term.entity_label]
            out.extend([smi] * term.coeff)

        return out

    def _exp_rsmi(
        self,
        reaction: Reaction,
        assignment: Mapping[str, str],
    ) -> str:
        """
        Build the expected reaction SMILES from a Reaction and assignment.

        :param reaction: Reaction to expand.
        :param assignment: Mapping from entity labels to SMILES.
        :return: Expected reaction SMILES.
        """
        lhs = ".".join(self._expand_side(reaction.lhs, assignment))
        rhs = ".".join(self._expand_side(reaction.rhs, assignment))
        return f"{lhs}>>{rhs}"

    @staticmethod
    def _template_payload(tmpl: Any) -> Optional[Any]:
        """
        Extract the object passed to SynReactor as ``template=...``.

        Priority:

        1. ``tmpl.rc`` if available
        2. ``tmpl.template`` if available
        3. ``tmpl.rule`` if available
        4. ``tmpl.smirks`` for backward compatibility
        5. raw string fallback

        :param tmpl: Template-like object.
        :return: NetworkX graph or rule string.
        """
        if tmpl is None:
            return None

        rc = getattr(tmpl, "rc", None)
        if rc is not None:
            return rc

        if hasattr(tmpl, "template"):
            value = getattr(tmpl, "template")
            payload = value() if callable(value) else value
            if payload is not None:
                text = str(payload).strip() if isinstance(payload, str) else None
                if text and (">>" in text or text.count(">") == 2):
                    return _legacy_typesgh_rule(text)
                return payload

        for attr in ("rule", "smirks"):
            if hasattr(tmpl, attr):
                value = getattr(tmpl, attr)
                payload = value() if callable(value) else value
                if payload is not None:
                    text = str(payload).strip() if isinstance(payload, str) else None
                    if text and (">>" in text or text.count(">") == 2):
                        return _legacy_typesgh_rule(text)
                    return payload

        if isinstance(tmpl, str):
            text = tmpl.strip()
            if ">>" in text or text.count(">") == 2:
                return _legacy_typesgh_rule(text)

        return None

    @classmethod
    def _side_counter(cls, side: str) -> Counter:
        """
        Convert one side of a reaction SMILES into a canonical molecule multiset.

        :param side: Dot-separated reaction side string.
        :return: Canonical molecule counter.
        """
        return Counter(
            canonicalize_smiles(m.strip()) for m in str(side).split(".") if m.strip()
        )

    def _rxn_counter(self, rsmi: str) -> Tuple[Counter, Counter]:
        """
        Standardize a reaction string and return canonical molecule multisets.

        The extra molecule-level canonicalization is important because
        equivalent molecules can be written in different directions by
        SynReactor, RDKit, or the input pool.

        :param rsmi: Reaction SMILES string.
        :return: Canonical LHS and RHS molecule counters.
        """
        cached = self.signature_cache.get(rsmi)
        if cached is not None:
            return cached

        std_rsmi = standardize_rsmi(rsmi, remove_aam=True, ignore_stereo=True)
        lhs_str, rhs_str = std_rsmi.split(">>", 1)
        reaction_signature = (
            self._side_counter(lhs_str),
            self._side_counter(rhs_str),
        )
        self.signature_cache[rsmi] = reaction_signature
        return reaction_signature

    def _equiv(self, exp_rsmi: str, gen_rsmi: str) -> bool:
        """
        Check whether expected and generated reaction SMILES are equivalent.

        :param exp_rsmi: Expected reaction SMILES.
        :param gen_rsmi: Generated reaction SMILES.
        :return: ``True`` if equivalent.
        """
        lhs_exp, rhs_exp = self._rxn_counter(exp_rsmi)
        lhs_gen, rhs_gen = self._rxn_counter(gen_rsmi)

        return lhs_exp == lhs_gen and rhs_exp == rhs_gen
