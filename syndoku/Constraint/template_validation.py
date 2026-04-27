from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping, Tuple, List, Optional
from collections import Counter

from .base import Constraint
from ..Chem.reaction import Reaction, ReactionTerm
from ..Chem.template import Template
from ..Chem.utils import canonicalize_smiles
from synkit.Chem.Reaction.standardize import Standardize
from synkit.Synthesis.Reactor.syn_reactor import SynReactor


@dataclass(frozen=True)
class TemplateValidation(Constraint):
    """
    Validate that a fully assigned reaction is realizable by at least one
    candidate Template provided by :func:`rxn2temp`.

    The validation uses SynReactor to apply each candidate template to the
    assigned reaction substrate, then uses Standardize to compare generated
    reactions against the expected reaction.

    Behavior
    --------
    - If any letter in the reaction is unassigned, return ``True``.
    - If fully assigned:

      * Build expected reaction SMILES, using ``LHS>>RHS``.
      * Expand coefficients before building the SMILES string.
      * For each candidate Template:

        - Run SynReactor with ``substrate=LHS`` and ``template=template.smirks``.
        - For each generated reaction string in ``smarts_list``:

          + Standardize both expected and generated reactions.
          + Compare LHS and RHS multisets.
          + Accept on the first match.

    :param name: Constraint name.
    :type name: str

    **Example**

    .. code-block:: python

        >>> validation = TemplateValidation()
        >>> rxn = Reaction.parse("A+B>>C")
        >>> assignment = {
        ...     "A": "CCO",
        ...     "B": "O",
        ...     "C": "CC=O",
        ... }
        >>> candidates = rxn2temp([rxn], tpool)
        >>> validation.check(rxn, assignment, candidates)
        True
    """

    name: str = "TemplateValidation"

    def check(
        self,
        reaction: Reaction,
        assignment: Mapping[str, str],
        rxn2temp: Mapping[Reaction, List[Template]],
        **kwargs,
    ) -> bool:
        """
        Check whether a reaction assignment is compatible with at least one
        candidate template.

        :param reaction: Reaction to validate.
        :type reaction: Reaction
        :param assignment: Mapping from reaction letters to concrete SMILES.
        :type assignment: Mapping[str, str]
        :param rxn2temp: Mapping from ``Reaction.rxn_str`` to candidate Templates.
        :type rxn2temp: Mapping[str, List[Template]]
        :param kwargs: Additional options passed to SynReactor.
        :type kwargs: Any
        :return: ``True`` if the reaction is valid or not fully assigned.
        :rtype: bool
        """
        # If any letter in the reaction is unassigned -> non-restrictive
        # (guard in case caller passes partial assignments)
        for term in (*reaction.lhs, *reaction.rhs):
            if term.letter not in assignment:
                return True

        templates = rxn2temp.get(reaction.rxn_str, [])
        if not templates:
            return False

        exp_rsmi = self._exp_rsmi(reaction, assignment)
        lhs_substrate = exp_rsmi.split(">>", 1)[0]

        base_kwargs = dict(
            invert=False,
            strategy="bt",
            automorphism=False,
        )

        # If caller explicitly provides explicit_h / implicit_temp, honor that single config.
        caller_overrides_h = ("explicit_h" in kwargs) or ("implicit_temp" in kwargs)

        if caller_overrides_h:
            configs = [dict(base_kwargs, **kwargs)]
        else:
            configs = [
                dict(base_kwargs, explicit_h=True, implicit_temp=False, **kwargs),
                dict(base_kwargs, explicit_h=False, implicit_temp=True, **kwargs),
            ]

        for tmpl in templates:
            smirks = self._template_smirks(tmpl)
            if smirks is None:
                continue
            for synreactor_kwargs in configs:
                reactor = SynReactor(
                    substrate=lhs_substrate, template=smirks, **synreactor_kwargs
                )
                for rsmi in reactor.smarts_list:
                    if self._equiv(exp_rsmi, rsmi):
                        return True

        return False

    # ---------- helpers ----------

    @staticmethod
    def _expand_side(
        side: Tuple[ReactionTerm, ...],
        assignment: Mapping[str, str],
    ) -> List[str]:
        """
        Expand a reaction side by stoichiometric coefficients.

        :param side: Reaction side.
        :type side: Tuple[ReactionTerm, ...]
        :param assignment: Mapping from letters to SMILES.
        :type assignment: Mapping[str, str]
        :return: Expanded list of SMILES.
        :rtype: List[str]
        """
        out: List[str] = []

        for term in side:
            smi = assignment[term.letter]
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
        :type reaction: Reaction
        :param assignment: Mapping from letters to SMILES.
        :type assignment: Mapping[str, str]
        :return: Expected reaction SMILES.
        :rtype: str
        """
        lhs = ".".join(self._expand_side(reaction.lhs, assignment))
        rhs = ".".join(self._expand_side(reaction.rhs, assignment))
        return f"{lhs}>>{rhs}"

    @staticmethod
    def _template_smirks(tmpl: Any) -> Optional[str]:
        """
        Extract a SMIRKS string from a Template-like object.

        :param tmpl: Template-like object.
        :type tmpl: Any
        :return: SMIRKS string, if available.
        :rtype: Optional[str]
        """
        if tmpl is None:
            return None

        if hasattr(tmpl, "smirks"):
            return str(getattr(tmpl, "smirks"))

        text = str(tmpl)

        if ">>" in text or text.count(">") == 2:
            return text

        return None

    @classmethod
    def _side_counter(cls, side: str) -> Counter:
        """
        Convert one side of a reaction SMILES into a canonical molecule multiset.

        :param side: Dot-separated reaction side string.
        :type side: str
        :return: Canonical molecule counter.
        :rtype: Counter
        """
        return Counter(
            canonicalize_smiles(m.strip())
            for m in str(side).split(".")
            if m.strip()
        )

    def _standardize(self, rsmi: str) -> Tuple[Counter, Counter]:
        """
        Standardize a reaction string and return canonical molecule multisets.

        The extra molecule-level canonicalization is important because
        equivalent molecules can be written in different directions by
        SynReactor, RDKit, or the input pool.

        :param rsmi: Reaction SMILES string.
        :type rsmi: str
        :return: Canonical LHS and RHS molecule counters.
        :rtype: Tuple[Counter, Counter]
        """
        try:
            std_rsmi = Standardize().fit(
                rsmi,
                remove_aam=True,
                ignore_stereo=True,
            )
        except TypeError:
            std_rsmi = Standardize().fit(rsmi, remove_aam=True)

        lhs_str, rhs_str = std_rsmi.split(">>", 1)

        return self._side_counter(lhs_str), self._side_counter(rhs_str)

    def _equiv(self, exp_rsmi: str, gen_rsmi: str) -> bool:
        """
        Check whether expected and generated reaction SMILES are equivalent.

        :param exp_rsmi: Expected reaction SMILES.
        :type exp_rsmi: str
        :param gen_rsmi: Generated reaction SMILES.
        :type gen_rsmi: str
        :return: ``True`` if equivalent.
        :rtype: bool
        """
        lhs_exp, rhs_exp = self._standardize(exp_rsmi)
        lhs_gen, rhs_gen = self._standardize(gen_rsmi)

        return lhs_exp == lhs_gen and rhs_exp == rhs_gen
