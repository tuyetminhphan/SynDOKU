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


class TemplateMatch(Constraint):
    """
    Validate that a fully assigned reaction is realizable by at least one
    candidate Template (provided by rxn2temp) using SynReactor + Standardize.

    Assumptions
    -----------
    - assignment: Mapping[letter -> SMILES].
    - rxn2temp  : Mapping[Reaction -> List[Template]].
    - Standardize is used with remove_aam=True, ignore_stereo=True.

    Behavior
    --------
    - If any letter in the reaction is unassigned -> True (non-restrictive).
    - If fully assigned:
        * Build expected reaction SMILES ('LHS>>RHS', coeffs expanded).
        * For each candidate Template:
            - Run SynReactor(substrate=LHS, template=template.smirks, ...).
            - For each generated reaction string in `smarts_list`:
                Standardize both expected and generated reactions and compare
                LHS/RHS multisets. Accept on first match.
    """

    name: str = "TemplateMatch"

    def check(
        self,
        reaction: Reaction,
        assignment: Mapping[str, str],
        rxn2temp: Mapping[Reaction, List[Template]],
        **kwargs,
    ) -> bool:

        templates = rxn2temp.get(reaction, [])
        if not templates:
            return False

        # If any letter in the reaction is unassigned -> non-restrictive
        # (guard in case caller passes partial assignments)
        for term in (*reaction.lhs, *reaction.rhs):
            if term.letter not in assignment:
                return True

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
        """Expand by stoichiometric coefficients into a list of SMILES."""
        out: List[str] = []
        for term in side:
            smi = assignment[term.letter]
            out.extend([smi] * term.coeff)
        return out

    def _exp_rsmi(self, reaction: Reaction, assignment: Mapping[str, str]) -> str:
        lhs = ".".join(self._expand_side(reaction.lhs, assignment))
        rhs = ".".join(self._expand_side(reaction.rhs, assignment))
        return f"{lhs}>>{rhs}"

    @staticmethod
    def _template_smirks(tmpl: Any) -> Optional[str]:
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
        return Counter(
            canonicalize_smiles(m.strip())
            for m in str(side).split(".")
            if m.strip()
        )

    def _standardize(self, rsmi: str) -> Tuple[Counter, Counter]:
        """
        Standardize a reaction string and return canonical molecule multisets.

        The extra molecule-level canonicalization is important for partial-unknown
        RBL validation because equivalent butene/alcohol SMILES can be written in
        different directions by SynRBL, SynReactor, RDKit, or the input pool.
        """
        try:
            std_rsmi = Standardize().fit(rsmi, remove_aam=True, ignore_stereo=True)
        except TypeError:
            std_rsmi = Standardize().fit(rsmi, remove_aam=True)
        lhs_str, rhs_str = std_rsmi.split(">>", 1)
        return self._side_counter(lhs_str), self._side_counter(rhs_str)

    def _equiv(self, exp_rsmi: str, gen_rsmi: str) -> bool:
        lhs_exp, rhs_exp = self._standardize(exp_rsmi)
        lhs_gen, rhs_gen = self._standardize(gen_rsmi)
        return lhs_exp == lhs_gen and rhs_exp == rhs_gen
