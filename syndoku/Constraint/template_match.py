from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping, Tuple, List
from collections import Counter

from .base import Constraint
from ..Chem.reaction import Reaction, ReactionTerm
from ..Chem.template import Template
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

        exp_rsmi = self._exp_rsmi(reaction, assignment)
        lhs_substrate = exp_rsmi.split(">>", 1)[0]

        synreactor_kwargs = dict(
            invert=False,
            explicit_h=True,
            strategy="bt",
            automorphism=False,
        )
        if kwargs:
            synreactor_kwargs.update(kwargs)

        for tmpl in templates:
            reactor = SynReactor(
                substrate=lhs_substrate, template=tmpl.smirks, **synreactor_kwargs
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

    def _standardize(self, rsmi: str) -> Tuple[Counter, Counter]:
        """
        Standardize a reaction string and return (LHS multiset, RHS multiset).
        """
        std_rsmi = Standardize().fit(rsmi, remove_aam=True, ignore_stereo=True)
        lhs_str, rhs_str = std_rsmi.split(">>", 1)
        lhs = Counter(m.strip() for m in lhs_str.split(".") if m.strip())
        rhs = Counter(m.strip() for m in rhs_str.split(".") if m.strip())
        return lhs, rhs

    def _equiv(self, exp_rsmi: str, gen_rsmi: str) -> bool:
        lhs_exp, rhs_exp = self._standardize(exp_rsmi)
        lhs_gen, rhs_gen = self._standardize(gen_rsmi)
        return lhs_exp == lhs_gen and rhs_exp == rhs_gen
