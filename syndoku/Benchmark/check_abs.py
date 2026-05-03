from __future__ import annotations

from typing import Dict, Any, Optional, Mapping, List, Tuple

from .load_data import from_abstract
from .make_abs import AbstractedNetwork
from ..Opt.problem import Problem

from ..Chem.reaction import Reaction, ReactionNetwork
from ..Chem.formula import HillFormula
from ..Chem.template import Template
from ..TempConstraint.applicability import rxn2temp

from ..Constraint.atom_balance import AtomBalance
from ..Constraint.dbe_identity import DBEIdentity
from ..Constraint.template_validation import TemplateValidation


def formula_assignment_from_abstract(
    net: "AbstractedNetwork",
) -> Dict[str, HillFormula]:
    """
    Build assignment letter -> HillFormula using the ground-truth mapping
    (letter -> SMILES) contained in AbstractedNetwork.ground_truth.
    """
    out: Dict[str, HillFormula] = {}
    for letter, smiles in (net.ground_truth or {}).items():
        out[letter] = HillFormula.from_smiles(smiles, sum_comp=True)
    return out


def smiles_assignment_from_abstract(net: "AbstractedNetwork") -> Dict[str, str]:
    """Build assignment letter -> SMILES from AbstractedNetwork.ground_truth."""
    return dict(net.ground_truth or {})


# reconstruct reaction SMILES from abstract reaction + ground truth
def _rxn_to_rsmi_from_ground_truth(
    rxn: Reaction,
    ground_truth: Mapping[str, str],
    *,
    mol_join: str = ".",
) -> str:
    """
    Reconstruct reaction SMILES like "A.B>>C.D" from an abstract Reaction object
    and a ground-truth mapping {letter -> smiles}.

    Expands stoichiometric coefficients (e.g., 2A -> "smilesA.smilesA").
    """

    def expand_side(terms) -> List[str]:
        out: List[str] = []
        for t in terms:
            smi = ground_truth.get(t.letter)
            if smi is None:
                raise KeyError(f"Missing ground-truth SMILES for letter '{t.letter}'")
            out.extend([smi] * int(t.coeff))
        return out

    left = mol_join.join(expand_side(rxn.lhs))
    right = mol_join.join(expand_side(rxn.rhs))
    return f"{left}>>{right}"


def check_atom_conservation_abstract(
    net: "AbstractedNetwork",
    *,
    assignment: Optional[Mapping[str, HillFormula]] = None,
    return_rsmi: bool = False,
) -> Tuple[Dict[str, bool], List[str]]:
    """
    Returns (result, not_pass) for each abstract reaction.

    If return_rsmi=True:
      - keys in result and entries in not_pass are reconstructed reaction SMILES
        using net.ground_truth (letter->SMILES), e.g. "O.O=C>>..."
    Else:
      - keys are str(rxn) (Reaction(...)) and not_pass contains those strings.
    """
    prob, gt = from_abstract(net, detect_symmetry=False, build_mass_poset=False)
    assign = (
        dict(assignment)
        if assignment is not None
        else formula_assignment_from_abstract(net)
    )
    ab = AtomBalance()

    gt = net.ground_truth or {}
    result: Dict[str, bool] = {}
    not_pass: List[str] = []

    for rxn in prob.reactions:
        ok = ab.check(rxn, assign)
        key = _rxn_to_rsmi_from_ground_truth(rxn, gt) if return_rsmi else str(rxn)
        result[key] = ok
        if not ok:
            not_pass.append(key)

    return result, not_pass


def check_dbe_identity_abstract(
    net: "AbstractedNetwork",
    *,
    assignment: Optional[Mapping[str, HillFormula]] = None,
    return_rsmi: bool = False,
) -> Tuple[Dict[str, bool], List[str]]:
    """
    Returns (result, not_pass) for each abstract reaction.

    If return_rsmi=True:
      - keys in result and entries in not_pass are reconstructed reaction SMILES
        using net.ground_truth (letter->SMILES).
    """
    prob, gt = from_abstract(net, detect_symmetry=False, build_mass_poset=False)
    assign = (
        dict(assignment)
        if assignment is not None
        else formula_assignment_from_abstract(net)
    )
    dbe_c = DBEIdentity()

    gt = net.ground_truth or {}
    result: Dict[str, bool] = {}
    not_pass: List[str] = []

    for rxn in prob.reactions:
        ok = dbe_c.check(rxn, assign)
        key = _rxn_to_rsmi_from_ground_truth(rxn, gt) if return_rsmi else str(rxn)
        result[key] = ok
        if not ok:
            not_pass.append(key)

    return result, not_pass


def check_template_match_abstract(
    net: "AbstractedNetwork",
    *,
    assignment: Optional[Mapping[str, str]] = None,
    map_rxn2temp: Optional[Mapping[Reaction, List[Template]]] = None,
    explicit_h: Optional[bool] = None,
    implicit_temp: Optional[bool] = None,
    return_rsmi: bool = False,
    **kwargs,
) -> Tuple[Dict[str, Optional[bool]], List[str]]:
    """
    Returns (result, not_pass).

    - result maps reaction -> True/False/None
      * None means "cannot evaluate" because we don't have templates for that reaction.
    - If return_rsmi=True, reaction keys / not_pass entries are reconstructed reaction SMILES
      using net.ground_truth (letter->SMILES).
    """
    prob, gt = from_abstract(net, detect_symmetry=False, build_mass_poset=False)
    assign = (
        dict(assignment)
        if assignment is not None
        else smiles_assignment_from_abstract(net)
    )

    if map_rxn2temp is None:
        map_rxn2temp = rxn2temp(prob.reactions, prob.tpool, relaxed=True)

    tm = TemplateValidation()
    tm_kwargs = dict(kwargs)
    if explicit_h is not None:
        tm_kwargs["explicit_h"] = explicit_h
    if implicit_temp is not None:
        tm_kwargs["implicit_temp"] = implicit_temp

    gt = net.ground_truth or {}
    result: Dict[str, Optional[bool]] = {}
    not_pass: List[str] = []

    for rxn in prob.reactions:
        templates = map_rxn2temp.get(rxn.rxn_str, "")
        key = _rxn_to_rsmi_from_ground_truth(rxn, gt) if return_rsmi else rxn

        if not templates:
            result[key] = None
            continue

        ok = tm.check(rxn, assign, map_rxn2temp, **tm_kwargs)
        result[key] = ok

        if ok is False:
            not_pass.append(key)

    return result, not_pass


def check_all_abstract(
    net: "AbstractedNetwork",
    *,
    do_template: bool = True,
    explicit_h: Optional[bool] = None,
    implicit_temp: Optional[bool] = None,
    template_kwargs: Optional[dict] = None,
    return_rsmi: bool = False,
) -> Dict[str, Dict[str, Optional[bool]]]:
    """
    Returns:
      {
        "<reaction_key>": {"atom_balance": True, "dbe_identity": True, "template_match": True/False/None},
        ...
      }

    If return_rsmi=True, <reaction_key> is reconstructed reaction SMILES using net.ground_truth.
    """
    atom_res, _ = check_atom_conservation_abstract(net, return_rsmi=return_rsmi)
    dbe_res, _ = check_dbe_identity_abstract(net, return_rsmi=return_rsmi)

    result: Dict[str, Dict[str, Optional[bool]]] = {}
    keys = set(atom_res) | set(dbe_res)
    for k in keys:
        result[k] = {
            "atom_balance": atom_res.get(k),
            "dbe_identity": dbe_res.get(k),
        }

    if do_template:
        tm_res, _ = check_template_match_abstract(
            net,
            explicit_h=explicit_h,
            implicit_temp=implicit_temp,
            return_rsmi=return_rsmi,
            **(template_kwargs or {}),
        )
        for k, v in tm_res.items():
            result.setdefault(k, {})
            result[k]["template_match"] = v

    return result
