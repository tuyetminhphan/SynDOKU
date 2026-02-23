from __future__ import annotations

from typing import Dict, Any, Optional, Mapping, List, Tuple

from .load_data import from_abstract
from .make_abs import AbstractedNetwork
from ..Opt.problem import Problem

from ..Chem.reaction import Reaction, ReactionNetwork
from ..Chem.formula import HillFormula
from ..Chem.template import Template, rxn2temp

from ..Constraint.atom_balance import AtomBalance
from ..Constraint.dbe_identity import DBEIdentity
from ..Constraint.template_match import TemplateMatch


def formula_assignment_from_abstract(net: "AbstractedNetwork") -> Dict[str, HillFormula]:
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


def check_atom_conservation_abstract(
    net: "AbstractedNetwork",
    *,
    assignment: Optional[Mapping[str, HillFormula]] = None,
) -> Dict[str, bool]:
    """
    Returns {reaction_str: bool} for each abstract reaction like 'A+B>>C+D'.

    Uses your existing AtomBalance constraint.
    """
    prob = from_abstract(net, detect_symmetry=False, build_mass_poset=False)
    assign = dict(assignment) if assignment is not None else formula_assignment_from_abstract(net)
    ab = AtomBalance()

    result = {str(rxn): ab.check(rxn, assign) for rxn in prob.reactions}

    not_pass = []
    for rxn, res in result.items():
        if not res:
            not_pass.append(rxn)

    return result, not_pass


def check_dbe_identity_abstract(
    net: "AbstractedNetwork",
    *,
    assignment: Optional[Mapping[str, HillFormula]] = None,
) -> Dict[str, bool]:
    """
    Returns {reaction_str: bool} for each abstract reaction.

    Uses your existing DBEIdentity constraint.
    """
    prob = from_abstract(net, detect_symmetry=False, build_mass_poset=False)
    assign = dict(assignment) if assignment is not None else formula_assignment_from_abstract(net)
    dbe_c = DBEIdentity()

    result = {str(rxn): dbe_c.check(rxn, assign) for rxn in prob.reactions}

    not_pass = []
    for rxn, res in result.items():
        if not res:
            not_pass.append(rxn)

    return result, not_pass



def check_template_match_abstract(
    net: "AbstractedNetwork",
    *,
    assignment: Optional[Mapping[str, str]] = None,
    map_rxn2temp: Optional[Mapping[Reaction, List[Template]]] = None,
    explicit_h: Optional[bool] = None,
    implicit_temp: Optional[bool] = None,
    **kwargs,
) -> Tuple[Dict[str, Optional[bool]], List]:
    """
    Returns {reaction_str: True/False/None}.

    - None means "cannot evaluate" because we don't have templates for that reaction.
    - Uses your existing TemplateMatch constraint.

    Notes about templates:
    - If you already have rxn2temp prepared, pass it.
    - Else we try to build it from net.tpool by matching keys with str(Reaction).
      This works only if net.tpool is keyed by reaction-string (recommended).
    """
    prob = from_abstract(net, detect_symmetry=False, build_mass_poset=False)
    assign = dict(assignment) if assignment is not None else smiles_assignment_from_abstract(net)

    if map_rxn2temp is None:
        map_rxn2temp = rxn2temp(prob.reactions, prob.tpool)

    tm = TemplateMatch()
    tm_kwargs = dict(kwargs)
    if explicit_h is not None:
        tm_kwargs["explicit_h"] = explicit_h
    if implicit_temp is not None:
        tm_kwargs["implicit_temp"] = implicit_temp

    result: Dict[str, Optional[bool]] = {}
    for rxn in prob.reactions:
        templates = map_rxn2temp.get(rxn, [])
        if not templates:
            result[str(rxn)] = None
            continue
        result[str(rxn)] = tm.check(rxn, assign, map_rxn2temp, **tm_kwargs)

    not_pass = []
    for rxn, res in result.items():
        if not res:
            not_pass.append(rxn)

    return result, not_pass


def check_all_abstract(
    net: "AbstractedNetwork",
    *,
    do_template: bool = True,
    explicit_h: Optional[bool] = None,
    implicit_temp: Optional[bool] = None,
    template_kwargs: Optional[dict] = None,
) -> Dict[str, Dict[str, Optional[bool]]]:
    """
    Returns:
      {
        "A+B>>C": {"atom_balance": True, "dbe_identity": True, "template_match": True/False/None},
        ...
      }
    """
    atom_res, _ = check_atom_conservation_abstract(net)
    dbe_res, _ = check_dbe_identity_abstract(net)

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
            **(template_kwargs or {}),
        )
        for k, v in tm_res.items():
            result.setdefault(k, {})
            result[k]["template_match"] = v

    return result