"""Validate abstract reaction networks before benchmark execution."""

from __future__ import annotations

from typing import Dict, Any, Optional, Mapping, List, Tuple

from .load_data import from_abstract
from .make_abs import AbstractedNetwork
from ..chem.reaction import Reaction
from ..chem.formula import HillFormula
from ..chem.template import Template
from ..templates.applicability import rxn2temp

from ..validation.atom_balance import AtomBalance
from ..validation import TemplateValidation


def formula_assignment_from_abstract(
    net: "AbstractedNetwork",
) -> Dict[str, HillFormula]:
    """
    Build assignment entity label -> HillFormula using the ground-truth mapping
    (entity label -> SMILES) contained in AbstractedNetwork.ground_truth.

    :param net: Abstracted network and its ground-truth assignment.
    :return: Molecular formulas keyed by abstract entity label.

    **Example**

    .. code-block:: python

        formulas = formula_assignment_from_abstract(abstracted_network)
    """
    out: Dict[str, HillFormula] = {}
    for entity_label, smiles in (net.ground_truth or {}).items():
        out[entity_label] = HillFormula.from_smiles(smiles, sum_comp=True)
    return out


def smiles_assignment_from_abstract(net: "AbstractedNetwork") -> Dict[str, str]:
    """
    Build assignment entity label -> SMILES from AbstractedNetwork.ground_truth.

    :param net: Abstracted network and its ground-truth assignment.
    :return: Concrete SMILES keyed by abstract entity label.

    **Example**

    .. code-block:: python

        structures = smiles_assignment_from_abstract(abstracted_network)
    """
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
    and a ground-truth mapping {entity_label -> smiles}.

    Expands stoichiometric coefficients (e.g., 2A -> "smilesA.smilesA").
    """

    def expand_side(terms: Any) -> List[str]:
        out: List[str] = []
        for t in terms:
            smi = ground_truth.get(t.entity_label)
            if smi is None:
                raise KeyError(f"Missing ground-truth SMILES for entity_label '{t.entity_label}'")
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
        using net.ground_truth (entity label->SMILES), e.g. "O.O=C>>..."
    Else:
      - keys are str(rxn) (Reaction(...)) and not_pass contains those strings.

    :param net: Abstracted network and its ground-truth assignment.
    :param assignment: Mapping from abstract entity labels to assigned values.
    :param return_rsmi: Whether to use reconstructed reaction SMILES as result keys.
    :return: Per-reaction balance results and a list of failing reaction keys.

    **Example**

    .. code-block:: python

        balanced, failures = check_atom_conservation_abstract(abstracted_network)
    """
    prob, gt = from_abstract(net, detect_symmetry=False)
    assign = (
        dict(assignment)
        if assignment is not None
        else formula_assignment_from_abstract(net)
    )
    ab = AtomBalance()

    gt = net.ground_truth or {}
    result: Dict[str, bool] = {}
    not_pass: List[str] = []

    for rxn in prob.network:
        ok = ab.check(rxn, assign)
        key = _rxn_to_rsmi_from_ground_truth(rxn, gt) if return_rsmi else str(rxn)
        result[key] = ok
        if not ok:
            not_pass.append(key)

    return result, not_pass


def check_template_match_abstract(
    net: "AbstractedNetwork",
    *,
    assignment: Optional[Mapping[str, str]] = None,
    map_rxn2temp: Optional[Mapping[str, List[Template]]] = None,
    explicit_h: Optional[bool] = None,
    implicit_temp: Optional[bool] = None,
    return_rsmi: bool = False,
    **kwargs: Any,
) -> Tuple[Dict[str | Reaction, Optional[bool]], List[str | Reaction]]:
    """
    Check each reaction against its candidate templates. A result of
    ``None`` indicates that the reaction has no candidate template.

    :param net: Abstracted network and its ground-truth assignment.
    :param assignment: Mapping from abstract entity labels to assigned values.
    :param map_rxn2temp: Candidate templates keyed by ``Reaction.rxn_str``.
        Omit to derive the lookup from the problem's rules.
    :param explicit_h: Whether to use the explicit-hydrogen template option.
    :param implicit_temp: Whether to use the implicit-template option.
    :param return_rsmi: Whether to use reconstructed reaction SMILES as keys.
        The default uses abstract ``Reaction`` objects.
    :param kwargs: Additional keyword options passed to template validation.
    :return: Per-reaction template results and a list of failing reaction keys.

    **Example**

    .. code-block:: python

        matches, failures = check_template_match_abstract(abstracted_network)
    """
    prob, gt = from_abstract(net, detect_symmetry=False)
    assign = (
        dict(assignment)
        if assignment is not None
        else smiles_assignment_from_abstract(net)
    )

    if map_rxn2temp is None:
        map_rxn2temp = rxn2temp(prob.network, prob.rules, relaxed=True)

    tm = TemplateValidation()
    tm_kwargs = dict(kwargs)
    if explicit_h is not None:
        tm_kwargs["explicit_h"] = explicit_h
    if implicit_temp is not None:
        tm_kwargs["implicit_temp"] = implicit_temp

    gt = net.ground_truth or {}
    result: Dict[str | Reaction, Optional[bool]] = {}
    not_pass: List[str | Reaction] = []

    for rxn in prob.network:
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
) -> Dict[str | Reaction, Dict[str, Optional[bool]]]:
    """
    Check atom balance and optionally template compatibility for every reaction.

    With ``return_rsmi=True``, both check results are grouped by reaction
    SMILES. By default, atom-balance results are keyed by reaction text and
    template results by ``Reaction`` objects. Disabling template checking
    omits the ``template_match`` field.

    :param net: Abstracted network and its ground-truth assignment.
    :param do_template: Whether to validate reaction templates in addition to atom
        balance.
    :param explicit_h: Whether to use the explicit-hydrogen template option.
    :param implicit_temp: Whether to use the implicit-template option.
    :param template_kwargs: Additional template validation options.
    :param return_rsmi: Whether to use reconstructed reaction SMILES as result keys.
    :return: Per-reaction outcomes for the requested validation checks.

    **Example**

    .. code-block:: python

        checks = check_all_abstract(abstracted_network, do_template=False)
    """
    atom_res, _ = check_atom_conservation_abstract(net, return_rsmi=return_rsmi)

    result: Dict[str | Reaction, Dict[str, Optional[bool]]] = {}
    for k in atom_res:
        result[k] = {
            "atom_balance": atom_res.get(k),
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
