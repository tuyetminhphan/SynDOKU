from __future__ import annotations

from typing import Dict, Any, Optional, Mapping, List, Tuple

from ..Opt.problem import Problem
from ..Chem.reaction import Reaction
from ..Chem.formula import HillFormula
from ..Chem.template import Template
from ..TempConstraint.applicability import rxn2temp

from ..Constraint.atom_balance import AtomBalance
from ..Constraint.dbe_identity import DBEIdentity
from ..Constraint.template_validation import TemplateValidation


def formula_assignment_from_smiles(
    smiles_assignment: Mapping[str, str],
) -> Dict[str, HillFormula]:
    """
    Build a formula assignment from a SMILES assignment.

    :param smiles_assignment: Mapping from abstract letter to concrete SMILES.
    :type smiles_assignment: Mapping[str, str]
    :return: Mapping from abstract letter to HillFormula.
    :rtype: Dict[str, HillFormula]

    **Example**

    .. code-block:: python

        formula_assignment = formula_assignment_from_smiles({
            "A": "CCO",
            "B": "O",
        })
    """
    return {
        str(letter): HillFormula.from_smiles(smiles, sum_comp=True)
        for letter, smiles in smiles_assignment.items()
    }


def _iter_problem_reactions(problem: Problem) -> Tuple[Reaction, ...]:
    """
    Return reactions from a Problem as a tuple.

    Supports both ``Problem.reactions`` as a ReactionNetwork and direct
    iterable reaction containers.

    :param problem: SynDOKU problem.
    :type problem: Problem
    :return: Tuple of Reaction objects.
    :rtype: Tuple[Reaction, ...]
    """
    rxns = problem.reactions

    if hasattr(rxns, "reactions"):
        return tuple(rxns.reactions)

    return tuple(rxns)


def _rxn_to_rsmi_from_smiles_assignment(
    rxn: Reaction,
    smiles_assignment: Mapping[str, str],
    *,
    mol_join: str = ".",
) -> str:
    """
    Reconstruct reaction SMILES from an abstract Reaction and SMILES assignment.

    Stoichiometric coefficients are expanded.

    :param rxn: Abstract reaction.
    :type rxn: Reaction
    :param smiles_assignment: Mapping from letter to concrete SMILES.
    :type smiles_assignment: Mapping[str, str]
    :param mol_join: Molecule separator.
    :type mol_join: str
    :return: Concrete reaction SMILES.
    :rtype: str
    """

    def expand_side(terms) -> List[str]:
        out: List[str] = []

        for term in terms:
            smi = smiles_assignment.get(term.letter)
            if smi is None:
                raise KeyError(
                    f"Missing SMILES assignment for letter {term.letter!r}"
                )

            out.extend([smi] * int(term.coeff))

        return out

    left = mol_join.join(expand_side(rxn.lhs))
    right = mol_join.join(expand_side(rxn.rhs))

    return f"{left}>>{right}"


def _reaction_key(
    rxn: Reaction,
    *,
    return_rsmi: bool = False,
    smiles_assignment: Optional[Mapping[str, str]] = None,
) -> str:
    """
    Build a stable result key for one reaction.

    :param rxn: Reaction object.
    :type rxn: Reaction
    :param return_rsmi: Whether to use reconstructed reaction SMILES as key.
    :type return_rsmi: bool
    :param smiles_assignment: Required when ``return_rsmi=True``.
    :type smiles_assignment: Optional[Mapping[str, str]]
    :return: Reaction key.
    :rtype: str
    """
    if return_rsmi:
        if smiles_assignment is None:
            raise ValueError(
                "return_rsmi=True requires smiles_assignment."
            )

        return _rxn_to_rsmi_from_smiles_assignment(
            rxn,
            smiles_assignment,
        )

    return rxn.rxn_str


def check_atom_conservation_problem(
    problem: Problem,
    *,
    formula_assignment: Mapping[str, HillFormula],
    smiles_assignment: Optional[Mapping[str, str]] = None,
    return_rsmi: bool = False,
) -> Tuple[Dict[str, bool], List[str]]:
    """
    Check atom balance for each reaction in a Problem.

    :param problem: SynDOKU Problem.
    :type problem: Problem
    :param formula_assignment: Mapping from letter to HillFormula.
    :type formula_assignment: Mapping[str, HillFormula]
    :param smiles_assignment: Optional mapping from letter to SMILES, required
        only when ``return_rsmi=True``.
    :type smiles_assignment: Optional[Mapping[str, str]]
    :param return_rsmi: If True, use concrete reaction SMILES as result keys.
        Otherwise use abstract reaction strings.
    :type return_rsmi: bool
    :return: ``(result, not_pass)``.
    :rtype: Tuple[Dict[str, bool], List[str]]
    """
    ab = AtomBalance()
    assign = dict(formula_assignment)

    result: Dict[str, bool] = {}
    not_pass: List[str] = []

    for rxn in _iter_problem_reactions(problem):
        key = _reaction_key(
            rxn,
            return_rsmi=return_rsmi,
            smiles_assignment=smiles_assignment,
        )

        ok = ab.check(rxn, assign)
        result[key] = ok

        if not ok:
            not_pass.append(key)

    return result, not_pass


def check_dbe_identity_problem(
    problem: Problem,
    *,
    formula_assignment: Mapping[str, HillFormula],
    smiles_assignment: Optional[Mapping[str, str]] = None,
    return_rsmi: bool = False,
) -> Tuple[Dict[str, bool], List[str]]:
    """
    Check DBE identity for each reaction in a Problem.

    :param problem: SynDOKU Problem.
    :type problem: Problem
    :param formula_assignment: Mapping from letter to HillFormula.
    :type formula_assignment: Mapping[str, HillFormula]
    :param smiles_assignment: Optional mapping from letter to SMILES, required
        only when ``return_rsmi=True``.
    :type smiles_assignment: Optional[Mapping[str, str]]
    :param return_rsmi: If True, use concrete reaction SMILES as result keys.
    :type return_rsmi: bool
    :return: ``(result, not_pass)``.
    :rtype: Tuple[Dict[str, bool], List[str]]
    """
    dbe_c = DBEIdentity()
    assign = dict(formula_assignment)

    result: Dict[str, bool] = {}
    not_pass: List[str] = []

    for rxn in _iter_problem_reactions(problem):
        key = _reaction_key(
            rxn,
            return_rsmi=return_rsmi,
            smiles_assignment=smiles_assignment,
        )

        ok = dbe_c.check(rxn, assign)
        result[key] = ok

        if not ok:
            not_pass.append(key)

    return result, not_pass


def check_template_match_problem(
    problem: Problem,
    *,
    smiles_assignment: Mapping[str, str],
    map_rxn2temp: Optional[Mapping[str, List[Template]]] = None,
    explicit_h: Optional[bool] = None,
    implicit_temp: Optional[bool] = None,
    relaxed: bool = True,
    return_rsmi: bool = False,
    filter: bool = False,
    **kwargs: Any,
) -> Tuple[Dict[str, Optional[bool]], List[str]]:
    """
    Check template validation for each reaction in a Problem.

    Returns ``None`` for reactions with no compatible candidate templates.

    :param problem: SynDOKU Problem.
    :type problem: Problem
    :param smiles_assignment: Mapping from letter to concrete SMILES.
    :type smiles_assignment: Mapping[str, str]
    :param map_rxn2temp: Optional precomputed mapping from reaction string to
        candidate Templates. If omitted, computed from ``problem.tpool``.
    :type map_rxn2temp: Optional[Mapping[str, List[Template]]]
    :param explicit_h: Optional SynReactor ``explicit_h`` override.
    :type explicit_h: Optional[bool]
    :param implicit_temp: Optional SynReactor ``implicit_temp`` override.
    :type implicit_temp: Optional[bool]
    :param relaxed: Whether to use relaxed arity matching in ``rxn2temp``.
    :type relaxed: bool
    :param return_rsmi: If True, use concrete reaction SMILES as result keys.
    :type return_rsmi: bool
    :param kwargs: Extra keyword arguments passed to TemplateValidation.check.
    :type kwargs: Any
    :return: ``(result, not_pass)``.
    :rtype: Tuple[Dict[str, Optional[bool]], List[str]]
    """
    assign = dict(smiles_assignment)

    reactions = _iter_problem_reactions(problem)

    if map_rxn2temp is None:
        map_rxn2temp = rxn2temp(
            reactions,
            problem.tpool,
            relaxed=relaxed,
            filter=filter
        )

    tm = TemplateValidation()

    tm_kwargs = dict(kwargs)

    if explicit_h is not None:
        tm_kwargs["explicit_h"] = explicit_h

    if implicit_temp is not None:
        tm_kwargs["implicit_temp"] = implicit_temp

    result: Dict[str, Optional[bool]] = {}
    not_pass: List[str] = []

    for rxn in reactions:
        key = _reaction_key(
            rxn,
            return_rsmi=return_rsmi,
            smiles_assignment=smiles_assignment,
        )

        templates = map_rxn2temp.get(rxn.rxn_str, [])

        if not templates:
            result[key] = None
            continue

        ok = tm.check(
            rxn,
            assign,
            map_rxn2temp,
            **tm_kwargs,
        )

        result[key] = ok

        if ok is False:
            not_pass.append(key)

    return result, not_pass


def check_all_problem(
    problem: Problem,
    *,
    smiles_assignment: Mapping[str, str],
    formula_assignment: Optional[Mapping[str, HillFormula]] = None,
    do_template: bool = True,
    explicit_h: Optional[bool] = None,
    implicit_temp: Optional[bool] = None,
    relaxed: bool = True,
    template_kwargs: Optional[dict] = None,
    return_rsmi: bool = False,
) -> Dict[str, Dict[str, Optional[bool]]]:
    """
    Check atom balance, DBE identity, and optionally template validation.

    :param problem: SynDOKU Problem.
    :type problem: Problem
    :param smiles_assignment: Mapping from letter to concrete SMILES.
    :type smiles_assignment: Mapping[str, str]
    :param formula_assignment: Optional mapping from letter to HillFormula. If
        omitted, it is built from ``smiles_assignment``.
    :type formula_assignment: Optional[Mapping[str, HillFormula]]
    :param do_template: Whether to run template validation.
    :type do_template: bool
    :param explicit_h: Optional SynReactor ``explicit_h`` override.
    :type explicit_h: Optional[bool]
    :param implicit_temp: Optional SynReactor ``implicit_temp`` override.
    :type implicit_temp: Optional[bool]
    :param relaxed: Whether to use relaxed template arity matching.
    :type relaxed: bool
    :param template_kwargs: Extra keyword arguments for template validation.
    :type template_kwargs: Optional[dict]
    :param return_rsmi: If True, use concrete reaction SMILES as result keys.
    :type return_rsmi: bool
    :return: Mapping from reaction key to check results.
    :rtype: Dict[str, Dict[str, Optional[bool]]]
    """
    if formula_assignment is None:
        formula_assignment = formula_assignment_from_smiles(smiles_assignment)

    atom_res, _ = check_atom_conservation_problem(
        problem,
        formula_assignment=formula_assignment,
        smiles_assignment=smiles_assignment,
        return_rsmi=return_rsmi,
    )

    dbe_res, _ = check_dbe_identity_problem(
        problem,
        formula_assignment=formula_assignment,
        smiles_assignment=smiles_assignment,
        return_rsmi=return_rsmi,
    )

    result: Dict[str, Dict[str, Optional[bool]]] = {}

    keys = set(atom_res) | set(dbe_res)

    for key in keys:
        result[key] = {
            "atom_balance": atom_res.get(key),
            "dbe_identity": dbe_res.get(key),
        }

    if do_template:
        tm_res, _ = check_template_match_problem(
            problem,
            smiles_assignment=smiles_assignment,
            explicit_h=explicit_h,
            implicit_temp=implicit_temp,
            relaxed=relaxed,
            return_rsmi=return_rsmi,
            **(template_kwargs or {}),
        )

        for key, value in tm_res.items():
            result.setdefault(key, {})
            result[key]["template_match"] = value

    return result