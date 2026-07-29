"""Implementation helpers for :mod:`syndoku.benchmarks.make_abs`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any, Iterable
import json

try:
    from syndoku.chem.utils import canonicalize_smiles
    from syndoku.chem.reaction import ReactionNetwork
    from syndoku.models.problem_builder import ProblemBuilder
    from syndoku.models.problem_io import ProblemJSON
except ImportError:
    from ..chem.utils import canonicalize_smiles
    from ..chem.reaction import ReactionNetwork
    from ..models.problem_builder import ProblemBuilder
    from ..models.problem_io import ProblemJSON


def _canonicalize_molecule(smiles: str) -> str:
    """
    Canonicalize one molecule SMILES.

    :param smiles: Input molecule SMILES.
    :type smiles: str
    :return: Canonical SMILES.
    :rtype: str
    """
    smiles = str(smiles).strip()
    canonical_smiles = canonicalize_smiles(smiles)
    return canonical_smiles


def _split_rsmi(
    rsmi: str,
    *,
    canonicalize: bool = True,
) -> Tuple[List[str], List[str]]:
    """
    Split a reaction SMILES string into reactant and product molecule lists.

    Molecules are canonicalized by default, so equivalent SMILES spellings map
    to the same abstract letter.

    :param rsmi: Reaction SMILES string using ``">>"``.
    :type rsmi: str
    :param canonicalize: Whether to canonicalize each molecule SMILES.
    :type canonicalize: bool
    :return: Reactant and product molecule lists.
    :rtype: Tuple[List[str], List[str]]
    """
    rsmi = rsmi.strip()

    if ">>" not in rsmi:
        raise ValueError(f"Not a reaction SMILES (missing '>>'): {rsmi}")

    left, right = rsmi.split(">>", 1)
    left = left.strip()
    right = right.strip()

    reactants = [m.strip() for m in left.split(".") if m.strip()] if left else []
    products = [m.strip() for m in right.split(".") if m.strip()] if right else []

    if canonicalize:
        reactants = [_canonicalize_molecule(m) for m in reactants]
        products = [_canonicalize_molecule(m) for m in products]

    return reactants, products


def _excel_letters(i: int) -> str:
    """
    0 -> A, 1 -> B, ..., 25 -> Z, 26 -> AA, ...
    """
    if i < 0:
        raise ValueError("Index must be non-negative")

    s = ""
    i += 1

    while i > 0:
        i, r = divmod(i - 1, 26)
        s = chr(ord("A") + r) + s

    return s


def problem_example(
    *,
    reactions: Iterable[str],
    molecular_structures: Iterable[str],
    rules: Optional[Dict[str, Any]] = None,
    ground_truth: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Build one JSON-ready problem using the canonical public schema."""
    problem = ProblemBuilder.from_strings(
        reactions=reactions,
        molecular_structures=molecular_structures,
        rules=rules or {},
    )
    return ProblemJSON.to_dict(problem, ground_truth=ground_truth)


def get_molecule_set(side_string: str) -> List[str]:
    """
    Helper to get a sorted, clean list of molecules from one side of a reaction.
    """
    return sorted(m.strip() for m in side_string.split("+") if m.strip())


def process_reactions(reaction_list: List[str]) -> List[str]:
    """Perform the process reactions operation.

    :param reaction_list: Value for ``reaction_list``.
    :type reaction_list: List[str]
    :return: Result of the operation.
    :rtype: List[str]
    """
    seen = set()
    final_reactions: List[str] = []

    for rxn in reaction_list:
        if ">>" not in rxn:
            continue

        left_side, right_side = rxn.split(">>", 1)

        reactants = get_molecule_set(left_side)
        products = get_molecule_set(right_side)

        # 1. Identity Check
        if reactants == products:
            continue

        # 2. Deduplication Check
        normalized_rxn = ">>".join(["+".join(reactants), "+".join(products)])

        if normalized_rxn not in seen:
            seen.add(normalized_rxn)
            final_reactions.append(rxn)

    return final_reactions


def sort_reactions_by_pattern(
    reaction_list: List[str],
    *,
    order: str = "ascending",
) -> List[str]:
    """Sort abstract reactions using :class:`ReactionNetwork`.

    Ascending order is ``one_to_one``, ``one_to_many``, then
    ``many_to_many``. Sorting is stable within each pattern class.
    """
    network = ReactionNetwork.from_str(reaction_list)
    return list(network.sorted_by_pattern(order).text())


def _iter_reaction_records(
    data: Dict[str, Any],
) -> Iterable[Tuple[Dict[str, Any], str]]:
    """
    Yield ``(reaction_record, module_id_label)``.

    Supports:

    - module-like dict: ``{"reactions": [...]}``
    - pathway-like dict:
      ``{"by_module": {"M00001": {"reactions": [...]}, ...}}``
    """
    if not data:
        return

    by_module = data.get("by_module")

    if isinstance(by_module, dict):
        for mid, block in by_module.items():
            for r in block.get("reactions", []) or []:
                yield r, str(mid)
        return

    for r in data.get("reactions", []) or []:
        yield r, ""


def _extract_rxn_and_temp(
    full_reactions: Optional[List[str]] = None,
    *,
    data: Optional[Dict[str, Any]] = None,
    tpool: Optional[Dict[str, str]] = None,
    drop_missing_smiles_reactions: bool = True,
    prefix_module_in_rid: bool = True,
) -> Tuple[List[str], Dict[str, str]]:
    """
    Returns ``(rxns, tpool)``.
    """
    full_reactions = full_reactions or []
    out_tpool = dict(tpool or {})

    if full_reactions:
        return full_reactions, out_tpool

    if not data:
        return [], out_tpool

    rxns: List[str] = []
    extracted_tpool: Dict[str, str] = {}

    for r, mid in _iter_reaction_records(data):
        rid_raw = r.get("id") or r.get("kegg_id")
        rsmi = r.get("smiles") or r.get("reaction") or r.get("rxn_smiles")
        temp = r.get("rule") or r.get("template") or r.get("smirks")

        if not rsmi:
            if drop_missing_smiles_reactions:
                continue
            rsmi = ""

        rxns.append(rsmi)

        if rid_raw is not None and temp is not None:
            rid = str(rid_raw)

            if mid and prefix_module_in_rid:
                rid = f"{mid}:{rid}"

            extracted_tpool[rid] = str(temp)

    extracted_tpool.update(out_tpool)
    return rxns, extracted_tpool


@dataclass(frozen=True)
class AbstractedNetwork:
    """Store a molecule-letter abstraction and its concrete ground truth."""

    spool: List[str]
    reactions: List[str]
    tpool: Dict[str, str]
    ground_truth: Dict[str, str]
    mol_to_letter: Dict[str, str]


def abstract_reactions(
    full_reactions: Optional[List[str]] = None,
    *,
    data: Optional[Dict[str, Any]] = None,
    drop_missing_smiles_reactions: bool = True,
    clean_and_dedup: bool = False,
    reaction_pattern_order: str = "none",
    tpool: Optional[Dict[str, str]] = None,
    order: str = "appearance",
    reactant_join: str = "+",
    product_join: str = "+",
    prefix_module_in_rid: bool = True,
    canonicalize: bool = True,
    save_as: Optional[str] = "data",
) -> AbstractedNetwork:
    """
    Convert full reaction SMILES into abstract-letter reactions.

    Molecules are canonicalized before assigning letters by default. Therefore,
    equivalent SMILES spellings receive the same abstract letter.

    :param full_reactions: Optional list of reaction SMILES.
    :type full_reactions: Optional[List[str]]
    :param data: Optional KEGG/module/pathway-style data dictionary.
    :type data: Optional[Dict[str, Any]]
    :param drop_missing_smiles_reactions: Whether to skip records without SMILES.
    :type drop_missing_smiles_reactions: bool
    :param clean_and_dedup: Whether to remove identity/duplicate abstract reactions.
    :type clean_and_dedup: bool
    :param reaction_pattern_order: Reaction ordering: ``"ascending"`` puts
        one-to-one first, then one-to-many, then many-to-many;
        ``"descending"`` reverses this; ``"none"`` preserves current order.
    :type reaction_pattern_order: str
    :param tpool: Optional external template pool.
    :type tpool: Optional[Dict[str, str]]
    :param order: Molecule ordering strategy, either ``"appearance"`` or ``"sorted"``.
    :type order: str
    :param reactant_join: Joiner for abstract reactants.
    :type reactant_join: str
    :param product_join: Joiner for abstract products.
    :type product_join: str
    :param prefix_module_in_rid: Whether pathway reaction IDs include module prefix.
    :type prefix_module_in_rid: bool
    :param canonicalize: Whether to canonicalize molecule SMILES.
    :type canonicalize: bool
    :param save_as: Optional JSON output path. If ``None``, no file is written.
    :type save_as: Optional[str]
    :return: Abstracted network.
    :rtype: AbstractedNetwork
    """
    full_reactions, tpool_out = _extract_rxn_and_temp(
        full_reactions,
        data=data,
        tpool=tpool,
        drop_missing_smiles_reactions=drop_missing_smiles_reactions,
        prefix_module_in_rid=prefix_module_in_rid,
    )

    # 1) Parse all reactions and canonicalize molecules.
    parsed: List[Tuple[List[str], List[str]]] = []

    for rsmi in full_reactions:
        rcts, prods = _split_rsmi(rsmi, canonicalize=canonicalize)
        parsed.append((rcts, prods))

    # 2) Build canonical molecule pool.
    if order == "appearance":
        seen = set()
        spool: List[str] = []

        for rcts, prods in parsed:
            for mol in rcts + prods:
                if mol not in seen:
                    seen.add(mol)
                    spool.append(mol)

    elif order == "sorted":
        uniq = set()

        for rcts, prods in parsed:
            uniq.update(rcts)
            uniq.update(prods)

        spool = sorted(uniq)

    else:
        raise ValueError("order must be 'appearance' or 'sorted'")

    # 3) Assign letters to canonical molecules.
    mol_to_letter: Dict[str, str] = {
        mol: _excel_letters(i) for i, mol in enumerate(spool)
    }

    ground_truth: Dict[str, str] = {
        letter: mol for mol, letter in mol_to_letter.items()
    }

    # 4) Convert each reaction into abstract-letter form.
    abstracted: List[str] = []

    for rcts, prods in parsed:
        left = reactant_join.join(mol_to_letter[mol] for mol in rcts) if rcts else ""
        right = product_join.join(mol_to_letter[mol] for mol in prods) if prods else ""
        abstracted.append(f"{left}>>{right}")

    if clean_and_dedup:
        abstracted = process_reactions(abstracted)

    abstracted = sort_reactions_by_pattern(
        abstracted,
        order=reaction_pattern_order,
    )

    if save_as:
        example = problem_example(
            reactions=abstracted,
            molecular_structures=spool,
            rules=tpool_out or {},
            ground_truth=ground_truth,
        )
        output_json = {
            "meta": {
                "name": save_as,
                "version": 1,
                "canonicalize_smiles": canonicalize,
                "reaction_pattern_order": reaction_pattern_order,
            },
            "examples": [example],
        }

        with open(save_as, "w", encoding="utf-8") as f:
            json.dump(output_json, f, indent=4)

    return AbstractedNetwork(
        spool=spool,
        reactions=abstracted,
        tpool=tpool_out or {},
        ground_truth=ground_truth,
        mol_to_letter=mol_to_letter,
    )
