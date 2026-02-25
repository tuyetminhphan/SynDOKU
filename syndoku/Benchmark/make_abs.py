from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any, Iterable
import json


def _split_rsmi(rsmi: str) -> Tuple[List[str], List[str]]:
    """
    Split a reaction SMILES string into reactant and product molecule lists.

    - Reactants are separated by '.'
    - Products are separated by '.'
    - Reaction arrow is '>>'
    """
    rsmi = rsmi.strip()
    if ">>" not in rsmi:
        raise ValueError(f"Not a reaction SMILES (missing '>>'): {rsmi}")

    left, right = rsmi.split(">>", 1)
    left = left.strip()
    right = right.strip()

    reactants = [m.strip() for m in left.split(".") if m.strip()] if left else []
    products = [m.strip() for m in right.split(".") if m.strip()] if right else []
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

def get_molecule_set(side_string):
    """Helper to get a sorted, clean list of molecules from one side of a reaction."""
    return sorted([m.strip() for m in side_string.split("+")])

def process_reactions(reaction_list):
    seen = set()
    final_reactions = []
    
    for rxn in reaction_list:
        if ">>" not in rxn:
            continue
            
        # Split into reactants and products
        left_side, right_side = rxn.split(">>")
        
        # Get sorted lists for normalization
        reactants = get_molecule_set(left_side)
        products = get_molecule_set(right_side)
        
        # 1. Identity Check: If reactants == products, skip this reaction entirely
        if reactants == products:
            continue
            
        # 2. Deduplication Check: Create a normalized string key
        normalized_rxn = ">>".join(["+".join(reactants), "+".join(products)])
        
        if normalized_rxn not in seen:
            seen.add(normalized_rxn)
            final_reactions.append(rxn)
            
    return final_reactions

def _iter_reaction_records(data: Dict[str, Any]) -> Iterable[Tuple[Dict[str, Any], str]]:
    """
    Yield (reaction_record, module_id_label).

    Supports:
      - module-like dict: {"reactions":[...]}
      - pathway-like dict: {"by_module": {"M00001": {"reactions":[...]}, ...}}
    """
    if not data:
        return

    # Pathway style
    by_module = data.get("by_module")
    if isinstance(by_module, dict):
        for mid, block in by_module.items():
            for r in (block.get("reactions", []) or []):
                yield r, str(mid)
        return

    # Module style
    for r in (data.get("reactions", []) or []):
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
    Returns (rxns, tpool).

    - If full_reactions is provided:
        * rxns = full_reactions
        * tpool = provided tpool if given else {}
    - Else if data is provided:
        * module dict: pull from data["reactions"]
        * pathway dict: pull from each block in data["by_module"][mid]["reactions"]

    Reaction SMILES keys tried:
        "smiles" | "reaction" | "rxn_smiles"

    Template/rule keys tried:
        "rule" | "template" | "smirks"

    Reaction id keys tried:
        "id" | "kegg_id"

    For pathway data:
        if prefix_module_in_rid=True, reaction IDs are "M00001:R00200" to avoid collisions.
    """
    full_reactions = full_reactions or []
    out_tpool = dict(tpool or {})

    # Case 1: direct list provided
    if full_reactions:
        return full_reactions, out_tpool

    # Case 2: no data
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

    # External tpool overrides/extends extracted one
    extracted_tpool.update(out_tpool)
    return rxns, extracted_tpool


# -------------------------
# Abstract reactions
# -------------------------
@dataclass(frozen=True)
class AbstractedNetwork:
    spool: List[str]
    reactions: List[str]
    tpool: Dict[str, str]
    ground_truth: Dict[str, str]
    mol_to_letter: Dict[str, str]


def abstract_reactions(
    full_reactions: Optional[List[str]] = None,
    *,
    data: Optional[Dict[str, Any]] = None,  # alternatively pass a KEGG-style dict
    drop_missing_smiles_reactions: bool = True,
    clean_and_dedup: bool = False,
    tpool: Optional[Dict[str, str]] = None,
    order: str = "appearance",   # "appearance" | "sorted"
    reactant_join: str = "+",
    product_join: str = "+",
    prefix_module_in_rid: bool = True,
    save_as: Optional[str] = "data",
) -> AbstractedNetwork:
    """
    Convert full reaction SMILES (molecules) into abstract-letter reactions.

    Provide either:
      - full_reactions: List[str] of rxn SMILES "A.B>>C.D" (+ optional tpool)
      - OR data:
          * module-like dict with {"reactions":[{"smiles": "...>>...", "rule": "...", "id": ...}, ...], ...}
          * pathway-like dict with {"by_module": {"M00001": {"reactions":[{"kegg_id":..., "smiles":..., "rule":...}, ...]}, ...}}

    Returns:
      - spool: unique molecule pool (strings)
      - reactions: list of abstract reactions like "A+B>>C+D"
      - tpool: reaction_id -> template/rule (kept as-is)
      - ground_truth: letter -> molecule string
      - mol_to_letter: molecule string -> letter
    """
    # unpack (rxns, tpool)
    full_reactions, tpool_out = _extract_rxn_and_temp(
        full_reactions,
        data=data,
        tpool=tpool,
        drop_missing_smiles_reactions=drop_missing_smiles_reactions,
        prefix_module_in_rid=prefix_module_in_rid,
    )

    # 1) parse all reactions
    parsed: List[Tuple[List[str], List[str]]] = []
    for rsmi in full_reactions:
        rcts, prods = _split_rsmi(rsmi)
        parsed.append((rcts, prods))

    # 2) build molecule pool
    if order == "appearance":
        seen = set()
        spool: List[str] = []
        for rcts, prods in parsed:
            for m in (rcts + prods):
                if m not in seen:
                    seen.add(m)
                    spool.append(m)
    elif order == "sorted":
        uniq = set()
        for rcts, prods in parsed:
            uniq.update(rcts)
            uniq.update(prods)
        spool = sorted(uniq)
    else:
        raise ValueError("order must be 'appearance' or 'sorted'")

    # 3) assign letters
    mol_to_letter: Dict[str, str] = {m: _excel_letters(i) for i, m in enumerate(spool)}
    ground_truth: Dict[str, str] = {v: k for k, v in mol_to_letter.items()}  # letter -> molecule

    # 4) convert each reaction
    abstracted: List[str] = []
    for rcts, prods in parsed:
        left = reactant_join.join(mol_to_letter[m] for m in rcts) if rcts else ""
        right = product_join.join(mol_to_letter[m] for m in prods) if prods else ""
        abstracted.append(f"{left}>>{right}")

    if clean_and_dedup:
        abstracted = process_reactions(abstracted)

    if save_as:
        output_json = {
            "meta": {"name": save_as, "version": 1},
            "examples": [
                {
                    "spool": spool,
                    "reactions": abstracted,
                    "tpool": tpool_out or {},
                    "ground_truth": ground_truth,
                }
            ],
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
    