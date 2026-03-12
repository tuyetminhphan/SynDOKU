from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .kegg_extract import parse_equation, rxn_smiles_from_parsed, atom_map_reactions


_CID_PAT = re.compile(r"C\d{5}")


def _build_molecules_by_cid(
    molecules: List[Dict[str, Any]], id_key: str = "id"
) -> Dict[str, Dict[str, Any]]:
    """Convert molecules list -> {cid: molecule_record}."""
    return {m[id_key]: m for m in molecules if id_key in m}


def _set_molecules_list_from_map(
    molecules: List[Dict[str, Any]],
    mol_by_cid: Dict[str, Dict[str, Any]],
    id_key: str = "id",
) -> List[Dict[str, Any]]:
    """
    Write mol_by_cid back into a molecules list preserving original order,
    then appending any new records not present originally.
    """
    original = [m[id_key] for m in molecules if id_key in m]
    out: List[Dict[str, Any]] = []

    for cid in original:
        if cid in mol_by_cid:
            out.append(mol_by_cid[cid])

    original_set = set(original)
    for cid in sorted(mol_by_cid.keys()):
        if cid not in original_set:
            out.append(mol_by_cid[cid])

    return out


def _cid_to_reaction_ids(
    reactions: List[Dict[str, Any]],
    rxn_id_key: str,
    eq_key: str,
) -> Dict[str, Set[str]]:
    """Scan equations and build mapping cid -> set(rids)."""
    cid_to_rids: Dict[str, Set[str]] = {}
    for r in reactions:
        rid = r.get(rxn_id_key)
        eq = r.get(eq_key)
        if not rid or not eq:
            continue
        for cid in set(_CID_PAT.findall(eq)):
            cid_to_rids.setdefault(cid, set()).add(rid)
    return cid_to_rids


def _recompute_missing_block(
    reactions: List[Dict[str, Any]],
    molecules: List[Dict[str, Any]],
    rxn_id_key: str,
    eq_key: str,
    mol_id_key: str = "id",
) -> Dict[str, Any]:
    """
    Rebuild missing report by scanning molecules[*].smiles is None
    and mapping to reactions via CID occurrences in equation strings.
    """
    mol_by_cid = _build_molecules_by_cid(molecules, id_key=mol_id_key)
    cid_to_rids = _cid_to_reaction_ids(reactions, rxn_id_key=rxn_id_key, eq_key=eq_key)

    missing_compounds: List[Dict[str, Any]] = []
    missing_ids: List[str] = []
    rids_involving_missing: Set[str] = set()

    for cid, mrec in mol_by_cid.items():
        if mrec.get("smiles") is None and cid in cid_to_rids:
            rids = sorted(cid_to_rids[cid])
            missing_compounds.append(
                {"id": cid, "name": mrec.get("name"), "reactions": rids}
            )
            missing_ids.append(cid)
            rids_involving_missing.update(rids)

    missing_compounds.sort(key=lambda d: d["id"])
    missing_ids.sort()

    return {
        "missing_compounds": missing_compounds,
        "missing_compound_ids": missing_ids,
        "reactions_involving_missing": sorted(rids_involving_missing),
    }


def _infer_impacted_rids_from_missing_or_scan(
    reactions: List[Dict[str, Any]],
    missing_block: Dict[str, Any],
    updated_cids: Set[str],
    rxn_id_key: str,
    eq_key: str,
) -> Set[str]:
    """
    Determine impacted reaction IDs based on:
      1) missing_block.missing_compounds[*].reactions for updated CIDs
      2) fallback scan equations for updated CIDs
    """
    impacted: Set[str] = set()

    for rec in (missing_block or {}).get("missing_compounds", []):
        if rec.get("id") in updated_cids:
            impacted.update(rec.get("reactions", []))

    if impacted:
        return impacted

    # fallback: scan equations
    for r in reactions:
        rid = r.get(rxn_id_key)
        eq = r.get(eq_key, "") or ""
        if rid and any(cid in eq for cid in updated_cids):
            impacted.add(rid)

    return impacted


def _rebuild_reaction_smiles_and_rules(
    reactions: List[Dict[str, Any]],
    molecules: List[Dict[str, Any]],
    impacted_rids: Set[str],
    rxn_id_key: str,
    eq_key: str,
    rxn_smiles_key: str = "smiles",
    rxn_rule_key: str = "rule",
    mol_id_key: str = "id",
) -> None:
    """
    Mutates reactions in-place:
      - recompute rxn[rxn_smiles_key] using parse_equation + rxn_smiles_from_parsed
      - recompute rxn[rxn_rule_key] using atom_map_reactions on impacted reactions
    """
    if not impacted_rids:
        return

    mol_by_cid = _build_molecules_by_cid(molecules, id_key=mol_id_key)
    compounds = {cid: {"smiles": mol_by_cid[cid].get("smiles")} for cid in mol_by_cid}

    rid_to_rxn = {r.get(rxn_id_key): r for r in reactions if r.get(rxn_id_key)}
    updated_rxn_smiles: Dict[str, str] = {}

    # recompute reaction SMILES for impacted
    for rid in impacted_rids:
        rxn = rid_to_rxn.get(rid)
        if not rxn:
            continue
        eq = rxn.get(eq_key)
        if not eq:
            continue

        parsed = parse_equation(eq)
        rsmi, _missing = rxn_smiles_from_parsed(parsed, compounds)
        rxn[rxn_smiles_key] = rsmi
        updated_rxn_smiles[rid] = rsmi

    # atom-map rules for impacted
    if updated_rxn_smiles:
        mapped = atom_map_reactions(updated_rxn_smiles)
        for rid, rule in mapped.items():
            rxn = rid_to_rxn.get(rid)
            if rxn is not None:
                rxn[rxn_rule_key] = rule


# module-level imputation


def impute_smiles_and_update_rules_module(
    module_data: Dict[str, Any],
    fixes: List[Dict[str, str]],
    save_as: Optional[str] = None,
    *,
    # field names (default matches KEGG-module JSON)
    mol_id_key: str = "id",
    rxn_id_key: str = "id",
    eq_key: str = "reaction",
    rxn_smiles_key: str = "smiles",
    rxn_rule_key: str = "rule",
) -> Dict[str, Any]:
    """
    Update molecule smiles (and optional name), then rebuild reaction smiles + atom-mapped rules,
    and recompute the missing block.

    Expected (by default) module format:
      module_data["molecules"] : [{"id","name","smiles"}, ...]
      module_data["reactions"] : [{"id","reaction","smiles","rule"}, ...]
      module_data["missing"]   : report

    `fixes` format:
      [{"id":"C00138", "name":"...", "smiles":"..."}, ...]
    """
    new_data = copy.deepcopy(module_data)

    molecules: List[Dict[str, Any]] = new_data.get("molecules", []) or []
    reactions: List[Dict[str, Any]] = new_data.get("reactions", []) or []
    missing_block: Dict[str, Any] = new_data.get("missing", {}) or {}

    mol_by_cid = _build_molecules_by_cid(molecules, id_key=mol_id_key)
    updated_cids: Set[str] = set()

    # apply fixes
    for f in fixes:
        cid = f.get("id")
        if not cid:
            continue
        updated_cids.add(cid)

        if cid not in mol_by_cid:
            mol_by_cid[cid] = {
                mol_id_key: cid,
                "name": f.get("name"),
                "smiles": f.get("smiles"),
            }
        else:
            if f.get("name") is not None:
                mol_by_cid[cid]["name"] = f["name"]
            mol_by_cid[cid]["smiles"] = f.get("smiles")

    new_data["molecules"] = _set_molecules_list_from_map(
        molecules, mol_by_cid, id_key=mol_id_key
    )

    # impacted reactions
    impacted_rids = _infer_impacted_rids_from_missing_or_scan(
        reactions=reactions,
        missing_block=missing_block,
        updated_cids=updated_cids,
        rxn_id_key=rxn_id_key,
        eq_key=eq_key,
    )

    # rebuild smiles + rules
    _rebuild_reaction_smiles_and_rules(
        reactions=reactions,
        molecules=new_data["molecules"],
        impacted_rids=impacted_rids,
        rxn_id_key=rxn_id_key,
        eq_key=eq_key,
        rxn_smiles_key=rxn_smiles_key,
        rxn_rule_key=rxn_rule_key,
        mol_id_key=mol_id_key,
    )

    new_data["reactions"] = reactions

    # recompute missing
    new_data["missing"] = _recompute_missing_block(
        reactions=reactions,
        molecules=new_data["molecules"],
        rxn_id_key=rxn_id_key,
        eq_key=eq_key,
        mol_id_key=mol_id_key,
    )

    if save_as:
        with open(save_as, "w", encoding="utf-8") as f:
            json.dump(new_data, f, ensure_ascii=False, indent=2)

    return new_data


# pathway-level imputation using module function


def impute_smiles_and_update_rules_pathway(
    pathway_data: Dict[str, Any],
    fixes: List[Dict[str, str]],
    save_as: Optional[str] = None,
    *,
    # field names (default matches KEGG-module JSON)
    mol_id_key: str = "id",
    rxn_id_key: str = "id",
    eq_key: str = "reaction",
    rxn_smiles_key: str = "smiles",
    rxn_rule_key: str = "rule",
) -> Dict[str, Any]:
    """
    Pathway-aware imputation that reuses impute_smiles_and_update_rules_module()
    on each pathway["by_module"][mid] block.

    Expected KEGG pathway format:
      pathway_data["by_module"][mid]["molecules"] : [{"id","name","smiles"}, ...]
      pathway_data["by_module"][mid]["reactions"] : [{"kegg_id","kegg_reaction","smiles","rule"}, ...]
      pathway_data["by_module"][mid]["missing"]   : report

    Pathway-level missing is recomputed as union over modules:
      pathway_data["missing"] = {"missing_compound_ids": [...], "reactions_involving_missing": [...]}
    """
    new_pw = copy.deepcopy(pathway_data)
    by_module: Dict[str, Any] = new_pw.get("by_module", {}) or {}

    # Run module-level imputation per module block (with KEGG-pathway field names)
    for mid, block in list(by_module.items()):
        by_module[mid] = impute_smiles_and_update_rules_module(
            block,
            fixes,
            save_as=None,
            mol_id_key=mol_id_key,
            rxn_id_key=rxn_id_key,
            eq_key=eq_key,
            rxn_smiles_key=rxn_smiles_key,
            rxn_rule_key=rxn_rule_key,
        )

    # Recompute pathway-level missing as union
    missing_ids: Set[str] = set()
    missing_rids: Set[str] = set()

    for mid, block in by_module.items():
        miss = block.get("missing", {}) or {}
        for cid in miss.get("missing_compound_ids", []) or []:
            missing_ids.add(cid)
        for rid in miss.get("reactions_involving_missing", []) or []:
            missing_rids.add(rid)

    new_pw["by_module"] = by_module
    new_pw["missing"] = {
        "missing_compound_ids": sorted(missing_ids),
        "reactions_involving_missing": sorted(missing_rids),
    }

    if save_as:
        with open(save_as, "w", encoding="utf-8") as f:
            json.dump(new_pw, f, ensure_ascii=False, indent=2)

    return new_pw
