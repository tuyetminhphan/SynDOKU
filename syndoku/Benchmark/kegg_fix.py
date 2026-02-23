from __future__ import annotations

import copy
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .kegg_extract import parse_equation, rxn_smiles_from_parsed, atom_map_reactions


def _build_molecules_by_cid_from_data(data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Helper: convert data['molecules'] list -> {cid: molecule_record}."""
    return {m["id"]: m for m in data.get("molecules", []) if "id" in m}

def _set_molecules_list_from_map(data: Dict[str, Any], mol_by_cid: Dict[str, Dict[str, Any]]) -> None:
    """Helper: write mol_by_cid back into data['molecules'] preserving original order."""
    original = [m["id"] for m in data.get("molecules", []) if "id" in m]
    out = []
    for cid in original:
        if cid in mol_by_cid:
            out.append(mol_by_cid[cid])
    # append any new ones not in original
    for cid in sorted(mol_by_cid.keys()):
        if cid not in set(original):
            out.append(mol_by_cid[cid])
    data["molecules"] = out

def _equations_from_data(data: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """Helper: build {rid: kegg_reaction} from data['reactions'] list."""
    return {r["kegg_id"]: r.get("kegg_reaction") for r in data.get("reactions", []) if "kegg_id" in r}

def _recompute_missing_block_from_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Rebuild missing report by scanning data['molecules'] for smiles None
    and mapping to reactions by scanning kegg_reaction strings.
    """
    eqs = _equations_from_data(data)
    mol_by_cid = _build_molecules_by_cid_from_data(data)

    cid_pat = re.compile(r"C\d{5}")
    cid_to_rids: Dict[str, Set[str]] = {}
    for rid, eq in eqs.items():
        if not eq:
            continue
        for cid in set(cid_pat.findall(eq)):
            cid_to_rids.setdefault(cid, set()).add(rid)

    missing_compounds = []
    missing_ids: List[str] = []
    rids_involving_missing: Set[str] = set()

    for cid, mrec in mol_by_cid.items():
        if mrec.get("smiles") is None and cid in cid_to_rids:
            rids = sorted(cid_to_rids[cid])
            missing_compounds.append({"id": cid, "name": mrec.get("name"), "reactions": rids})
            missing_ids.append(cid)
            rids_involving_missing.update(rids)

    missing_compounds.sort(key=lambda d: d["id"])
    missing_ids.sort()
    return {
        "missing_compounds": missing_compounds,
        "missing_compound_ids": missing_ids,
        "reactions_involving_missing": sorted(rids_involving_missing),
    }

def impute_smiles_and_update_rules(
    data: Dict[str, Any],
    fixes: List[Dict[str, str]],
    save_as: Optional(str) = None,
) -> Dict[str, Any]:
    """
    Minimal-change approach that REUSES your existing functions.

    Inputs
    ------
    data: your module JSON dict
    fixes: list like:
      [{"id":"C00138","name":"Reduced ferredoxin","smiles":"..."}, ...]

    Effects
    -------
    - Update molecule smiles (and optionally name)
    - Rebuild rxn 'smiles' for reactions involving updated compounds using:
        parse_equation + rxn_smiles_from_parsed
    - Remap those reactions' 'rule' using atom_map_reactions
    - Recompute 'missing' block
    """
    new_data = copy.deepcopy(data)

    # ---- 1) apply fixes to molecules ----
    mol_by_cid = _build_molecules_by_cid_from_data(new_data)
    updated_cids: Set[str] = set()

    for f in fixes:
        cid = f["id"]
        updated_cids.add(cid)
        if cid not in mol_by_cid:
            mol_by_cid[cid] = {"id": cid, "name": f.get("name"), "smiles": f.get("smiles")}
        else:
            if f.get("name") is not None:
                mol_by_cid[cid]["name"] = f["name"]
            mol_by_cid[cid]["smiles"] = f.get("smiles")

    _set_molecules_list_from_map(new_data, mol_by_cid)

    # ---- 2) determine impacted reactions (reuse existing missing if possible) ----
    impacted_rids: Set[str] = set()

    miss = new_data.get("missing", {})
    for rec in miss.get("missing_compounds", []):
        if rec.get("id") in updated_cids:
            impacted_rids.update(rec.get("reactions", []))

    # fallback: scan equations
    if not impacted_rids:
        for r in new_data.get("reactions", []):
            eq = r.get("kegg_reaction", "") or ""
            if any(cid in eq for cid in updated_cids):
                impacted_rids.add(r["kegg_id"])

    # ---- 3) rebuild rxn SMILES for impacted reactions using YOUR functions ----
    # Build "compounds" table in the same structure your rxn_smiles_from_parsed expects:
    compounds = {cid: {"smiles": mol_by_cid[cid].get("smiles")} for cid in mol_by_cid}

    rid_to_rxn = {r["kegg_id"]: r for r in new_data.get("reactions", []) if "kegg_id" in r}

    updated_rxn_smiles: Dict[str, str] = {}
    for rid in impacted_rids:
        rxn = rid_to_rxn.get(rid)
        if not rxn:
            continue
        eq = rxn.get("kegg_reaction")
        if not eq:
            continue

        pe = parse_equation(eq)  # <-- reuse your parse_equation
        rsmi, _missing = rxn_smiles_from_parsed(pe, compounds)  # <-- reuse your rxn_smiles_from_parsed

        rxn["smiles"] = rsmi
        updated_rxn_smiles[rid] = rsmi

    # ---- 4) remap rules for impacted reactions using YOUR function ----
    mapped = atom_map_reactions(updated_rxn_smiles)  # <-- reuse your atom_map_reactions
    for rid, rule in mapped.items():
        if rid in rid_to_rxn:
            rid_to_rxn[rid]["rule"] = rule

    # write back reactions list (preserve order)
    new_data["reactions"] = [rid_to_rxn[r["kegg_id"]] for r in new_data.get("reactions", []) if r.get("kegg_id") in rid_to_rxn]

    # ---- 5) recompute missing block ----
    new_data["missing"] = _recompute_missing_block_from_data(new_data)

    # save
    if save_as:
        with open(save_as, "w", encoding="utf-8") as f:
            json.dump(new_data, f, ensure_ascii=False, indent=2)

    return new_data