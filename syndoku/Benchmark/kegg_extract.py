from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import requests
from rdkit import Chem
from rxnmapper import RXNMapper

BASE = "https://rest.kegg.jp"

# -----------------------------
# KEGG REST helpers (flatfile)
# -----------------------------


def kegg_get(path: str) -> str:
    """GET https://rest.kegg.jp/<path> and return text."""
    r = requests.get(f"{BASE}/{path}", timeout=60)
    r.raise_for_status()
    return r.text


def parse_kegg_field_blocks(txt: str, field: str) -> List[str]:
    """
    Extract KEGG flatfile fields with continuation lines.
    Returns a list of payload strings (one per field occurrence).
    """
    out = []
    lines = txt.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(field):
            payload = line[len(field) :].strip()
            j = i + 1
            cont = []
            while j < len(lines) and (
                lines[j].startswith(" ") or lines[j].startswith("\t")
            ):
                cont.append(lines[j].strip())
                j += 1
            if cont:
                payload = (payload + " " + " ".join(cont)).strip()
            out.append(payload)
            i = j
        else:
            i += 1
    return out


def normalize_module_id(mid: str) -> str:
    """
    Convert 'hsa_M00001' -> 'M00001', keep 'M00001' as is.
    """
    m = re.search(r"M\d{5}", mid)
    if m:
        return m.group(0)


# -----------------------------
# Pathway / Module → reactions
# -----------------------------
def get_modules_from_pathway(pathway_id: str) -> List[str]:
    """
    From a pathway entry (e.g., hsa00010), parse MODULE section,
    returning canonical module IDs: ['M00001', 'M00002', ...]
    """
    txt = kegg_get(f"get/{pathway_id}")
    module_payloads = parse_kegg_field_blocks(txt, "MODULE")
    modules: List[str] = []
    for payload in module_payloads:
        # payload begins with something like 'hsa_M00001 ...' or 'M00001 ...'
        for token in payload.split():
            modules.append(normalize_module_id(token))

    out = list(filter(lambda x: x is not None, modules))
    return out


def get_reaction_ids_from_module(module_id: str) -> List[str]:
    """
    From a module entry (e.g., M00001), collect all Rxxxxx in the REACTION field(s).
    """
    txt = kegg_get(f"get/{module_id}")
    rxn_payloads = parse_kegg_field_blocks(txt, "REACTION")
    rids: Set[str] = set()
    for payload in rxn_payloads:
        rids.update(re.findall(r"R\d{5}", payload))
    return sorted(rids)


def get_equation_for_reaction(rid: str) -> Optional[str]:
    """
    Fetch rn:Rxxxxx and return EQUATION string.
    """
    txt = kegg_get(f"get/rn:{rid}")
    eq_payloads = parse_kegg_field_blocks(txt, "EQUATION")
    return eq_payloads[0].strip() if eq_payloads else None


def get_module_equations(module_id: str) -> Dict[str, Optional[str]]:
    """
    Return {Rxxxxx: EQUATION or None} for a module.
    """
    rids = get_reaction_ids_from_module(module_id)
    return {rid: get_equation_for_reaction(rid) for rid in rids}


def get_pathway_module_equations(
    pathway_id: str,
) -> Dict[str, Dict[str, Optional[str]]]:
    """
    Return {module_id: {Rxxxxx: EQUATION}} for all modules listed in a pathway.
    """
    modules = get_modules_from_pathway(pathway_id)
    return {mid: get_module_equations(mid) for mid in modules}


# -----------------------------
# Equation parsing
# -----------------------------
def parse_side(side: str):
    """
    Parse a KEGG equation side like '2 C00139 + C00001'
    into list of (cid, coeff).
    """
    side = side.strip()
    if not side:
        return []
    terms = [t.strip() for t in side.split("+")]
    out: List[Tuple[str, int]] = []
    for t in terms:
        # matches optional stoich then compound id
        m = re.match(r"^(?:(\d+)\s+)?(C\d{5})$", t)
        if not m:
            raise ValueError(f"Unparsed term: {t!r}")
        coeff = int(m.group(1)) if m.group(1) else 1
        cid = m.group(2)
        out.append((cid, coeff))
    return out


def parse_equation(eq: str):
    """
    Returns dict with reactants/products lists of (cid, coeff) and reversible flag.
    """
    if "<=>" in eq:
        lhs, rhs = eq.split("<=>")
        reversible = True
    elif "=>" in eq:
        lhs, rhs = eq.split("=>")
        reversible = False
    elif "<=" in eq:
        rhs, lhs = eq.split("<=")
        reversible = False
    else:
        raise ValueError(f"Unknown arrow in equation: {eq!r}")
    return {
        "reactants": parse_side(lhs),
        "products": parse_side(rhs),
        "reversible": reversible,
    }


def collect_compound_ids(
    eqs: Dict[str, Optional[str]],
) -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    """
    Given {rid: eq}, return (sorted_compound_ids, parsed_equations_by_rid).
    """
    cids: Set[str] = set()
    parsed: Dict[str, Dict[str, Any]] = {}
    for rid, eq in eqs.items():
        if not eq:
            continue
        pe = parse_equation(eq)
        parsed[rid] = pe
        for cid, _ in pe["reactants"] + pe["products"]:
            cids.add(cid)
    return sorted(cids), parsed


# -----------------------------
# Compounds: name + MOL + SMILES
# -----------------------------
def get_compound_name(cid: str) -> Optional[str]:
    txt = kegg_get(f"get/cpd:{cid}")
    # NAME may span multiple lines; take first NAME payload and first synonym
    payloads = parse_kegg_field_blocks(txt, "NAME")
    if not payloads:
        return None
    first = payloads[0].strip()
    return first.split(";")[0].strip()


def get_compound_molblock(cid: str) -> Optional[str]:
    try:
        return kegg_get(f"get/cpd:{cid}/mol")
    except requests.HTTPError:
        return None


def molblock_to_smiles(molblock: Optional[str]) -> Optional[str]:
    if not molblock:
        return None
    mol = Chem.MolFromMolBlock(molblock, sanitize=True)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def build_compound_table(cids: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Return {cid: {id,name,smiles,molblock}}
    """
    compounds: Dict[str, Dict[str, Any]] = {}
    for cid in cids:
        name = get_compound_name(cid)
        molblock = get_compound_molblock(cid)
        smiles = molblock_to_smiles(molblock)
        compounds[cid] = {
            "id": cid,
            "name": name,
            "smiles": smiles,
            "molblock": molblock,
        }
    return compounds


# -----------------------------
# Reaction SMILES + atom mapping
# -----------------------------
def expand_by_coeff(items: List[Tuple[str, int]]) -> List[str]:
    out: List[str] = []
    for cid, coeff in items:
        out.extend([cid] * coeff)
    return out


def rxn_smiles_from_parsed(
    parsed_eq: Dict[str, Any], compounds: Dict[str, Dict[str, Any]]
) -> Tuple[str, Dict[str, List[str]]]:
    """
    Build 'reactants>>products' SMILES, expanding stoich into repeated SMILES.
    Returns (rxn_smiles, missing_dict).
    """
    r_cids = expand_by_coeff(parsed_eq["reactants"])
    p_cids = expand_by_coeff(parsed_eq["products"])

    r_smiles: List[str] = []
    p_smiles: List[str] = []
    missing = {"reactants": [], "products": []}

    for cid in r_cids:
        smi = compounds.get(cid, {}).get("smiles")
        if smi:
            r_smiles.append(smi)
        else:
            missing["reactants"].append(cid)

    for cid in p_cids:
        smi = compounds.get(cid, {}).get("smiles")
        if smi:
            p_smiles.append(smi)
        else:
            missing["products"].append(cid)

    return ".".join(r_smiles) + ">>" + ".".join(p_smiles), missing


def build_rxn_smiles_dict(
    parsed_by_rid: Dict[str, Dict[str, Any]],
    compounds: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, str], Dict[str, Dict[str, List[str]]]]:
    rxn_smiles: Dict[str, str] = {}
    missing_by_rid: Dict[str, Dict[str, List[str]]] = {}
    for rid, pe in parsed_by_rid.items():
        rsmi, missing = rxn_smiles_from_parsed(pe, compounds)
        rxn_smiles[rid] = rsmi
        missing_by_rid[rid] = missing
    return rxn_smiles, missing_by_rid


def atom_map_reactions(rxn_smiles: Dict[str, str]) -> Dict[str, Optional[str]]:
    """
    Return {rid: mapped_rxn_smiles or None}.
    Skips invalid/empty reactions.
    """
    mapper = RXNMapper()
    out: Dict[str, Optional[str]] = {}
    for rid, rsmi in rxn_smiles.items():
        if ">>" not in rsmi or rsmi.startswith(">>") or rsmi.endswith(">>"):
            out[rid] = None
            continue
        try:
            res = mapper.get_attention_guided_atom_maps([rsmi])[0]
            out[rid] = res.get("mapped_rxn")
        except Exception:
            out[rid] = None
    return out


# -----------------------------
# Missing detection helpers
# -----------------------------
def build_missing_compound_report(
    eqs: Dict[str, Optional[str]],
    compounds: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Find compounds whose smiles is None and list which reactions (Rxxxxx) they appear in.

    Returns:
      {
        "missing_compounds": [
            {"id": "C00001", "name": "H2O", "reactions": ["R00658", ...]},
            ...
        ],
        "missing_compound_ids": [...],
        "reactions_involving_missing": [...],
      }
    """
    # build cid -> rids index from equations (string match is enough here)
    cid_pat = re.compile(r"C\d{5}")
    cid_to_rids: Dict[str, Set[str]] = {}

    for rid, eq in eqs.items():
        if not eq:
            continue
        for cid in set(cid_pat.findall(eq)):
            cid_to_rids.setdefault(cid, set()).add(rid)

    missing_compounds: List[Dict[str, Any]] = []
    missing_cids: Set[str] = set()
    rids_involving_missing: Set[str] = set()

    for cid, rec in compounds.items():
        if rec.get("smiles") is None:
            rids = sorted(cid_to_rids.get(cid, set()))
            missing_compounds.append(
                {"id": cid, "name": rec.get("name"), "reactions": rids}
            )
            missing_cids.add(cid)
            rids_involving_missing.update(rids)

    missing_compounds.sort(key=lambda d: d["id"])

    return {
        "missing_compounds": missing_compounds,
        "missing_compound_ids": sorted(missing_cids),
        "reactions_involving_missing": sorted(rids_involving_missing),
    }


# -----------------------------
# JSON builders
# -----------------------------
def build_kegg_json_from_eqs(
    eqs: Dict[str, Optional[str]],
    *,
    smiles_by_rid: Optional[Dict[str, str]] = None,
    rule_by_rid: Optional[Dict[str, str]] = None,
    molecules_by_cid: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Build:
      {
        "reactions": [{id,reaction,rule,smiles}, ...],
        "molecules": [{id,name,smiles}, ...]
      }
    """
    smiles_by_rid = smiles_by_rid or {}
    rule_by_rid = rule_by_rid or {}
    molecules_by_cid = molecules_by_cid or {}

    cid_pat = re.compile(r"C\d{5}")
    all_cids: Set[str] = set()
    reactions: List[Dict[str, Any]] = []

    for rid in sorted(eqs.keys()):
        eq = eqs[rid]
        if not eq:
            continue
        all_cids.update(cid_pat.findall(eq))
        reactions.append(
            {
                "id": rid,
                "reaction": eq,
                "rule": rule_by_rid.get(rid),
                "smiles": smiles_by_rid.get(rid),
            }
        )

    molecules: List[Dict[str, Any]] = []
    for cid in sorted(all_cids):
        rec = molecules_by_cid.get(cid, {"id": cid, "name": None, "smiles": None})
        molecules.append(
            {"id": cid, "name": rec.get("name"), "smiles": rec.get("smiles")}
        )

    return {"reactions": reactions, "molecules": molecules}


def build_json_from_module(
    module_id: str,
    *,
    with_compounds: bool = True,
    with_atom_maps: bool = True,
    save_as: Optional(str) = None,
) -> Dict[str, Any]:
    """
    Module-only JSON:
      {
        "module_id": "M00001",
        "reactions": [...],
        "molecules": [...],
        "missing": {...}
      }
    """
    eqs = get_module_equations(module_id)
    cids, parsed = collect_compound_ids(eqs)

    compounds = build_compound_table(cids) if with_compounds else {}
    rxn_smiles, _missing = (
        build_rxn_smiles_dict(parsed, compounds) if with_compounds else ({}, {})
    )
    mapped = (
        atom_map_reactions(rxn_smiles) if (with_compounds and with_atom_maps) else {}
    )

    data = {"module_id": module_id}
    # put mapped reactions into "rule" and rxn_smiles into "smiles"
    info = build_kegg_json_from_eqs(
        eqs,
        smiles_by_rid=rxn_smiles,
        rule_by_rid=mapped,
        molecules_by_cid={
            cid: {
                "id": cid,
                "name": compounds[cid]["name"],
                "smiles": compounds[cid]["smiles"],
            }
            for cid in compounds
        },
    )
    data.update(info)

    # --- add missing report ---
    if with_compounds:
        data["missing"] = build_missing_compound_report(eqs, compounds)
    else:
        data["missing"] = {
            "missing_compounds": [],
            "missing_compound_ids": [],
            "reactions_involving_missing": [],
        }

    if save_as:
        with open(save_as, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    return data


def build_json_from_pathway(
    pathway_id: str,
    *,
    with_compounds: bool = True,
    with_atom_maps: bool = True,
    save_as: Optional(str) = None,
) -> Dict[str, Any]:
    """
    Pathway JSON:
      {
        "pathway_id": "hsa00010",
        "modules": ["M00001", ...],
        "by_module": {
            "M00001": {module-json},
            ...
        }
      }
    """
    modules = get_modules_from_pathway(pathway_id)
    by_module: Dict[str, Any] = {}

    # aggregate missing across modules
    agg_missing_cids: Set[str] = set()
    agg_rids: Set[str] = set()

    for mid in modules:
        mod = build_json_from_module(
            mid, with_compounds=with_compounds, with_atom_maps=with_atom_maps
        )
        by_module[mid] = mod
        if with_compounds and "missing" in mod:
            agg_missing_cids.update(mod["missing"].get("missing_compound_ids", []))
            agg_rids.update(mod["missing"].get("reactions_involving_missing", []))

    data = {"pathway_id": pathway_id, "modules": modules, "by_module": by_module}

    if with_compounds:
        data["missing"] = {
            "missing_compound_ids": sorted(agg_missing_cids),
            "reactions_involving_missing": sorted(agg_rids),
        }

    if save_as:
        with open(save_as, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    return data
