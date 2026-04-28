from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, Mapping, Optional, Tuple

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors


def clean_smiles(value: str) -> str:
    """Clean small copy/paste artifacts often found in manual pools."""
    return value.strip().strip("'").strip('"').strip()


@lru_cache(maxsize=200_000)
def mol_from_smiles(smiles: str) -> Chem.Mol:
    smiles = clean_smiles(smiles)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return mol


@lru_cache(maxsize=200_000)
def canonical_smiles(smiles: str, remove_hs: bool = True) -> str:
    mol = Chem.Mol(mol_from_smiles(smiles))
    if remove_hs:
        mol = Chem.RemoveHs(mol, sanitize=False)
        Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


@lru_cache(maxsize=200_000)
def exact_mass(smiles: str) -> float:
    return float(Descriptors.ExactMolWt(mol_from_smiles(smiles)))


@lru_cache(maxsize=200_000)
def molecular_formula(smiles: str) -> str:
    return rdMolDescriptors.CalcMolFormula(mol_from_smiles(smiles))


@lru_cache(maxsize=200_000)
def formula_counter(smiles: str) -> Tuple[Tuple[str, int], ...]:
    """Return a hashable element counter.

    Production SynDOKU can replace this with HillFormula.from_smiles(value,
    sum_comp=True). The solver only needs add/subtract/equality semantics.
    """
    mol = mol_from_smiles(smiles)
    counts: Counter[str] = Counter()
    for atom in mol.GetAtoms():
        counts[atom.GetSymbol()] += 1
        h = atom.GetTotalNumHs()
        if h:
            counts["H"] += int(h)
    return tuple(sorted((k, int(v)) for k, v in counts.items() if v))


def formula_dict(smiles: str) -> Dict[str, int]:
    return dict(formula_counter(smiles))


def add_formulae(values: Iterable[str]) -> Dict[str, int]:
    out: Counter[str] = Counter()
    for value in values:
        out.update(dict(formula_counter(value)))
    return dict(out)


def formula_equal(left: Iterable[str], right: Iterable[str]) -> bool:
    return add_formulae(left) == add_formulae(right)


def canonicalize_many(values: Iterable[str]) -> Tuple[str, ...]:
    return tuple(canonical_smiles(v) for v in values)


def is_concrete(value: Optional[str], unknown_token: str = "__UNKNOWN__") -> bool:
    return bool(value) and value != unknown_token
