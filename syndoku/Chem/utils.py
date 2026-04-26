try:
    from rdkit import Chem
except ImportError:  # pragma: no cover
    Chem = None


def canonicalize_smiles(smiles: str) -> str:
    text = str(smiles).strip()
    if Chem is None or not text:
        return text
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return text
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)