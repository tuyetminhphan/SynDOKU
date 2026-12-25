"""Chemical normalization and conversion utilities."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Any, List, Tuple, Iterable
from rdkit import Chem
from rdkit.Chem import Descriptors
from collections import Counter
from functools import lru_cache
from .formula import HillFormula

# Formula helpers


def element_counts(obj: Any) -> Dict[str, int]:
    """
    Convert a formula-like object into a normalized element-count dictionary.

    This helper accepts either a :class:`HillFormula`-like object or a plain
    mapping from element symbols to integer counts, and returns a canonical
    ``dict[str, int]`` with all zero-valued entries removed.

    Supported inputs include:

    - objects exposing a ``to_dict()`` method
    - objects exposing an ``elements`` attribute
    - plain mappings such as ``{"C": 6, "H": 6}``

    :param obj: Formula-like object or mapping of element counts.
    :return: Normalized element-count dictionary.
    :raises TypeError: If ``obj`` is not ``None``, not a mapping, and does not
        expose either ``to_dict()`` or ``elements``.

    **Example**

    .. code-block:: pycon

        >>> element_counts({"C": 2, "H": 4, "O": 0})
        {'C': 2, 'H': 4}
    """
    if obj is None:
        return {}

    if hasattr(obj, "to_dict"):
        raw = obj.to_dict()
        return {str(k): int(v) for k, v in raw.items() if int(v) != 0}

    if hasattr(obj, "elements"):
        raw = obj.elements
        return {str(k): int(v) for k, v in raw.items() if int(v) != 0}

    if isinstance(obj, Mapping):
        return {str(k): int(v) for k, v in obj.items() if int(v) != 0}

    raise TypeError(
        "Unsupported formula object: expected HillFormula-like object or mapping"
    )


def parse_formula(value: str) -> HillFormula:
    """
    Parse a molecular formula string into a :class:`HillFormula`.

    This function is for formula strings such as ``"C2H6"``, ``"H2O"``,
    or ``"CO2"``. It does not handle SMILES strings; SMILES-related parsing
    belongs in ``smiles_helpers.py``.

    :param value: Molecular formula string.
    :return: Parsed :class:`HillFormula` object.
    :raises Exception: Propagates any parsing error raised by
        :meth:`HillFormula.parse`.

    **Example**

    .. code-block:: pycon

        >>> formula = parse_formula("H2O")
        >>> element_counts(formula) == {"H": 2, "O": 1}
        True
    """
    return HillFormula.parse(str(value).strip())


def counts_from_formula(value: str) -> Dict[str, int]:
    """
    Parse a molecular formula string and return normalized element counts.

    This is a convenience wrapper around :func:`parse_formula` and
    :func:`element_counts`.

    :param value: Molecular formula string.
    :return: Normalized element-count dictionary.
    :raises Exception: Propagates any parsing error raised by
        :meth:`HillFormula.parse`.

    **Example**

    .. code-block:: pycon

        >>> counts_from_formula("C2H6")
        {'C': 2, 'H': 6}
    """
    return element_counts(parse_formula(value))


def counts_to_key(
    counts: Mapping[str, int], element_order: List[str]
) -> Tuple[int, ...]:
    """
    Convert an element-count mapping into a fixed-order tuple key.

    This is useful for hashing, indexing, or comparing formulas under a shared
    element ordering.

    :param counts: Element-count mapping.
    :param element_order: Ordered list of element symbols that defines the tuple
        layout.
    :return: Tuple of counts in the given element order.

    **Example**

    .. code-block:: pycon

        >>> counts_to_key({"C": 2, "H": 4}, ["C", "H", "O"])
        (2, 4, 0)
    """
    return tuple(int(counts.get(el, 0)) for el in element_order)


def scale_counts(counts: Mapping[str, int], n: int) -> Dict[str, int]:
    """
    Multiply an element-count mapping by an integer factor.

    Zero-valued entries in the result are removed.

    :param counts: Element-count mapping.
    :param n: Integer scale factor.
    :return: Scaled element-count dictionary.

    **Example**

    .. code-block:: pycon

        >>> scale_counts({"C": 2, "H": 4}, 3)
        {'C': 6, 'H': 12}
    """
    return {
        str(el): int(cnt) * int(n)
        for el, cnt in counts.items()
        if int(cnt) * int(n) != 0
    }


def scale_formula(
    a: HillFormula | Mapping[str, int],
    k: int,
) -> Dict[str, int]:
    """
    Multiply a formula-like object by an integer coefficient.

    This is a convenience wrapper around :func:`element_counts` and
    :func:`scale_counts`.

    :param a: Formula-like object or element-count mapping.
    :param k: Integer scale factor.
    :return: Scaled element-count dictionary.

    **Example**

    .. code-block:: pycon

        >>> scale_formula({"C": 2, "H": 4}, 2)
        {'C': 4, 'H': 8}
    """
    return scale_counts(element_counts(a), k)


def dominates(
    a: HillFormula | Mapping[str, int],
    b: HillFormula | Mapping[str, int],
) -> bool:
    """
    Test element-wise dominance of one formula over another.

    Formula ``a`` dominates formula ``b`` if, for every element present in
    ``b``, the count in ``a`` is greater than or equal to the count in ``b``.

    :param a: Candidate dominating formula.
    :param b: Candidate dominated formula.
    :return: ``True`` if ``a`` dominates ``b`` element-wise, otherwise
        ``False``.

    **Example**

    .. code-block:: pycon

        >>> dominates({"C": 6, "H": 6}, {"C": 2, "H": 2})
        True
    """
    da = element_counts(a)
    db = element_counts(b)
    return all(da.get(el, 0) >= n for el, n in db.items())


def equal(
    a: HillFormula | Mapping[str, int],
    b: HillFormula | Mapping[str, int],
) -> bool:
    """
    Compare two formula-like objects for exact element-wise equality.

    Both inputs may be either :class:`HillFormula`-like objects or plain
    element-count mappings. Missing elements are treated as zero after
    normalization.

    :param a: First formula-like object or element-count mapping.
    :param b: Second formula-like object or element-count mapping.
    :return: ``True`` if ``a`` and ``b`` represent the same element counts,
        otherwise ``False``.

    **Example**

    .. code-block:: pycon

        >>> equal({"C": 2, "H": 4}, {"H": 4, "C": 2})
        True
    """
    da = element_counts(a)
    db = element_counts(b)
    keys = set(da) | set(db)
    return all(int(da.get(k, 0)) == int(db.get(k, 0)) for k in keys)


def add_formula(
    a: HillFormula | Mapping[str, int],
    b: HillFormula | Mapping[str, int],
) -> Dict[str, int]:
    """
    Add two formula-like objects element-wise.

    :param a: First formula-like object or element-count mapping.
    :param b: Second formula-like object or element-count mapping.
    :return: Element-wise sum as a normalized dictionary.

    **Example**

    .. code-block:: pycon

        >>> add_formula({"C": 2, "H": 4}, {"O": 1})
        {'C': 2, 'H': 4, 'O': 1}
    """
    da = element_counts(a)
    db = element_counts(b)

    out: Dict[str, int] = dict(da)

    for el, n in db.items():
        out[el] = out.get(el, 0) + n

    return {k: v for k, v in out.items() if v != 0}


def add_formulas(
    values: Iterable[HillFormula | Mapping[str, int]],
) -> Dict[str, int]:
    """
    Add many formula-like objects element-wise.

    This is the plural version of :func:`add_formula`.

    :param values: Iterable of formula-like objects or element-count mappings.
    :return: Element-wise total as a normalized dictionary.

    **Example**

    .. code-block:: pycon

        >>> add_formulas([{"C": 2, "H": 4}, {"O": 1}, {"H": 2}])
        {'C': 2, 'H': 6, 'O': 1}
    """
    out: Dict[str, int] = {}

    for value in values:
        out = add_formula(out, value)

    return out


def formulas_equal(
    left: Iterable[HillFormula | Mapping[str, int]],
    right: Iterable[HillFormula | Mapping[str, int]],
) -> bool:
    """
    Compare whether two collections of formula-like objects have equal totals.

    :param left: Left collection of formula-like objects.
    :param right: Right collection of formula-like objects.
    :return: ``True`` if the total element counts are equal, otherwise
        ``False``.

    **Example**

    .. code-block:: pycon

        >>> formulas_equal(
        ...     [{"C": 2, "H": 4}, {"O": 1}],
        ...     [{"C": 2}, {"H": 4, "O": 1}],
        ... )
        True
    """
    return add_formulas(left) == add_formulas(right)


def subtract_formula(
    a: HillFormula | Mapping[str, int],
    b: HillFormula | Mapping[str, int],
) -> Optional[Dict[str, int]]:
    """
    Subtract one formula-like object from another element-wise.

    The subtraction is valid only if no element count becomes negative. If any
    count would become negative, ``None`` is returned.

    :param a: Minuend formula-like object or element-count mapping.
    :param b: Subtrahend formula-like object or element-count mapping.
    :return: Resulting element-count dictionary if subtraction is valid;
        otherwise ``None``.

    **Example**

    .. code-block:: pycon

        >>> subtract_formula({"C": 6, "H": 6}, {"C": 2, "H": 2})
        {'C': 4, 'H': 4}
    """
    da = element_counts(a)
    db = element_counts(b)
    out: Dict[str, int] = dict(da)

    for el, n in db.items():
        rem = out.get(el, 0) - n
        if rem < 0:
            return None
        if rem == 0:
            out.pop(el, None)
        else:
            out[el] = rem

    return out


# SMILES helpers


def clean_smiles(value: str) -> str:
    """
    Clean small copy/paste artifacts often found in manual SMILES pools.

    This removes leading/trailing whitespace and surrounding single or double
    quotes.

    :param value: Raw SMILES-like text.
    :return: Cleaned SMILES string.

    **Example**

    .. code-block:: pycon

        >>> clean_smiles(" 'CCO' ")
        'CCO'
    """
    return str(value).strip().strip("'").strip('"').strip()


@lru_cache(maxsize=200_000)
def mol_from_smiles(smiles: str) -> Chem.Mol:
    """
    Convert a SMILES string into an RDKit molecule.

    :param smiles: Input SMILES string.
    :return: RDKit molecule.
    :raises ValueError: If the SMILES string is empty or invalid.

    **Example**

    .. code-block:: pycon

        >>> mol = mol_from_smiles("CCO")
        >>> mol.GetNumAtoms()
        3
    """
    text = clean_smiles(smiles)

    if not text:
        raise ValueError("Invalid SMILES: empty string")

    mol = Chem.MolFromSmiles(text)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")

    return mol


@lru_cache(maxsize=200_000)
def canonicalize_smiles(
    smiles: str,
    remove_hs: bool = True,
    clear_atom_maps: bool = True,
    strict: bool = False,
) -> str:
    """
    Canonicalize a SMILES string.

    :param smiles: Input SMILES string.
    :param remove_hs: Whether to remove explicit hydrogens before
        canonicalization.
    :param clear_atom_maps: Whether to remove atom-map numbers before
        canonicalization.
    :param strict: raises ``ValueError`` for invalid SMILES input.
    :return: Canonical isomeric SMILES string.

    **Example**

    .. code-block:: python

        smiles = canonicalize_smiles("OCC")
    """
    text = clean_smiles(smiles)

    if not text:
        if strict:
            raise ValueError("Invalid SMILES: empty string")
        return text

    mol = Chem.MolFromSmiles(text)

    if mol is None:
        if strict:
            raise ValueError(f"Invalid SMILES: {smiles!r}")
        return text

    mol = Chem.Mol(mol)

    if clear_atom_maps:
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)

    if remove_hs:
        try:
            mol = Chem.RemoveHs(mol, sanitize=False)
            Chem.SanitizeMol(mol)
        except Exception:
            if strict:
                raise

    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def canonicalize_many(
    values: Iterable[str],
    remove_hs: bool = True,
    clear_atom_maps: bool = True,
    strict: bool = False,
) -> Tuple[str, ...]:
    """
    Canonicalize many SMILES strings using :func:`canonicalize_smiles`.

    This is tolerant: invalid SMILES strings are returned as cleaned original
    text values.

    :param values: Iterable of SMILES strings.
    :param remove_hs: Whether to remove explicit hydrogens before
        canonicalization.
    :param clear_atom_maps: Whether to remove atom-map numbers before
        canonicalization.
    :param strict: raises ``ValueError`` for invalid SMILES input.
    :return: Tuple of canonicalized SMILES strings.

    **Example**

    .. code-block:: pycon

        >>> canonicalize_many(["OCC", "C"])
        ('CCO', 'C')
    """
    return tuple(
        canonicalize_smiles(
            value, remove_hs=remove_hs, clear_atom_maps=clear_atom_maps, strict=strict
        )
        for value in values
    )


@lru_cache(maxsize=200_000)
def exact_mass(smiles: str) -> float:
    """
    Return the exact molecular weight for a SMILES string.

    :param smiles: Input SMILES string.
    :return: Exact molecular weight.
    :raises ValueError: If the SMILES string is empty or invalid.

    **Example**

    .. code-block:: pycon

        >>> round(exact_mass("O"), 3)
        18.011
    """
    return float(Descriptors.ExactMolWt(mol_from_smiles(smiles)))


@lru_cache(maxsize=200_000)
def formula_from_smiles(smiles: str) -> HillFormula:
    """
    Convert a SMILES string into a :class:`HillFormula`.

    This is the bridge from the SMILES helper layer into the formula helper
    layer.

    :param smiles: Input SMILES string.
    :return: Molecular formula as a :class:`HillFormula`.
    :raises ValueError: If the SMILES string is empty or invalid.
    :raises Exception: Propagates any error raised by
        :meth:`HillFormula.from_smiles`.

    **Example**

    .. code-block:: pycon

        >>> formula = formula_from_smiles("CCO")
        >>> element_counts(formula) == {"C": 2, "H": 6, "O": 1}
        True
    """
    return HillFormula.from_smiles(clean_smiles(smiles), sum_comp=True)


def clear_chemistry_caches() -> None:
    """
    Clear process-global chemistry caches used by benchmarked solves.
    Normal application code benefits from warm caches. A benchmark can call
    this helper immediately before timing a solve so an earlier configuration
    does not prime RDKit parsing, canonicalization, mass, or formula results for
    a later configuration.

    **Example**

    .. code-block:: python

        clear_chemistry_caches()
    """
    mol_from_smiles.cache_clear()
    canonicalize_smiles.cache_clear()
    exact_mass.cache_clear()
    formula_from_smiles.cache_clear()


def element_counts_from_smiles(smiles: str) -> Dict[str, int]:
    """
    Convert a SMILES string into normalized element counts.

    :param smiles: Input SMILES string.
    :return: Element-count dictionary.
    :raises ValueError: If the SMILES string is empty or invalid.

    **Example**

    .. code-block:: pycon

        >>> element_counts_from_smiles("CCO")
        {'C': 2, 'H': 6, 'O': 1}
    """
    return element_counts(formula_from_smiles(smiles))


def add_formulas_from_smiles(values: Iterable[str]) -> Dict[str, int]:
    """
    Add molecular formulas from many SMILES strings.

    :param values: Iterable of SMILES strings.
    :return: Total element-count dictionary.
    :raises ValueError: If any SMILES string is empty or invalid.

    **Example**

    .. code-block:: pycon

        >>> add_formulas_from_smiles(["CCO", "O"])
        {'C': 2, 'H': 8, 'O': 2}
    """
    out: Dict[str, int] = {}

    for value in values:
        counts = element_counts(formula_from_smiles(value))

        for el, n in counts.items():
            out[el] = out.get(el, 0) + n

    return {k: v for k, v in out.items() if v != 0}


def formulas_equal_from_smiles(
    left: Iterable[str],
    right: Iterable[str],
) -> bool:
    """
    Compare whether two collections of SMILES strings have equal total formulas.

    :param left: Left collection of SMILES strings.
    :param right: Right collection of SMILES strings.
    :return: ``True`` if the total molecular formulas are equal, otherwise
        ``False``.
    :raises ValueError: If any SMILES string is empty or invalid.

    **Example**

    .. code-block:: pycon

        >>> formulas_equal_from_smiles(["CCO", "O"], ["CC", "OO"])
        True
    """
    left_formulas = [formula_from_smiles(value) for value in left]
    right_formulas = [formula_from_smiles(value) for value in right]

    return formulas_equal(left_formulas, right_formulas)


def is_concrete(
    value: Optional[str],
    unknown_token: str = "__UNKNOWN__",
) -> bool:
    """
    Return whether a string value is known and not the unknown token.

    This is useful for filtering placeholder values in candidate pools.

    :param value: Candidate string value.
    :param unknown_token: Placeholder token used for unknown values.
    :return: ``True`` if ``value`` is non-empty and not equal to
        ``unknown_token``.

    **Example**

    .. code-block:: pycon

        >>> is_concrete("CCO")
        True

        >>> is_concrete("__UNKNOWN__")
        False
    """
    return bool(value) and value != unknown_token


def standardize_rsmi(
    rsmi: str,
    *,
    remove_aam: bool = True,
    ignore_stereo: bool = True,
) -> str:
    """
    Standardize a reaction SMILES string using SynKit.

    This function intentionally delegates reaction standardization to
    ``synkit.Chem.Reaction.standardize.Standardize`` only. Atom-map removal and
    stereo handling are controlled by SynKit's standardizer.

    :param rsmi: Reaction SMILES string.
    :param remove_aam: Whether to remove atom-mapping numbers.
    :param ignore_stereo: Whether to ignore stereochemistry during
        standardization.
    :return: Standardized reaction SMILES string.

    **Example**

    .. code-block:: pycon

        >>> standardize_rsmi("[CH3:1][OH:2]>>[CH2:1]=[O:2]")
        'CO>>C=O'
    """
    from synkit.Chem.Reaction.standardize import Standardize

    rsmi = str(rsmi).strip()

    if not rsmi:
        return rsmi

    return Standardize().fit(
        rsmi,
        remove_aam=remove_aam,
        ignore_stereo=ignore_stereo,
    )


def extract_rule_smirks(rule: Any) -> str:
    """
    Extract a SMIRKS string from a SynDOKU Template-like object.

    :param rule: Template-like object or raw SMIRKS string.
    :return: Rule SMIRKS string.
    :raises TypeError: If no SMIRKS string can be extracted.

    **Example**

    .. code-block:: python

        smirks = extract_rule_smirks("[C:1][O:2]>>[C:1]=[O:2]")
    """
    if isinstance(rule, str):
        smirks = rule
    else:
        smirks = None

        for attr in ("smirks", "template", "rxn_smarts", "reaction_smarts"):
            if hasattr(rule, attr):
                value = getattr(rule, attr)
                smirks = value() if callable(value) else value
                break

    if not smirks:
        raise TypeError(
            "rule must be a raw SMIRKS string or an object exposing "
            "a non-empty 'smirks' attribute"
        )

    return str(smirks).strip()


def side_to_tuple(
    side: str,
    remove_hs: bool = True,
    clear_atom_maps: bool = True,
    strict: bool = False,
) -> Optional[Tuple[str, ...]]:
    """
    Convert one reaction side into a tuple of canonical molecules.

    :param side: Dot-separated reaction side.
    :return: Molecule tuple, or ``None`` if canonicalization fails.
    :param remove_hs: Whether to remove explicit hydrogens where possible during
        normalization.
    :param clear_atom_maps: Whether to remove atom-map numbers during normalization.
    :param strict: Whether to raise on invalid input.

    **Example**

    .. code-block:: python

        molecules = side_to_tuple("O.CCO")
    """
    # Pre-process to extract and clean individual valid chemical strings
    parts = [part.strip() for part in str(side).split(".") if part.strip()]

    if not parts:
        return None

    try:
        return canonicalize_many(
            parts, remove_hs=remove_hs, clear_atom_maps=clear_atom_maps, strict=strict
        )
    except Exception:
        return None


def side_counter(
    side: str,
    remove_hs: bool = True,
    clear_atom_maps: bool = True,
    strict: bool = False,
) -> Counter:
    """
    Convert one side of a reaction SMILES into a canonical molecule multiset.

    :param side: Dot-separated reaction side string.
    :return: Canonical molecule counter.
    :param remove_hs: Whether to remove explicit hydrogens where possible during
        normalization.
    :param clear_atom_maps: Whether to remove atom-map numbers during normalization.
    :param strict: Whether to raise on invalid input.

    **Example**

    .. code-block:: python

        counts = side_counter("O.CCO.O")
    """
    side_tuple = side_to_tuple(
        side, remove_hs=remove_hs, clear_atom_maps=clear_atom_maps, strict=strict
    )
    return Counter(side_tuple)


def side_equiv(
    a: str,
    b: str,
    *,
    remove_hs: bool = True,
    clear_atom_maps: bool = True,
    strict: bool = False,
) -> bool:
    """
    Compare two reaction sides as canonical molecule multisets.

    :param a: First reaction side to compare.
    :param b: Second reaction side to compare.
    :param remove_hs: Whether to remove explicit hydrogens where possible during
        normalization.
    :param clear_atom_maps: Whether to remove atom-map numbers during normalization.
    :param strict: Whether to raise on invalid input.
    :return: Whether both sides contain the same canonical molecules with the same
        multiplicities.

    **Example**

    .. code-block:: python

        equivalent = side_equiv("O.CCO", "CCO.O")
    """
    options = {
        "remove_hs": remove_hs,
        "clear_atom_maps": clear_atom_maps,
        "strict": strict,
    }
    return side_counter(a, **options) == side_counter(b, **options)
