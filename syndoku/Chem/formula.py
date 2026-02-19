from __future__ import annotations
from dataclasses import dataclass
import re
from math import gcd
from functools import reduce
from typing import Dict, Tuple, Optional, List, Union
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .elements import MONOISOTOPIC_MASSES, HALOGENS

_TOKEN_RE = re.compile(r"([A-Z][a-z]?|\d+|\(|\)|\.)")
_CHARGE_RE = re.compile(r"([+-]\d*|[+-])$")


@dataclass(frozen=True)
class HillFormula:
    """
    Canonical formula container supporting Hill-format conventions and more.

    :param elements: mapping element symbol -> nonnegative integer count.
    :type elements: Dict[str, int]
    :param charge: optional integer net charge (positive for cations).
    :type charge: Optional[int]


    **Example**

    .. code-block:: python

        >>> from syndoku.Chem.formula import HillFormula
        >>> hf = HillFormula.parse("C6H6Cl2")
        >>> hf
        HillFormula(elements={'C': 6, 'H': 6, 'Cl': 2}, charge=None)

        >>> hf.elements
        {'C': 6, 'H': 6, 'Cl': 2}

        >>> hf.dbe
        3

        >>> hf.count("C")
        6

        >>> hf.to_dict()
        {'C': 6, 'H': 6, 'Cl': 2}

        >>> hf.to_tuple()
        (('C', 6), ('Cl', 2), ('H', 6))

        >>> hf.with_sorted()
        HillFormula(elements={'C': 6, 'H': 6, 'Cl': 2}, charge=None)

        >>> hf.to_hill()
        'C6H6Cl2'

        >>> hf.is_hydrocarbon()
        False

        >>> hf.monoisotopic_mass()
        147.9846555794

        >>> hf.empirical_formula()
        HillFormula(elements={'C': 3, 'H': 3, 'Cl': 1}, charge=None)

        >>> hf.empirical_formula().to_hill()
        'C3H3Cl'

    """

    elements: Dict[str, int]
    charge: Optional[int] = None

    # -------------------------
    # parsing & canonicalization
    # -------------------------
    @staticmethod
    def parse(s: str) -> "HillFormula":
        """
        Parse a formula string into a HillFormula. Supports:
          - element tokens (C, H, Cl, etc.)
          - integer multipliers after elements or groups: Fe2, (NO3)3
          - parentheses nesting (simple stack-based)
          - dot '.' separators for hydrates / adducts (e.g. CoCl2.6H2O)
          - trailing charges like 'NH4+' or 'SO4-2'
        (captures charge, but doesn't affect DBE/mass by default)

        :param s: formula string (e.g. 'C6H6', '(NH4)2SO4', 'CoCl2.6H2O', 'NH4+').
        :type s: str
        :return: HillFormula instance.
        :rtype: HillFormula
        :raises ValueError: when parsing fails.
        """

        if not s or not s.strip():
            raise ValueError("Empty formula string")

        s = s.strip()

        # extract trailing charge if present
        charge: Optional[int] = None
        m = _CHARGE_RE.search(s)
        if m:
            token = m.group(1)
            # remove token from string and parse numeric value if present
            s_core = s[: m.start()]
            # interpret '+', '-','+2','-3' etc.
            if token in ("+", "-"):
                charge = 1 if token == "+" else -1
            else:
                try:
                    charge = int(token)
                except Exception:
                    # if token is like '2+' or '3-' not matched, fallback
                    # try alternative pattern: trailing digits then sign
                    alt = re.search(r"(\d+)([+-])$", s)
                    if alt:
                        val = int(alt.group(1))
                        charge = val if alt.group(2) == "+" else -val
                    else:
                        raise ValueError(
                            f"Unrecognized trailing charge token: '{token}'"
                        )
            s = s_core.strip()
        # split dot-separated components and sum them
        parts = [p for p in s.split(".") if p]
        total: Dict[str, int] = {}
        for part in parts:
            # handle leading multiplier on a dot-component, e.g. '6H2O' or '3(OH)2'
            lead = re.match(r"^(\d+)(.+)$", part)
            if lead:
                mult = int(lead.group(1))
                core_part = lead.group(2)
            else:
                mult = 1
                core_part = part

            sub = _parse_formula_component(core_part)
            # merge, applying leading multiplier if any
            for el, cnt in sub.items():
                total[el] = total.get(el, 0) + cnt * mult

        return HillFormula(elements=total, charge=charge)

    # -------------------------
    # basic accessors & helpers
    # -------------------------
    def count(self, el: str) -> int:
        """
        Return the atom count for element `el`.

        :param el: Element symbol, e.g., "C".
        :type el: str
        :return: integer count (0 if absent).
        :rtype: int
        """
        return int(self.elements.get(el, 0))

    def to_dict(self) -> Dict[str, int]:
        """
        Return a shallow copy of the elements mapping.

        :return: dict element->count
        :rtype: Dict[str,int]
        """
        return dict(self.elements)

    def to_tuple(self) -> Tuple[Tuple[str, int], ...]:
        """
        Return elements as a sorted tuple of (element, count) pairs.

        :return: tuple of pairs.
        :rtype: Tuple[Tuple[str,int], ...]
        """
        return tuple(sorted((el, cnt) for el, cnt in self.elements.items() if cnt > 0))

    def with_sorted(self) -> "HillFormula":
        """
        Return a HillFormula canonicalized to Hill ordering (C, H, then alpha).

        :return: HillFormula with same counts but canonical ordering in `to_hill()`.
        :rtype: HillFormula
        """
        # ordering is handled by to_hill(), keep same elements dict
        return HillFormula(elements=dict(self.elements), charge=self.charge)

    def to_hill(self) -> str:
        """
        Render formula in Hill format string (canonicalized ordering).

        :return: Hill-format string (e.g., 'C6H6', 'H2O', 'C2H5Cl', 'Cl2').
        :rtype: str
        """
        c = self.count("C")
        h = self.count("H")
        parts = []
        if c > 0:
            if c > 0:
                parts.append(_fmt("C", c))
            if h > 0:
                parts.append(_fmt("H", h))
            for el in sorted(k for k in self.elements.keys() if k not in {"C", "H"}):
                v = self.count(el)
                if v > 0:
                    parts.append(_fmt(el, v))
        else:
            for el in sorted(k for k in self.elements.keys()):
                v = self.count(el)
                if v > 0:
                    parts.append(_fmt(el, v))
        s = "".join(parts)
        if self.charge is not None:
            ch = self.charge
            if ch == 1:
                s += "+"
            elif ch == -1:
                s += "-"
            else:
                # print as +n or -n
                s += ("+" + str(ch)) if ch > 0 else (str(ch))
        return s

    @staticmethod
    def from_smiles(smiles: str, sum_comp: bool = True) -> "HillFormula":
        """
        Build a HillFormula from a SMILES string.

        :param smiles: SMILES (may contain '.' separators for salts/mixtures).
        :param sum_comp: if True, sum all components into a single formula.
                            if False, components are still summed into one
                            HillFormula instance, but use `smiles_to_hill`
                            if you need per-component strings.
        :raises RuntimeError: if RDKit is not available.
        :raises ValueError: if a component cannot be parsed.
        """

        comps = [c.strip() for c in (smiles or "").split(".") if c.strip()]
        if not comps:
            # empty -> return empty formula
            return HillFormula(elements={}, charge=None) if sum_comp else []

        per_component_hfs: List[HillFormula] = []
        for comp in comps:
            mol = Chem.MolFromSmiles(comp, sanitize=True)
            if mol is None:
                raise ValueError(f"Cannot parse SMILES component: '{comp}'")
            rdkit_formula = rdMolDescriptors.CalcMolFormula(
                mol
            )  # RDKit returns Hill-order string
            hf_comp = HillFormula.parse(rdkit_formula)
            # net formal charge (captures [O-], [N+], etc.)
            # Chem.GetFormalCharge exists in RDKit; fallback is atom-sum just in case.
            try:
                q = int(Chem.GetFormalCharge(mol))
            except Exception:
                q = int(sum(a.GetFormalCharge() for a in mol.GetAtoms()))

            hf_comp = HillFormula(elements=hf_comp.elements, charge=(q if q != 0 else None))
            per_component_hfs.append(hf_comp)

        if not sum_comp:
            return per_component_hfs

        # sum element counts + charges across components
        total_el: Dict[str, int] = {}
        total_q = 0
        for hf in per_component_hfs:
            for el, cnt in hf.elements.items():
                total_el[el] = total_el.get(el, 0) + cnt
            total_q += int(hf.charge or 0)

        return HillFormula(elements=total_el, charge=(total_q if total_q != 0 else None))

    @staticmethod
    def s2h(smiles: str, sum_comp: bool = True) -> Union[str, List[str]]:
        """
        Return Hill-format string(s) for the given SMILES.

        :param smiles: SMILES string.
        :param sum_comp: if True, return a single Hill string (summed across components).
                               if False, return a list of per-component Hill strings.
        :raises RuntimeError: if RDKit is not available.
        """
        result = HillFormula.from_smiles(smiles, sum_comp=sum_comp)
        if isinstance(result, list):
            # list[HillFormula] -> list[str]
            return [hf.to_hill() for hf in result]
        else:
            return result.to_hill()

    # -------------------------
    # DBE, hydrocarbon checks
    # -------------------------
    @property
    def dbe(self) -> float:
        """
        Compute Double Bond Equivalent (DBE) / degree of unsaturation.

        Uses DBE = 1 + C - H/2 - X/2 + N/2,
        where X is total halogens (F,Cl,Br,I).  O, S, Si, P do not change DBE.

        :return: integer DBE (may be negative if formula odd/chemically nonsensical).
        :rtype: int
        """
        return dbe(self)

    def is_hydrocarbon(self) -> bool:
        """
        True if formula contains only C and H (no heteroatoms).

        :return: bool
        """
        return set(self.elements.keys()).issubset({"C", "H"})

    # -------------------------
    # mass & empirical
    # -------------------------
    def monoisotopic_mass(self, fallback: Optional[float] = None) -> float:
        """
        Compute approximate monoisotopic mass using internal mass table.

        :param fallback: value to use when an element's mass not found (if None,
                         KeyError is raised).
        :type fallback: Optional[float]
        :return: monoisotopic mass (float).
        :rtype: float
        :raises KeyError: if element mass missing and fallback is None.
        """
        total = 0.0
        for el, n in self.elements.items():
            if el not in MONOISOTOPIC_MASSES:
                if fallback is None:
                    raise KeyError(f"No monoisotopic mass for element '{el}'")
                mass = fallback
            else:
                mass = MONOISOTOPIC_MASSES[el]
            total += mass * float(n)
        return total

    def empirical_formula(self) -> "HillFormula":
        """
        Return the empirical (reduced) formula, dividing element counts by the GCD.

        :return: HillFormula with reduced integer counts (gcd=1).
        :rtype: HillFormula
        """
        vals = [v for v in self.elements.values() if v > 0]
        if not vals:
            return HillFormula({}, charge=self.charge)
        g = reduce(gcd, vals)
        if g <= 1:
            return self
        reduced = {el: cnt // g for el, cnt in self.elements.items() if cnt > 0}
        return HillFormula(reduced, charge=self.charge)


# ------------------------------
# wrapper for HillFormula.parse
# ------------------------------
def parse_hill(s: str) -> HillFormula:
    """
    Convenience wrapper for HillFormula.parse for backwards compatibility.

    :param s: formula string
    :type s: str
    :return: HillFormula
    :rtype: HillFormula

    **Example**

    .. code-block:: python

        >>> from syndoku.Chem.formula import parse_hill
        >>> hf2 = parse_hill('(CH3)2CO')
        >>> hf2
        HillFormula(elements={'C': 3, 'H': 6, 'O': 1}, charge=None)

        >>> hf2.to_hill()
        'C3H6O'
    """
    return HillFormula.parse(s)


# ------------------------------
# module-level helpers
# ------------------------------
def _fmt(el: str, n: int) -> str:
    return f"{el}{n if n != 1 else ''}"


def _parse_formula_component(s: str) -> Dict[str, int]:
    """
    Parse a single (dot-free) formula component without trailing charge.
    Supports parentheses and multipliers. Returns dict mapping element->count.

    E.g. 'C6H6' -> {'C':6,'H':6}
         'Fe(NO3)3' -> {'Fe':1,'N':3,'O':9}
    """
    if not s:
        return {}
    tokens = _TOKEN_RE.findall(s)
    if not tokens:
        # fallback: try direct element-number parsing (maybe single element)
        m = re.match(r"^([A-Z][a-z]?)(\d*)$", s)
        if not m:
            raise ValueError(f"Cannot parse formula component: '{s}'")
        el = m.group(1)
        n = int(m.group(2)) if m.group(2) else 1
        return {el: n}

    stack: list[Dict[str, int]] = [dict()]
    i = 0
    while i < len(tokens):
        tk = tokens[i]
        if tk == "(":
            # push a new dict
            stack.append(dict())
            i += 1
        elif tk == ")":
            # pop and multiply by next number if present
            if len(stack) < 2:
                raise ValueError("Unmatched ')' in formula")
            group = stack.pop()
            # peek multiplier
            mult = 1
            if i + 1 < len(tokens) and tokens[i + 1].isdigit():
                mult = int(tokens[i + 1])
                i += 1
            for el, cnt in group.items():
                stack[-1][el] = stack[-1].get(el, 0) + cnt * mult
            i += 1
        elif tk == ".":
            # dot should not appear inside a component; user should split by '.' before
            # but we tolerate it by simply skipping (component parsing expected dot-free)
            i += 1
            continue
        elif re.match(r"\d+$", tk):
            # stray multiplier without preceding element/group => error
            raise ValueError(f"Unexpected standalone multiplier '{tk}' in '{s}'")
        else:
            # element token like 'C' or 'Cl'
            el = tk
            num = 1
            if i + 1 < len(tokens) and tokens[i + 1].isdigit():
                num = int(tokens[i + 1])
                i += 1
            stack[-1][el] = stack[-1].get(el, 0) + num
            i += 1

    if len(stack) != 1:
        raise ValueError("Unbalanced parentheses in formula")
    return stack[0]

def dbe(formula: HillFormula) -> float:
    """
    Generalized DBE computation (charge-aware).

    DBE = (2C + 2 + N + P - H - X - q) / 2
      - C: carbon count
      - H: hydrogen count
      - X: halogens (F,Cl,Br,I)
      - N: nitrogen count
      - P: phosphorus count
      - q: net charge (e.g., -1 for an anion)

    Returns float because charged species can, in principle, yield half-integers.
    """
    C = formula.count("C")
    H = formula.count("H")
    N = formula.count("N")
    P = formula.count("P")
    X = sum(formula.count(x) for x in HALOGENS)
    q = int(formula.charge or 0)

    val = (2 * C + 2 + N + P - H - X - q) / 2.0

    # clean up tiny fp noise (e.g., 5.0000000002)
    if abs(val - round(val)) < 1e-9:
        return float(int(round(val)))
    return val


def dbe_old(formula: HillFormula) -> int:
    """
    Generalized DBE computation.

    DBE = 1 + C - H/2 - X/2 + N/2
      - C: carbon count
      - H: hydrogen count
      - X: halogens (F,Cl,Br,I)
      - N: nitrogen count

    :param formula: HillFormula
    :type formula: HillFormula
    :return: integer DBE
    :rtype: int
    """
    C = formula.count("C")
    H = formula.count("H")
    N = formula.count("N")
    X = sum(formula.count(x) for x in HALOGENS)
    # DBE may be fractional by formula; we cast to int after formula
    # (but should be integer for integer formulas)
    val = 1 + C - (H / 2.0) - (X / 2.0) + (N / 2.0)
    # round to nearest int safely (tolerate floating point small eps)
    return int(round(val))
