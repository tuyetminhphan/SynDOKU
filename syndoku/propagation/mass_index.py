"""Indexes for efficient molecular-mass bounds."""

from __future__ import annotations

from dataclasses import dataclass
from bisect import bisect_left, bisect_right
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from ..chem.elements import MONOISOTOPIC_MASSES
from ..chem.formula import HillFormula


@dataclass(frozen=True)
class MassIndexEntry:
    """
    Per-entity label mass index.

    - masses: sorted known masses (integers, already scaled)
    - ids: candidate ids aligned with masses
    - unknown: candidate ids with unknown mass (kept conservatively)
    """

    masses: List[int]
    ids: List[str]
    unknown: List[str]


MassIndex = Dict[str, MassIndexEntry]


def default_mass_getter(formula_obj: Any) -> float:
    """
    Default mass getter using ``formula_obj.monoisotopic_mass()``.

    :param formula_obj: Formula-like object.
    :return: Monoisotopic mass.
    :raises TypeError: If the object does not implement
        ``.monoisotopic_mass()``.

    **Example**

    .. code-block:: python

        mass = default_mass_getter(HillFormula.parse("H2O"))
    """
    fn = getattr(formula_obj, "monoisotopic_mass", None)
    if fn is None or not callable(fn):
        raise TypeError("Formula object does not implement .monoisotopic_mass()")
    return float(fn())


def compute_candidate_masses(
    candidate_formula: Mapping[str, Any],
    *,
    mass_scale: int,
    mass_getter: Optional[Callable[[Any], float]] = None,
    unknown_token: str = "__UNKNOWN__",
) -> Dict[str, Optional[int]]:
    """
    Precompute quantized masses for molecule candidates.

    For molecular formulas, scale each element's mass before summing its
    contributions. This keeps scaled mass additive across balanced reactions.

    :param candidate_formula: Mapping from candidate ID to formula-like object.
    :param mass_scale: Integer quantization scale.
    :param mass_getter: Optional custom molecular mass getter. Its results
        are scaled and rounded per candidate.
    :param unknown_token: Special token representing an unknown entity.
    :return: Scaled mass by candidate ID, with ``None`` for unknown masses.

    **Example**

    .. code-block:: pycon

        >>> from syndoku.chem.formula import HillFormula
        >>> from syndoku.propagation.mass_index import compute_candidate_masses
        >>> water = HillFormula.parse("H2O")
        >>> compute_candidate_masses({"water": water}, mass_scale=1000)
        {'water': 18011}
    """
    getter = mass_getter or default_mass_getter
    scaled_element_masses = {
        element: round(mass * mass_scale) for element, mass in MONOISOTOPIC_MASSES.items()
    }
    out: Dict[str, Optional[int]] = {}
    for cid, obj in candidate_formula.items():
        if str(cid) == str(unknown_token):
            out[str(cid)] = None
            continue
        try:
            if mass_getter is None and isinstance(obj, HillFormula):
                out[str(cid)] = sum(
                    scaled_element_masses[element] * count
                    for element, count in obj.elements.items()
                )
            else:
                out[str(cid)] = round(float(getter(obj)) * mass_scale)
        except Exception:
            out[str(cid)] = None
    return out


def build_mass_index_for_entity_label(
    cids: Sequence[str],
    candidate_mass: Mapping[str, Optional[int]],
    unknown_token: str = "__UNKNOWN__",
) -> MassIndexEntry:
    """
    Build a mass index for one entity label domain.

    Unknown masses and the unknown token are placed in ``entry.unknown``.

    :param cids: Candidate IDs for one entity label.
    :param candidate_mass: Mapping from candidate ID to quantized mass or ``None``.
    :param unknown_token: Special token representing an unknown entity.
    :return: Mass index entry.

    **Example**

    .. code-block:: python

        entry = build_mass_index_for_entity_label(["H2", "H4"], {"H2": 2, "H4": 4})
    """
    pairs: List[Tuple[int, str]] = []
    unknown: List[str] = []

    for cid in cids:
        scid = str(cid)
        if scid == str(unknown_token):
            unknown.append(scid)
            continue
        m = candidate_mass.get(scid)
        if m is None:
            unknown.append(scid)
        else:
            pairs.append((int(m), scid))

    pairs.sort(key=lambda x: x[0])
    masses = [p[0] for p in pairs]
    ids = [p[1] for p in pairs]
    return MassIndexEntry(masses=masses, ids=ids, unknown=unknown)


def build_mass_index(
    domains: Mapping[str, Sequence[str]],
    candidate_mass: Mapping[str, Optional[int]],
    unknown_token: str = "__UNKNOWN__",
) -> MassIndex:
    """
    Build a mass index for each entity.

    :param domains: Mapping from entity label to domain candidates.
    :param candidate_mass: Mapping from candidate ID to quantized mass or ``None``.
    :param unknown_token: Special token representing an unknown entity.
    :return: Per-entity label mass index.

    **Example**

    .. code-block:: pycon

        >>> from syndoku.propagation.mass_index import build_mass_index
        >>> index = build_mass_index({"A": ["H2", "H4"]}, {"H2": 2, "H4": 4})
        >>> index["A"].masses
        [2, 4]
    """
    return {
        L: build_mass_index_for_entity_label(
            domains[L], candidate_mass, unknown_token=unknown_token
        )
        for L in domains
    }


def mass_min_max(masses: Sequence[int]) -> Tuple[Optional[int], Optional[int]]:
    """
    Return minimum and maximum of a sorted mass list.

    :param masses: Sorted mass sequence.
    :return: ``(min_mass, max_mass)`` or ``(None, None)`` if empty.

    **Example**

    .. code-block:: python

        bounds = mass_min_max([2, 4, 8])
    """
    if not masses:
        return None, None
    return int(masses[0]), int(masses[-1])


def keep_leq(entry: MassIndexEntry, ub: int) -> List[str]:
    """
    Keep candidates at or below an upper mass bound and retain candidates with unknown mass.

    :param entry: Sorted mass index for one entity domain.
    :param ub: Inclusive upper mass bound.
    :return: Candidates at or below the bound and candidates with unknown mass.

    **Example**

    .. code-block:: python

        entry = build_mass_index_for_entity_label(["H2", "H4"], {"H2": 2, "H4": 4})
        kept = keep_leq(entry, 2)
    """
    j = bisect_right(entry.masses, int(ub))
    return entry.ids[:j] + entry.unknown


def keep_geq(entry: MassIndexEntry, lb: int) -> List[str]:
    """
    Keep candidates at or above a lower mass bound and retain candidates with unknown mass.

    :param entry: Sorted mass index for one entity domain.
    :param lb: Inclusive lower mass bound.
    :return: Candidates at or above the bound and candidates with unknown mass.

    **Example**

    .. code-block:: python

        entry = build_mass_index_for_entity_label(["H2", "H4"], {"H2": 2, "H4": 4})
        kept = keep_geq(entry, 4)
    """
    j = bisect_left(entry.masses, int(lb))
    return entry.ids[j:] + entry.unknown


def keep_between(entry: MassIndexEntry, lo: int, hi: int) -> List[str]:
    """
    Keep candidates whose known mass lies in ``[lo, hi]``.

    Unknown-mass candidates are retained conservatively.

    :param entry: Mass index entry.
    :param lo: Lower bound.
    :param hi: Upper bound.
    :return: Retained candidate IDs.

    **Example**

    .. code-block:: python

        entry = build_mass_index_for_entity_label(["H2", "H4"], {"H2": 2, "H4": 4})
        kept = keep_between(entry, 2, 3)
    """
    lo = int(lo)
    hi = int(hi)
    if lo > hi:
        return entry.unknown[:]
    left = bisect_left(entry.masses, lo)
    right = bisect_right(entry.masses, hi)
    return entry.ids[left:right] + entry.unknown


def keep_in_set(entry: MassIndexEntry, allowed: Iterable[int]) -> List[str]:
    """
    Keep candidates whose (known) mass is in `allowed`. Unknowns are kept.

    :param entry: Sorted mass index for one entity domain.
    :param allowed: Permitted quantized mass values.
    :return: Candidates with an allowed mass and candidates with unknown mass.

    **Example**

    .. code-block:: python

        entry = build_mass_index_for_entity_label(["H2", "H4"], {"H2": 2, "H4": 4})
        kept = keep_in_set(entry, {4})
    """
    allowed_set = set(int(x) for x in allowed)
    kept = [cid for (m, cid) in zip(entry.masses, entry.ids) if int(m) in allowed_set]
    return kept + entry.unknown


def range_sum_min_max(
    entity_labels_to_coeff: Mapping[str, int],
    *,
    assigned: Mapping[str, str],
    domains: Mapping[str, Sequence[str]],
    candidate_mass: Mapping[str, Optional[int]],
    unknown_token: str = "__UNKNOWN__",
) -> Tuple[Optional[int], Optional[int]]:
    """
    Compute min/max possible sum of ``coeff(L) * mass(L)``.

    If any required assigned variable is bound to the unknown token or to a
    candidate with unknown mass, returns ``(None, None)`` conservatively.

    For unassigned entity labels, only known masses in the domain contribute to
    min/max bounds; if none are known, returns ``(None, None)``.

    :param entity_labels_to_coeff: Linear expression ``entity_label -> coeff``.
    :param assigned: Current partial assignment.
    :param domains: Current domains.
    :param candidate_mass: Mapping from candidate ID to quantized mass or ``None``.
    :param unknown_token: Special token representing an unknown entity.
    :return: ``(min_sum, max_sum)`` as scaled ints, or ``(None, None)`` if not
        computable conservatively.

    **Example**

    .. code-block:: python

        bounds = range_sum_min_max(
            {"A": 2},
            assigned={},
            domains={"A": ["H2", "H4"]},
            candidate_mass={"H2": 2, "H4": 4},
        )
    """
    mn = 0
    mx = 0

    for L, coeff in entity_labels_to_coeff.items():
        c = int(coeff)
        if c <= 0:
            continue

        if L in assigned:
            cid = str(assigned[L])
            if cid == str(unknown_token):
                return None, None
            m = candidate_mass.get(cid)
            if m is None:
                return None, None
            mn += c * int(m)
            mx += c * int(m)
            continue

        vals: List[int] = []
        for cid in domains.get(L, ()):
            scid = str(cid)
            if scid == str(unknown_token):
                continue
            m = candidate_mass.get(scid)
            if m is not None:
                vals.append(int(m))

        if not vals:
            return None, None

        mn += c * min(vals)
        mx += c * max(vals)

    return mn, mx
