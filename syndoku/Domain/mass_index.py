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


@dataclass(frozen=True)
class MassIndexEntry:
    """
    Per-letter mass index.

    - masses: sorted known masses (integers, already scaled)
    - ids: candidate ids aligned with masses
    - unknown: candidate ids with unknown mass (kept conservatively)
    """

    masses: List[int]
    ids: List[str]
    unknown: List[str]


MassIndex = Dict[str, MassIndexEntry]

# @dataclass
# class MassIndexCache:
#     """
#     Incremental per-letter mass index cache.

#     - candidate_mass: candidate_id -> scaled int mass or None
#     - entries: letter -> MassIndexEntry (sorted known masses + ids + unknown ids)
#     """
#     candidate_mass: Mapping[str, Optional[int]]
#     entries: Dict[str, "MassIndexEntry"]

#     @classmethod
#     def from_domains(
#         cls,
#         domains: Mapping[str, Sequence[str]],
#         candidate_mass: Mapping[str, Optional[int]],
#     ) -> "MassIndexCache":
#         from .mass_index import build_mass_index_for_letter  # avoid circular if needed

#         entries = {
#             L: build_mass_index_for_letter(domains[L], candidate_mass)
#             for L in domains
#         }
#         return cls(candidate_mass=candidate_mass, entries=entries)

#     def get(self, letter: str) -> "MassIndexEntry":
#         return self.entries[letter]

#     def refresh(self, letter: str, new_domain: Sequence[str]) -> None:
#         from .mass_index import build_mass_index_for_letter
#         self.entries[letter] = build_mass_index_for_letter(new_domain, self.candidate_mass)

#     def refresh_many(self, domains: Mapping[str, Sequence[str]], letters: Sequence[str]) -> None:
#         for L in letters:
#             if L in domains:
#                 self.refresh(L, domains[L])

#     def bounds(self, letter: str) -> Tuple[Optional[int], Optional[int]]:
#         from .mass_index import mass_min_max
#         entry = self.entries.get(letter)
#         if entry is None:
#             return None, None
#         return mass_min_max(entry.masses)


def default_mass_getter(formula_obj: Any) -> float:
    """
    Default mass getter using ``formula_obj.monoisotopic_mass()``.

    :param formula_obj: Formula-like object.
    :type formula_obj: Any
    :return: Monoisotopic mass.
    :rtype: float
    :raises TypeError: If the object does not implement
        ``.monoisotopic_mass()``.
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
    Precompute quantized masses for pool candidates.

    Returns ``candidate_id -> scaled_int_mass`` or ``None`` if unknown.

    :param candidate_formula: Mapping from candidate ID to formula-like object.
    :type candidate_formula: Mapping[str, Any]
    :param mass_scale: Integer quantization scale.
    :type mass_scale: int
    :param mass_getter: Optional custom mass getter.
    :type mass_getter: Optional[Callable[[Any], float]]
    :param unknown_token: Special token representing an unknown species.
    :type unknown_token: str
    :return: Mapping from candidate ID to quantized mass or ``None``.
    :rtype: Dict[str, Optional[int]]
    """
    getter = mass_getter or default_mass_getter
    out: Dict[str, Optional[int]] = {}
    for cid, obj in candidate_formula.items():
        if str(cid) == str(unknown_token):
            out[str(cid)] = None
            continue
        try:
            m = float(getter(obj))
            out[str(cid)] = int(round(m * float(mass_scale)))
        except Exception:
            out[str(cid)] = None
    return out


def build_mass_index_for_letter(
    cids: Sequence[str],
    candidate_mass: Mapping[str, Optional[int]],
    unknown_token: str = "__UNKNOWN__",
) -> MassIndexEntry:
    """
    Build a mass index for one letter domain.

    Unknown masses and the unknown token are placed in ``entry.unknown``.

    :param cids: Candidate IDs for one letter.
    :type cids: Sequence[str]
    :param candidate_mass: Mapping from candidate ID to quantized mass or ``None``.
    :type candidate_mass: Mapping[str, Optional[int]]
    :param unknown_token: Special token representing an unknown species.
    :type unknown_token: str
    :return: Mass index entry.
    :rtype: MassIndexEntry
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
    Build per-letter mass indexes.

    :param domains: Mapping from letter to domain candidates.
    :type domains: Mapping[str, Sequence[str]]
    :param candidate_mass: Mapping from candidate ID to quantized mass or ``None``.
    :type candidate_mass: Mapping[str, Optional[int]]
    :param unknown_token: Special token representing an unknown species.
    :type unknown_token: str
    :return: Per-letter mass index.
    :rtype: MassIndex
    """
    return {
        L: build_mass_index_for_letter(domains[L], candidate_mass, unknown_token=unknown_token)
        for L in domains
    }


def mass_min_max(masses: Sequence[int]) -> Tuple[Optional[int], Optional[int]]:
    """
    Return minimum and maximum of a sorted mass list.

    :param masses: Sorted mass sequence.
    :type masses: Sequence[int]
    :return: ``(min_mass, max_mass)`` or ``(None, None)`` if empty.
    :rtype: Tuple[Optional[int], Optional[int]]
    """
    if not masses:
        return None, None
    return int(masses[0]), int(masses[-1])


def keep_leq(entry: MassIndexEntry, ub: int) -> List[str]:
    j = bisect_right(entry.masses, int(ub))
    return entry.ids[:j] + entry.unknown


def keep_geq(entry: MassIndexEntry, lb: int) -> List[str]:
    j = bisect_left(entry.masses, int(lb))
    return entry.ids[j:] + entry.unknown


def keep_between(entry: MassIndexEntry, lo: int, hi: int) -> List[str]:
    """
    Keep candidates whose known mass lies in ``[lo, hi]``.

    Unknown-mass candidates are retained conservatively.

    :param entry: Mass index entry.
    :type entry: MassIndexEntry
    :param lo: Lower bound.
    :type lo: int
    :param hi: Upper bound.
    :type hi: int
    :return: Retained candidate IDs.
    :rtype: List[str]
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
    """
    allowed_set = set(int(x) for x in allowed)
    kept = [cid for (m, cid) in zip(entry.masses, entry.ids) if int(m) in allowed_set]
    return kept + entry.unknown


def range_sum_min_max(
    letters_to_coeff: Mapping[str, int],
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

    For unassigned letters, only known masses in the domain contribute to
    min/max bounds; if none are known, returns ``(None, None)``.

    :param letters_to_coeff: Linear expression ``letter -> coeff``.
    :type letters_to_coeff: Mapping[str, int]
    :param assigned: Current partial assignment.
    :type assigned: Mapping[str, str]
    :param domains: Current domains.
    :type domains: Mapping[str, Sequence[str]]
    :param candidate_mass: Mapping from candidate ID to quantized mass or ``None``.
    :type candidate_mass: Mapping[str, Optional[int]]
    :param unknown_token: Special token representing an unknown species.
    :type unknown_token: str
    :return: ``(min_sum, max_sum)`` as scaled ints, or ``(None, None)`` if not
        computable conservatively.
    :rtype: Tuple[Optional[int], Optional[int]]
    """
    mn = 0
    mx = 0

    for L, coeff in letters_to_coeff.items():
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
