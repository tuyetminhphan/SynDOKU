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
    Default mass getter: expects `formula_obj.monoisotopic_mass()`.

    Raise if missing; callers can pass a custom getter.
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
) -> Dict[str, Optional[int]]:
    """
    Precompute quantized masses for all pool candidates.

    Returns candidate_id -> int(round(mass * mass_scale)), or None if unknown.
    """
    getter = mass_getter or default_mass_getter
    out: Dict[str, Optional[int]] = {}
    for cid, obj in candidate_formula.items():
        try:
            m = float(getter(obj))
            out[cid] = int(round(m * float(mass_scale)))
        except Exception:
            out[cid] = None
    return out


def build_mass_index_for_letter(
    cids: Sequence[str],
    candidate_mass: Mapping[str, Optional[int]],
) -> MassIndexEntry:
    pairs: List[Tuple[int, str]] = []
    unknown: List[str] = []
    for cid in cids:
        m = candidate_mass.get(cid)
        if m is None:
            unknown.append(str(cid))
        else:
            pairs.append((int(m), str(cid)))
    pairs.sort(key=lambda x: x[0])
    masses = [p[0] for p in pairs]
    ids = [p[1] for p in pairs]
    return MassIndexEntry(masses=masses, ids=ids, unknown=unknown)


def build_mass_index(
    domains: Mapping[str, Sequence[str]],
    candidate_mass: Mapping[str, Optional[int]],
) -> MassIndex:
    return {L: build_mass_index_for_letter(domains[L], candidate_mass) for L in domains}


def mass_min_max(masses: Sequence[int]) -> Tuple[Optional[int], Optional[int]]:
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
) -> Tuple[Optional[int], Optional[int]]:
    """
    Compute min/max possible sum of coeff(L)*mass(L) for a linear expression.

    Returns (min_sum, max_sum) as scaled ints, or (None, None) if not computable
    due to missing known masses for some unassigned variable.
    """
    mn = 0
    mx = 0
    for L, coeff in letters_to_coeff.items():
        c = int(coeff)
        if c <= 0:
            continue

        if L in assigned:
            cid = assigned[L]
            m = candidate_mass.get(cid)
            if m is None:
                return None, None
            mn += c * int(m)
            mx += c * int(m)
            continue

        # unassigned: derive min/max over domain using known masses only
        vals: List[int] = []
        for cid in domains.get(L, ()):
            m = candidate_mass.get(cid)
            if m is not None:
                vals.append(int(m))

        if not vals:
            return None, None

        mn += c * min(vals)
        mx += c * max(vals)

    return mn, mx
