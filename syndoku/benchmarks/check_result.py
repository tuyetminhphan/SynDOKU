"""Implementation helpers for :mod:`syndoku.benchmarks.check_result`."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple


def _extract_orbits(orbits_obj: Any) -> List[Tuple[str, ...]]:
    """
    Convert SolveResult.info['orbits'] into a list of tuples of letters.
    Accepts:
      - list/tuple of Orbit-like objects with attribute `.letters`
      - list/tuple of iterables of strings
    """
    out: List[Tuple[str, ...]] = []
    if not orbits_obj:
        return out

    for o in orbits_obj:
        if hasattr(o, "letters"):
            letters = tuple(getattr(o, "letters"))
        else:
            letters = tuple(o)
        if not letters:
            continue
        out.append(tuple(letters))
    return out


def _build_orbit_index(orbits: Sequence[Tuple[str, ...]]) -> Dict[str, int]:
    """
    letter -> orbit_id, error if a letter appears in multiple orbits.
    """
    idx: Dict[str, int] = {}
    for oid, orb in enumerate(orbits):
        for ltr in orb:
            if ltr in idx and idx[ltr] != oid:
                raise ValueError(f"Letter {ltr!r} appears in multiple orbits.")
            idx[ltr] = oid
    return idx


@dataclass(frozen=True)
class NormalizedAssignment:
    """
    Orbit-invariant representation:
      - fixed: exact letter->smiles for letters not in any orbit
      - orbit_values: per-orbit multiset of SMILES values (order-free)
    """

    fixed: Tuple[Tuple[str, str], ...]  # sorted by letter
    orbit_values: Tuple[Tuple[int, Tuple[Tuple[str, int], ...]], ...]
    # each item: (orbit_id, sorted tuple of (smiles, count))


def normalize_assignment(
    assignment: Mapping[str, str],
    orbits: Sequence[Tuple[str, ...]],
) -> NormalizedAssignment:
    """
    Normalize an assignment so that permutations within each orbit are treated as equivalent.
    """
    orbit_index = _build_orbit_index(orbits)

    fixed_items: List[Tuple[str, str]] = []
    orbit_multisets: Dict[int, Counter] = {}

    for letter, smiles in assignment.items():
        oid = orbit_index.get(letter, None)
        if oid is None:
            fixed_items.append((letter, smiles))
        else:
            orbit_multisets.setdefault(oid, Counter())[smiles] += 1

    fixed_items.sort(key=lambda x: x[0])

    orbit_values: List[Tuple[int, Tuple[Tuple[str, int], ...]]] = []
    for oid, ctr in sorted(orbit_multisets.items(), key=lambda x: x[0]):
        orbit_values.append((oid, tuple(sorted(ctr.items(), key=lambda x: x[0]))))

    return NormalizedAssignment(
        fixed=tuple(fixed_items),
        orbit_values=tuple(orbit_values),
    )


@dataclass
class MatchReport:
    """Describe comparison differences between one solution and ground truth."""

    ok: bool
    missing_in_solution: List[str]
    extra_in_solution: List[str]
    fixed_mismatches: List[Tuple[str, str, str]]  # (letter, gt, sol)
    orbit_mismatches: List[
        Tuple[Tuple[str, ...], Any, Any]
    ]  # (orbit_letters, gt_ctr, sol_ctr)


def compare_with_orbits(
    ground_truth: Mapping[str, str],
    solution: Mapping[str, str],
    orbits: Sequence[Tuple[str, ...]],
) -> MatchReport:
    """
    Compare ground_truth vs solution, treating letters within each orbit as interchangeable.
    """
    orbit_index = _build_orbit_index(orbits)

    gt_keys = set(ground_truth.keys())
    sol_keys = set(solution.keys())

    missing = sorted(gt_keys - sol_keys)
    extra = sorted(sol_keys - gt_keys)

    # Compare fixed (non-orbit) letters exactly
    fixed_mismatches: List[Tuple[str, str, str]] = []
    for k in sorted(gt_keys & sol_keys):
        if k in orbit_index:
            continue
        gt_v = ground_truth[k]
        sol_v = solution[k]
        if gt_v != sol_v:
            fixed_mismatches.append((k, gt_v, sol_v))

    # Compare each orbit as a multiset of smiles
    orbit_mismatches: List[Tuple[Tuple[str, ...], Any, Any]] = []
    for orb in orbits:
        gt_ctr = Counter(
            ground_truth[letter] for letter in orb if letter in ground_truth
        )
        sol_ctr = Counter(solution[letter] for letter in orb if letter in solution)
        if gt_ctr != sol_ctr:
            orbit_mismatches.append((tuple(orb), gt_ctr, sol_ctr))

    ok = (
        (not missing)
        and (not extra)
        and (not fixed_mismatches)
        and (not orbit_mismatches)
    )
    return MatchReport(
        ok=ok,
        missing_in_solution=missing,
        extra_in_solution=extra,
        fixed_mismatches=fixed_mismatches,
        orbit_mismatches=orbit_mismatches,
    )


def assess_solve_result(
    ground_truth: Mapping[str, str],
    results: Any,  # SolveResult
) -> Dict[str, Any]:
    """
    Returns a summary:
      {
        "n_solutions": int,
        "correct_solution_indices": [0, ...],
        "is_unique_correct": bool,
        "reports": {idx: MatchReport, ...},
      }
    """
    orbits = _extract_orbits(getattr(results, "info", {}).get("orbits", None))
    sols: List[Mapping[str, str]] = list(getattr(results, "solutions", []))

    reports: Dict[int, MatchReport] = {}
    correct: List[int] = []

    for i, sol in enumerate(sols):
        rep = compare_with_orbits(ground_truth, sol, orbits)
        reports[i] = rep
        if rep.ok:
            correct.append(i)

    return {
        "n_solutions": len(sols),
        "orbits": orbits,
        "correct_solution_indices": correct,
        "is_unique_correct": (len(correct) == 1),
        "reports": reports,
    }
