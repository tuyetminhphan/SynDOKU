"""Assess benchmark solutions against known assignments."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple


def _extract_orbits(orbits_obj: Any) -> List[Tuple[str, ...]]:
    """
    Convert SolveResult.info['orbits'] into a list of tuples of entity labels.
    Accepts:
      - list/tuple of Orbit-like objects with attribute `.entity_labels`
      - list/tuple of iterables of strings
    """
    out: List[Tuple[str, ...]] = []
    if not orbits_obj:
        return out

    for o in orbits_obj:
        entity_labels = tuple(getattr(o, "entity_labels", getattr(o, "letters", o)))
        if not entity_labels:
            continue
        out.append(tuple(entity_labels))
    return out


def _build_orbit_index(orbits: Sequence[Tuple[str, ...]]) -> Dict[str, int]:
    """
    entity label -> orbit_id, error if an entity label appears in multiple orbits.
    """
    idx: Dict[str, int] = {}
    for oid, orb in enumerate(orbits):
        for ltr in orb:
            if ltr in idx and idx[ltr] != oid:
                raise ValueError(f"Entity label {ltr!r} appears in multiple orbits.")
            idx[ltr] = oid
    return idx


@dataclass(frozen=True)
class NormalizedAssignment:
    """
    Orbit-invariant representation:
      - fixed: exact entity label->smiles for entity labels not in any orbit
      - orbit_values: per-orbit multiset of SMILES values (order-free)
    """

    fixed: Tuple[Tuple[str, str], ...]  # sorted by entity_label
    orbit_values: Tuple[Tuple[int, Tuple[Tuple[str, int], ...]], ...]
    # each item: (orbit_id, sorted tuple of (smiles, count))


def normalize_assignment(
    assignment: Mapping[str, str],
    orbits: Sequence[Tuple[str, ...]],
) -> NormalizedAssignment:
    """
    Normalize an assignment so that permutations within each orbit are treated as equivalent.

    :param assignment: Mapping from abstract entity labels to assigned values.
    :param orbits: Groups of interchangeable entity labels.
    :return: Canonical representation under permutations within each orbit.

    **Example**

    .. code-block:: python

        normalize_assignment({"A": "O", "B": "C"}, orbits=[["A", "B"]])
    """
    orbit_index = _build_orbit_index(orbits)

    fixed_items: List[Tuple[str, str]] = []
    orbit_multisets: Dict[int, Counter] = {}

    for entity_label, smiles in assignment.items():
        oid = orbit_index.get(entity_label, None)
        if oid is None:
            fixed_items.append((entity_label, smiles))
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
    fixed_mismatches: List[Tuple[str, str, str]]  # (entity_label, gt, sol)
    orbit_mismatches: List[
        Tuple[Tuple[str, ...], Any, Any]
    ]  # (orbit_entity_labels, gt_ctr, sol_ctr)


def compare_with_orbits(
    ground_truth: Mapping[str, str],
    solution: Mapping[str, str],
    orbits: Sequence[Tuple[str, ...]],
) -> MatchReport:
    """
    Compare ground_truth vs solution, treating entity labels within each orbit as interchangeable.

    :param ground_truth: Known assignment keyed by abstract entity label.
    :param solution: Assignment to compare with the ground truth.
    :param orbits: Groups of interchangeable entity labels.
    :return: Match report accounting for orbit-equivalent assignments.

    **Example**

    .. code-block:: python

        compare_with_orbits({"A": "O", "B": "C"}, {"A": "C", "B": "O"}, orbits=[["A", "B"]])
    """
    orbit_index = _build_orbit_index(orbits)

    gt_keys = set(ground_truth.keys())
    sol_keys = set(solution.keys())

    missing = sorted(gt_keys - sol_keys)
    extra = sorted(sol_keys - gt_keys)

    # Compare fixed (non-orbit) entity_labels exactly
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
            ground_truth[entity_label] for entity_label in orb if entity_label in ground_truth
        )
        sol_ctr = Counter(solution[label] for label in orb if label in solution)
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
    Compare the solver's assignments with the known assignment.

    The summary includes the solution count, the indices of correct solutions,
    whether the correct solution is unique, and the match report for each index.

    :param ground_truth: Known assignment keyed by abstract entity label.
    :param results: Solver output to assess.
    :return: Summary of the comparison between solver output and ground truth.

    **Example**

    .. code-block:: python

        summary = assess_solve_result({"A": "CCO"}, result)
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
