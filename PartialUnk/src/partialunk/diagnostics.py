from __future__ import annotations

"""Diagnostics that do not participate in solving.

These helpers are useful for large benchmarks.  They can answer questions such
as: "does the supplied SynReactor backend reproduce the provided ground-truth
assignment?" and "which reactions are frontier-activatable from the currently
assigned labels?"

No diagnostic result is used as a search hint unless the caller explicitly
turns it into fixed assignments.  This avoids leaking benchmark ground truth
into the solver.
"""

from collections import deque
from itertools import permutations
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

from .applicability import RuleExecutionCache, RuleUseIndex
from .backend import ReactionBackend
from .model import Problem, ReactionSpec, SolveOptions


def _side_values(reaction: ReactionSpec, side: str, assignment: Mapping[str, str]) -> Tuple[str, ...] | None:
    letters = reaction.side(side)
    vals = []
    for letter in letters:
        value = assignment.get(letter)
        if value is None or value.startswith("__"):
            return None
        vals.append(value)
    return tuple(vals)


def _tuple_matches_expected(
    generated: Set[Tuple[str, ...]],
    expected: Tuple[str, ...],
    *,
    allow_output_permutations: bool,
) -> bool:
    if expected in generated:
        return True
    if allow_output_permutations:
        return any(tuple(p) in generated for p in set(permutations(expected, len(expected))))
    return False


def diagnose_ground_truth(
    problem: Problem,
    backend: ReactionBackend,
    options: SolveOptions | None = None,
    assignment: Mapping[str, str] | None = None,
) -> Dict[str, Any]:
    """Validate a known assignment against the rule pool and backend.

    Parameters
    ----------
    problem:
        The PartialUnk problem.  If ``assignment`` is not supplied,
        ``problem.ground_truth`` is used.
    backend:
        The SynReactor backend to test.
    options:
        Controls reverse-rule usage and output permutations.
    assignment:
        Optional explicit label->SMILES mapping.

    Returns
    -------
    dict
        Summary and per-reaction support details.  A reaction is supported when
        at least one compatible rule use generates the assigned opposite side
        from a complete assigned side.
    """
    options = options or SolveOptions()
    assignment = dict(assignment or problem.ground_truth)
    rule_index = RuleUseIndex(
        problem.reactions,
        problem.rules.values(),
        allow_rule_reverse=options.allow_rule_reverse,
    )
    cache = RuleExecutionCache(
        backend,
        allow_output_permutations=options.allow_output_permutations,
        max_tuples=options.max_generated_tuples_per_application,
    )

    missing_labels = sorted(set(problem.species) - set(assignment))
    reports: List[Dict[str, Any]] = []
    supported = 0
    unsupported = 0
    incomplete = 0

    for reaction in problem.reactions:
        reaction_report: Dict[str, Any] = {
            "reaction": reaction.name,
            "text": reaction.text(),
            "supported": False,
            "complete_sides": [],
            "attempts": [],
        }

        for input_side in ("lhs", "rhs"):
            input_values = _side_values(reaction, input_side, assignment)
            if input_values is None:
                continue
            output_side = reaction.opposite_side(input_side)
            expected = _side_values(reaction, output_side, assignment)
            if expected is None:
                continue
            reaction_report["complete_sides"].append(input_side)

            for rule, use in rule_index.get(reaction, input_side):
                generated = cache.apply(rule, input_values, use.direction)
                ok = _tuple_matches_expected(
                    generated,
                    expected,
                    allow_output_permutations=options.allow_output_permutations,
                )
                attempt = {
                    "rule": rule.name,
                    "direction": use.direction,
                    "input_side": input_side,
                    "output_side": output_side,
                    "input_values": input_values,
                    "expected_output": expected,
                    "generated_count": len(generated),
                    "generated_preview": list(sorted(generated))[:5],
                    "matches": ok,
                }
                reaction_report["attempts"].append(attempt)
                if ok:
                    reaction_report["supported"] = True

        if reaction_report["supported"]:
            supported += 1
        elif not reaction_report["complete_sides"]:
            incomplete += 1
        else:
            unsupported += 1

        reports.append(reaction_report)

    return {
        "assignment_size": len(assignment),
        "species_count": len(problem.species),
        "missing_labels": missing_labels,
        "supported_reactions": supported,
        "unsupported_reactions": unsupported,
        "incomplete_reactions": incomplete,
        "all_supported": unsupported == 0 and incomplete == 0 and not missing_labels,
        "rule_cache_size": cache.size,
        "rule_cache_hits": cache.hits,
        "rule_cache_misses": cache.misses,
        "unsupported": [r for r in reports if not r["supported"]],
        "reactions": reports,
    }


def diagnose_frontier(
    problem: Problem,
    assignment: Mapping[str, str],
) -> Dict[str, Any]:
    """Report complete, almost-complete, and dormant reaction sides.

    This is independent of chemistry; it only inspects the abstract bipartite
    graph under a partial assignment.
    """
    assigned = {k for k, v in assignment.items() if v and not str(v).startswith("__")}
    complete: List[Dict[str, Any]] = []
    almost: List[Dict[str, Any]] = []
    dormant: List[Dict[str, Any]] = []

    for reaction in problem.reactions:
        for side in ("lhs", "rhs"):
            letters = reaction.side(side)
            known = [x for x in letters if x in assigned]
            missing = [x for x in letters if x not in assigned]
            row = {
                "reaction": reaction.name,
                "text": reaction.text(),
                "side": side,
                "known": known,
                "missing": missing,
            }
            if not missing:
                complete.append(row)
            elif len(missing) == 1:
                almost.append(row)
            else:
                dormant.append(row)

    return {
        "assigned_count": len(assigned),
        "complete_sides": complete,
        "almost_complete_sides": almost,
        "dormant_sides": dormant,
        "n_complete_sides": len(complete),
        "n_almost_complete_sides": len(almost),
        "n_dormant_sides": len(dormant),
    }
