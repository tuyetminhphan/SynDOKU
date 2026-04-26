from __future__ import annotations

import logging
from collections import Counter
from itertools import product
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..Chem.utils import canonicalize_smiles
from ..Chem.formula import HillFormula
from ..Chem.formula_ops import element_counts
from .partial_unknown_rebalancer import PartialUnknownRebalancer

logger = logging.getLogger("syndoku.partial_unknown_inference")


class PartialUnknownRBLInferenceEngine:
    """
    Finalization-time SynRBL inference for partial-unknown solutions.

    This class ports the useful generated-frontier idea from PartialUnk v0.11
    into SynDOKU's current partial-unknown solver without replacing the solver's
    existing domain-pruning/search logic.

    Given a complete symbolic assignment that may still contain the unknown
    token, the engine repeatedly looks for reactions in which exactly one
    species is unresolved while the remaining side(s) are concrete.  For such a
    reaction it calls :class:`PartialUnknownRebalancer`, branches over all
    SynRBL candidates, inserts the inferred SMILES as a concrete assignment, and
    continues until no additional unknown can be inferred.

    The returned certificates distinguish:

    - ``inferable_unknowns``: unknown letters resolved to concrete SMILES;
    - ``uninferable_unknowns``: letters for which a one-missing-side RBL attempt
      was possible but generated no surviving candidate;
    - ``unreachable_unknowns``: letters that never became reachable from a
      concrete side, usually because too many upstream labels remained unknown.
    """

    def __init__(
        self,
        *,
        unknown_token: str = "__UNKNOWN__",
        allow_reuse: bool = True,
        implicit_temp: bool = False,
        remove_aam: bool = True,
        max_branches: int = 200,
        max_rounds: int = 20,
        reject_inferred_pool_members_when_no_reuse: bool = True,
        exact_checker: Optional[Callable[[Mapping[str, str]], bool]] = None,
        search_mode: str = "bfs",
        allow_reverse_inference: bool = True,
    ) -> None:
        self.unknown_token = str(unknown_token)
        self.allow_reuse = bool(allow_reuse)
        self.implicit_temp = bool(implicit_temp)
        self.remove_aam = bool(remove_aam)
        self.max_branches = int(max_branches)
        self.max_rounds = int(max_rounds)
        self.reject_inferred_pool_members_when_no_reuse = bool(
            reject_inferred_pool_members_when_no_reuse
        )
        mode = str(search_mode or "bfs").lower().replace("-", "_")
        self.search_mode = "dfs" if mode in {"dfs", "depth_first", "stack"} else "bfs"
        self.allow_reverse_inference = bool(allow_reverse_inference)
        self.exact_checker = exact_checker

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def expand_assignment(
        self,
        problem: Any,
        assignment: Mapping[str, str],
        *,
        domains: Optional[Mapping[str, Sequence[str]]] = None,
        rxn2temp_map: Optional[Mapping[Any, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Expand one partial-unknown assignment into concrete inferred branches.

        The same inference engine is used by BFS and DFS solver modes. The
        ``search_mode`` flag only changes the local inference frontier policy; it
        does not change candidate generation or validation.
        """
        base_assignment = {
            str(L): str(assignment.get(str(L), self.unknown_token))
            for L in getattr(problem, "letters", tuple())
        }
        for L, v in dict(assignment).items():
            base_assignment[str(L)] = str(v)

        initial_unknowns = sorted(
            L for L, v in base_assignment.items() if str(v) == self.unknown_token
        )
        if not initial_unknowns:
            cert = self._base_certificate(base_assignment, base_assignment)
            cert["exact_constraints_ok"] = self._exact_ok(base_assignment)
            return [cert]

        seed = self._base_certificate(base_assignment, base_assignment)
        seed["_inference_depth"] = 0
        frontier: List[Dict[str, Any]] = [seed]
        completed: List[Dict[str, Any]] = []
        truncated = False

        while frontier:
            cert = frontier.pop() if self.search_mode == "dfs" else frontier.pop(0)
            depth = int(cert.get("_inference_depth", 0))
            current = dict(cert["final_assignment"])

            if not self._has_unknown(current):
                completed.append(cert)
                continue

            if depth >= self.max_rounds:
                cert = dict(cert)
                cert["truncated"] = True
                cert.update(self._classify_remaining_unknowns(problem, current, rxn2temp_map=rxn2temp_map))
                completed.append(cert)
                truncated = True
                continue

            options = self._next_inference_options(
                problem,
                current,
                domains=domains,
                rxn2temp_map=rxn2temp_map,
            )
            if not options:
                cert = dict(cert)
                cert.update(self._classify_remaining_unknowns(problem, current, rxn2temp_map=rxn2temp_map))
                completed.append(cert)
                continue

            letter = sorted(options)[0]
            candidates = list(options[letter])
            if self.search_mode == "dfs":
                candidates = list(reversed(candidates))

            for cand in candidates:
                if len(completed) + len(frontier) >= self.max_branches:
                    truncated = True
                    break
                child = self._apply_candidate(cert, letter, cand)
                child["_inference_depth"] = depth + 1
                frontier.append(child)
            if truncated:
                break

        if frontier:
            completed.extend(frontier[: max(0, self.max_branches - len(completed))])

        if not completed:
            seed.update(self._classify_remaining_unknowns(problem, base_assignment, rxn2temp_map=rxn2temp_map))
            completed = [seed]

        out: List[Dict[str, Any]] = []
        seen: Set[Tuple[Tuple[str, str], ...]] = set()
        for cert in completed:
            final_assignment = {
                str(L): str(cert["final_assignment"].get(str(L), self.unknown_token))
                for L in getattr(problem, "letters", tuple())
            }
            cert = {k: v for k, v in dict(cert).items() if not str(k).startswith("_inference_")}
            cert["final_assignment"] = final_assignment
            cert.update(self._classify_remaining_unknowns(problem, final_assignment, rxn2temp_map=rxn2temp_map))
            cert["inferable_unknowns"] = sorted(cert.get("inferred_smiles", {}))
            cert["exact_constraints_ok"] = self._exact_ok(final_assignment)
            cert["truncated"] = bool(truncated or cert.get("truncated", False))
            key = tuple(sorted(final_assignment.items()))
            if key in seen:
                continue
            seen.add(key)
            out.append(cert)
            if len(out) >= self.max_branches:
                break

        return out

    # ------------------------------------------------------------------
    # inference internals
    # ------------------------------------------------------------------
    def _next_inference_options(
        self,
        problem: Any,
        assignment: Mapping[str, str],
        *,
        domains: Optional[Mapping[str, Sequence[str]]],
        rxn2temp_map: Optional[Mapping[Any, Any]],
    ) -> Dict[str, List[Dict[str, Any]]]:
        unknowns = {
            str(L) for L, v in assignment.items() if str(v) == self.unknown_token
        }
        if not unknowns:
            return {}

        working = self._working_domains(problem, assignment, domains=domains)
        rebalancer = PartialUnknownRebalancer(
            unknown_token=self.unknown_token,
            implicit_temp=self.implicit_temp,
            remove_aam=self.remove_aam,
                    allow_reverse_inference=self.allow_reverse_inference,
        )

        hints, contradiction = rebalancer.infer_all_single_unknown_structures(
            problem,
            working=working,
            assigned_full=assignment,
            rxn2temp_map=rxn2temp_map,
            structure_hints={
                str(L): str(v)
                for L, v in assignment.items()
                if str(v) != self.unknown_token
            },
        )
        if contradiction is not None:
            logger.debug("RBL unknown inference contradiction: %s", contradiction)
            return {}

        pool_values = {
            canonicalize_smiles(str(k))
            for k in getattr(problem, "fpool", {}).keys()
        }
        used_values = {
            canonicalize_smiles(str(v))
            for L, v in assignment.items()
            if str(v) != self.unknown_token
        }

        options: Dict[str, List[Dict[str, Any]]] = {}
        for L, payload in sorted(dict(hints).items()):
            sL = str(L)
            if sL not in unknowns:
                continue
            candidates = []
            for raw in list(payload.get("candidates", [])):
                cand = dict(raw)
                struct = cand.get("structure")
                if struct is None:
                    continue
                struct = canonicalize_smiles(str(struct))
                struct_key = canonicalize_smiles(struct)
                reject_reason: Optional[str] = None
                if not self.allow_reuse:
                    if struct_key in used_values:
                        reject_reason = "duplicate_in_current_assignment"
                    elif self.reject_inferred_pool_members_when_no_reuse and struct_key in pool_values:
                        reject_reason = "inferred_structure_is_pool_member"
                if reject_reason is not None:
                    cand["structure"] = struct
                    cand["rejected"] = True
                    cand["reject_reason"] = reject_reason
                    continue
                cand["structure"] = struct
                cand.setdefault("letter", sL)
                cand.setdefault("source", "rbl_rebalance")
                candidates.append(cand)
            if candidates:
                # Deterministic branch order.
                candidates.sort(key=lambda c: (str(c.get("structure", "")), str(c.get("reaction", "")), str(c.get("rule", ""))))
                options[sL] = candidates
        return options

    def _apply_candidate(
        self,
        cert: Mapping[str, Any],
        letter: str,
        cand: Mapping[str, Any],
    ) -> Dict[str, Any]:
        child = dict(cert)
        final_assignment = dict(child.get("final_assignment", {}))
        inferred_smiles = dict(child.get("inferred_smiles", {}))
        steps = list(child.get("steps", []))
        candidates = dict(child.get("inference_candidates", {}))

        L = str(letter)
        structure = str(cand["structure"])
        final_assignment[L] = structure
        inferred_smiles[L] = structure
        candidates.setdefault(L, [])
        candidates[L].append(self._jsonable_candidate(cand))

        step = {
            "letter": L,
            "structure": structure,
            "source": "rbl_rebalance",
            "reaction": str(cand.get("reaction", "")),
            "rule": str(cand.get("rule", "")),
            "rebalanced_rsmi": str(cand.get("rebalanced_rsmi", "")),
            "supporting_rules": [str(x) for x in cand.get("supporting_rules", [])],
            "supporting_reactions": [str(x) for x in cand.get("supporting_reactions", [])],
        }
        try:
            hill = cand.get("hill_formula") or HillFormula.from_smiles(structure, sum_comp=True)
            step["formula"] = hill.to_hill() if hasattr(hill, "to_hill") else repr(hill)
            step["counts"] = {str(k): int(v) for k, v in element_counts(hill).items() if int(v) != 0}
        except Exception:
            pass
        steps.append(step)

        child["final_assignment"] = final_assignment
        child["inferred_smiles"] = inferred_smiles
        child["inference_candidates"] = candidates
        child["steps"] = steps
        return child

    # ------------------------------------------------------------------
    # diagnostics
    # ------------------------------------------------------------------
    def _classify_remaining_unknowns(
        self,
        problem: Any,
        assignment: Mapping[str, str],
        *,
        rxn2temp_map: Optional[Mapping[Any, Any]],
    ) -> Dict[str, Any]:
        unknowns = sorted(
            str(L) for L, v in assignment.items() if str(v) == self.unknown_token
        )
        if not unknowns:
            return {
                "uninferable_unknowns": [],
                "unreachable_unknowns": [],
                "unknown_diagnostics": {},
            }

        diagnostics: Dict[str, Dict[str, Any]] = {L: {"letter": L, "reasons": []} for L in unknowns}
        reachable: Set[str] = set()
        attempted_without_candidate: Set[str] = set()

        working = self._working_domains(problem, assignment, domains=None)
        rebalancer = PartialUnknownRebalancer(
            unknown_token=self.unknown_token,
            implicit_temp=self.implicit_temp,
            remove_aam=self.remove_aam,
                    allow_reverse_inference=self.allow_reverse_inference,
        )

        for rx in getattr(problem, "reactions", ()):
            prep = rebalancer._build_partial_rsmi(  # intentionally uses the rebalancer's structural readiness test
                rx,
                working=working,
                assigned_full=assignment,
                structure_hints={
                    str(L): str(v)
                    for L, v in assignment.items()
                    if str(v) != self.unknown_token
                },
            )
            if prep.get("kind") != "single":
                involved = self._reaction_letters(rx)
                for L in sorted(set(unknowns) & involved):
                    diagnostics[L]["reasons"].append({
                        "reaction": str(rx),
                        "kind": "not_reachable_yet",
                        "detail": "reaction does not have exactly one unresolved species with the remaining side concrete",
                    })
                continue

            L = str(prep.get("letter"))
            if L not in diagnostics:
                continue
            reachable.add(L)
            out = rebalancer.infer_single_unknown_structures(
                rx,
                working=working,
                assigned_full=assignment,
                rxn2temp_map=rxn2temp_map,
                tpool=getattr(problem, "tpool", None),
                structure_hints={
                    str(k): str(v)
                    for k, v in assignment.items()
                    if str(v) != self.unknown_token
                },
            )
            if out.get("kind") == "skip":
                attempted_without_candidate.add(L)
                diagnostics[L]["reasons"].append({
                    "reaction": str(rx),
                    "kind": "rbl_no_candidate",
                    "partial_rsmi": str(prep.get("partial_rsmi", "")),
                    "unknown_on_lhs": bool(prep.get("unknown_on_lhs", False)),
                })
            else:
                diagnostics[L]["reasons"].append({
                    "reaction": str(rx),
                    "kind": "rbl_candidates_available",
                    "structures": [str(x) for x in out.get("structures", [])],
                })

        uninferable = sorted(attempted_without_candidate | (reachable - set(d for d, v in diagnostics.items() if any(r.get("kind") == "rbl_candidates_available" for r in v.get("reasons", [])))))
        unreachable = sorted(set(unknowns) - reachable)
        return {
            "uninferable_unknowns": uninferable,
            "unreachable_unknowns": unreachable,
            "unknown_diagnostics": diagnostics,
        }

    # ------------------------------------------------------------------
    # small helpers
    # ------------------------------------------------------------------
    def _working_domains(
        self,
        problem: Any,
        assignment: Mapping[str, str],
        *,
        domains: Optional[Mapping[str, Sequence[str]]],
    ) -> Dict[str, List[str]]:
        working: Dict[str, List[str]] = {}
        for L in getattr(problem, "letters", tuple()):
            sL = str(L)
            val = str(assignment.get(sL, self.unknown_token))
            if val != self.unknown_token:
                working[sL] = [val]
            elif domains is not None and sL in domains:
                # Keep the unknown token visible so the rebalancer treats the
                # letter as unresolved even if domains also contain pool values.
                vals = [str(v) for v in domains.get(sL, [])]
                working[sL] = vals if self.unknown_token in vals else [self.unknown_token] + vals
            else:
                working[sL] = [self.unknown_token]
        return working

    def _base_certificate(
        self,
        raw_assignment: Mapping[str, str],
        final_assignment: Mapping[str, str],
    ) -> Dict[str, Any]:
        return {
            "raw_assignment": {str(k): str(v) for k, v in sorted(raw_assignment.items())},
            "final_assignment": {str(k): str(v) for k, v in sorted(final_assignment.items())},
            "inferred_smiles": {},
            "inference_candidates": {},
            "inferable_unknowns": [],
            "uninferable_unknowns": [],
            "unreachable_unknowns": [],
            "unknown_diagnostics": {},
            "rejected_candidates": [],
            "steps": [],
            "exact_constraints_ok": None,
            "truncated": False,
        }

    def _has_unknown(self, assignment: Mapping[str, str]) -> bool:
        return any(str(v) == self.unknown_token for v in assignment.values())

    def _exact_ok(self, assignment: Mapping[str, str]) -> bool:
        if self.exact_checker is None:
            return True
        try:
            return bool(self.exact_checker(assignment))
        except Exception as exc:
            logger.debug("Exact checker failed during RBL inference finalization: %r", exc)
            return False

    @staticmethod
    def _reaction_letters(rxn: Any) -> Set[str]:
        return {str(t.letter) for t in rxn.lhs} | {str(t.letter) for t in rxn.rhs}

    @staticmethod
    def _jsonable_candidate(cand: Mapping[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in cand.items():
            if k == "hill_formula":
                try:
                    out["formula"] = v.to_hill() if hasattr(v, "to_hill") else repr(v)
                    out["counts"] = {str(a): int(b) for a, b in element_counts(v).items() if int(b) != 0}
                except Exception:
                    out["formula"] = repr(v)
            elif isinstance(v, (str, int, float, bool)) or v is None:
                out[str(k)] = v
            elif isinstance(v, (list, tuple, set)):
                out[str(k)] = [str(x) for x in v]
            else:
                out[str(k)] = str(v)
        return out
