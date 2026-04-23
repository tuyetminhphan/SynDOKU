from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..Chem.formula import HillFormula
from ..Chem.formula_ops import element_counts

logger = logging.getLogger("syndoku.partial_unknown_pruner")


class PartialUnknownPruner:
    """
    Branch-local pruner for partial-unknown mode.

    This class is intentionally separate from ``DomainPruner`` so the standard
    domain pruning logic remains unchanged.

    Formula policy
    --------------
    - Concrete formulas are taken from ``problem.fpool`` first.
    - If a concrete candidate is not present in ``problem.fpool``, a conservative
      fallback is attempted with ``HillFormula.from_smiles(value, sum_comp=True)``.
    - Inferred missing-species formulas are materialized as
      ``HillFormula(elements={...}, charge=None)``.
    """

    def __init__(self, *, unknown_token: str = "__UNKNOWN__") -> None:
        self.unknown_token = str(unknown_token)
        self.last_unknown_formula_hints: Dict[str, Dict[str, Any]] = {}
        self.last_multi_unknown_residuals: List[Dict[str, Any]] = []
        self.last_contradiction: Optional[Dict[str, Any]] = None

    @staticmethod
    def _collapse_terms(terms: Iterable[Any]) -> Dict[str, int]:
        out: Dict[str, int] = Counter()
        for t in terms:
            out[str(t.letter)] += int(t.coeff)
        return dict(out)

    @staticmethod
    def _counts_add_inplace(dst: Dict[str, int], src: Mapping[str, int], coeff: int = 1) -> None:
        for elem, val in src.items():
            ival = int(val)
            if ival == 0:
                continue
            dst[str(elem)] = int(dst.get(str(elem), 0)) + int(coeff) * ival

    @staticmethod
    def _counts_subtract(lhs: Mapping[str, int], rhs: Mapping[str, int]) -> Dict[str, int]:
        keys = set(lhs) | set(rhs)
        return {str(k): int(lhs.get(k, 0)) - int(rhs.get(k, 0)) for k in keys}

    @staticmethod
    def _counts_nonnegative(counts: Mapping[str, int]) -> bool:
        return all(int(v) >= 0 for v in counts.values())

    @staticmethod
    def _counts_divisible(counts: Mapping[str, int], denom: int) -> bool:
        d = int(denom)
        if d <= 0:
            return False
        return all(int(v) % d == 0 for v in counts.values())

    @staticmethod
    def _counts_divide(counts: Mapping[str, int], denom: int) -> Dict[str, int]:
        d = int(denom)
        if d <= 0:
            raise ValueError("denom must be positive")
        return {str(k): int(v) // d for k, v in counts.items() if int(v) != 0}

    @staticmethod
    def _counts_equal(a: Mapping[str, int], b: Mapping[str, int]) -> bool:
        keys = set(a) | set(b)
        return all(int(a.get(k, 0)) == int(b.get(k, 0)) for k in keys)

    @staticmethod
    def _repr_formula(formula: HillFormula) -> str:
        return repr(formula)

    @classmethod
    def _formula_from_candidate(
        cls,
        value: str,
        *,
        candidate_formula: Mapping[str, Any],
        unknown_token: str,
    ) -> Optional[HillFormula]:
        sval = str(value)
        if sval == str(unknown_token):
            return None

        obj = candidate_formula.get(sval)
        if obj is not None:
            if isinstance(obj, HillFormula):
                return obj
            try:
                counts = element_counts(obj)
                return HillFormula(
                    elements={str(k): int(v) for k, v in counts.items() if int(v) != 0},
                    charge=getattr(obj, "charge", None),
                )
            except Exception:
                pass

        try:
            return HillFormula.from_smiles(sval, sum_comp=True)
        except Exception:
            return None

    @classmethod
    def _counts_from_candidate(
        cls,
        value: str,
        *,
        candidate_formula: Mapping[str, Any],
        unknown_token: str,
    ) -> Optional[Dict[str, int]]:
        form = cls._formula_from_candidate(
            value,
            candidate_formula=candidate_formula,
            unknown_token=unknown_token,
        )
        if form is None:
            return None
        return element_counts(form)

    @classmethod
    def _hillformula_from_counts(cls, counts: Mapping[str, int]) -> HillFormula:
        clean = {str(k): int(v) for k, v in counts.items() if int(v) != 0}
        return HillFormula(elements=clean, charge=None)

    @classmethod
    def _letter_formula_if_concrete(
        cls,
        letter: str,
        *,
        working: Mapping[str, Sequence[str]],
        assigned_full: Mapping[str, str],
        candidate_formula: Mapping[str, Any],
        unknown_token: str,
    ) -> Optional[Dict[str, int]]:
        L = str(letter)
        if L in assigned_full:
            return cls._counts_from_candidate(
                str(assigned_full[L]),
                candidate_formula=candidate_formula,
                unknown_token=unknown_token,
            )

        vals = [str(v) for v in working.get(L, ())]
        if len(vals) != 1:
            return None
        return cls._counts_from_candidate(
            vals[0],
            candidate_formula=candidate_formula,
            unknown_token=unknown_token,
        )

    @classmethod
    def _prune_letter_to_exact_counts(
        cls,
        letter: str,
        *,
        working: Mapping[str, Sequence[str]],
        candidate_formula: Mapping[str, Any],
        target_counts: Mapping[str, int],
        unknown_token: str,
    ) -> List[str]:
        kept: List[str] = []
        for cid in working.get(str(letter), ()):
            scid = str(cid)
            if scid == str(unknown_token):
                kept.append(scid)
                continue
            counts = cls._counts_from_candidate(
                scid,
                candidate_formula=candidate_formula,
                unknown_token=unknown_token,
            )
            if counts is not None and cls._counts_equal(counts, target_counts):
                kept.append(scid)
        return kept

    @classmethod
    def _single_letter_residual(
        cls,
        rxn: Any,
        *,
        working: Mapping[str, Sequence[str]],
        assigned_full: Mapping[str, str],
        candidate_formula: Mapping[str, Any],
        unknown_token: str,
    ) -> Dict[str, Any]:
        lhs = cls._collapse_terms(rxn.lhs)
        rhs = cls._collapse_terms(rxn.rhs)
        letters = sorted(set(lhs) | set(rhs))

        concrete: Dict[str, Dict[str, int]] = {}
        unresolved: List[str] = []
        latent_letters: Set[str] = set()

        for L in letters:
            counts = cls._letter_formula_if_concrete(
                L,
                working=working,
                assigned_full=assigned_full,
                candidate_formula=candidate_formula,
                unknown_token=unknown_token,
            )
            if counts is not None:
                concrete[L] = counts
                continue

            unresolved.append(L)
            vals = [str(v) for v in working.get(L, ())]
            if str(assigned_full.get(L, "")) == str(unknown_token) or str(unknown_token) in vals:
                latent_letters.add(L)

        if not unresolved:
            return {"kind": "none"}

        lhs_unknown = [L for L in unresolved if L in lhs]
        rhs_unknown = [L for L in unresolved if L in rhs]

        lhs_known_total: Dict[str, int] = {}
        for L, coeff in lhs.items():
            if L in concrete:
                cls._counts_add_inplace(lhs_known_total, concrete[L], coeff=int(coeff))

        rhs_known_total: Dict[str, int] = {}
        for L, coeff in rhs.items():
            if L in concrete:
                cls._counts_add_inplace(rhs_known_total, concrete[L], coeff=int(coeff))

        rxn_label = str(rxn)

        if len(unresolved) == 1:
            X = unresolved[0]
            coeff = int(lhs.get(X, 0) or rhs.get(X, 0))
            if coeff <= 0:
                return {"kind": "skip"}

            if X in lhs:
                residual = cls._counts_subtract(rhs_known_total, lhs_known_total)
                side = "lhs"
            else:
                residual = cls._counts_subtract(lhs_known_total, rhs_known_total)
                side = "rhs"

            if not cls._counts_nonnegative(residual):
                return {
                    "kind": "contradiction",
                    "reason": "negative_residual",
                    "letter": X,
                    "reaction": rxn_label,
                    "residual_counts": residual,
                }

            if not cls._counts_divisible(residual, coeff):
                return {
                    "kind": "contradiction",
                    "reason": "non_divisible_residual",
                    "letter": X,
                    "reaction": rxn_label,
                    "residual_counts": residual,
                    "coeff": coeff,
                }

            inferred = cls._counts_divide(residual, coeff)
            inferred_formula = cls._hillformula_from_counts(inferred)
            return {
                "kind": "single",
                "letter": X,
                "coeff": coeff,
                "side": side,
                "counts": inferred,
                "formula": cls._repr_formula(inferred_formula),
                "hill_formula": inferred_formula,
                "reaction": rxn_label,
                "is_latent": X in latent_letters,
            }

        unresolved_all_on_lhs = len(lhs_unknown) == len(unresolved)
        unresolved_all_on_rhs = len(rhs_unknown) == len(unresolved)

        if unresolved_all_on_lhs:
            residual = cls._counts_subtract(rhs_known_total, lhs_known_total)
            side = "lhs"
        elif unresolved_all_on_rhs:
            residual = cls._counts_subtract(lhs_known_total, rhs_known_total)
            side = "rhs"
        else:
            return {"kind": "skip"}

        if not cls._counts_nonnegative(residual):
            return {
                "kind": "contradiction",
                "reason": "negative_group_residual",
                "letters": unresolved,
                "reaction": rxn_label,
                "residual_counts": residual,
            }

        residual_formula = cls._hillformula_from_counts(residual)
        return {
            "kind": "group",
            "letters": unresolved,
            "side": side,
            "counts": residual,
            "formula": cls._repr_formula(residual_formula),
            "hill_formula": residual_formula,
            "reaction": rxn_label,
        }

    def iterative_prune(
        self,
        problem: Any,
        *,
        domains: Dict[str, List[str]],
        assigned: Optional[Mapping[str, str]] = None,
        max_iters: int = 3,
    ) -> Tuple[Dict[str, List[str]], bool]:
        """
        Apply partial-unknown-specific pruning.

        Returns
        -------
        Tuple[Dict[str, List[str]], bool]
            (possibly pruned domains, contradiction)
        """
        working = {str(k): list(v) for k, v in domains.items()}
        assigned_full = {str(k): str(v) for k, v in dict(assigned or {}).items()}
        unknown_token = str(getattr(problem, "unknown_token", self.unknown_token))
        candidate_formula = getattr(problem, "fpool", {})

        self.last_unknown_formula_hints = {}
        self.last_multi_unknown_residuals = []
        self.last_contradiction = None

        changed = True
        it = 0
        while changed and it < int(max_iters):
            changed = False
            it += 1

            per_letter: Dict[str, Dict[str, Any]] = {}
            group_residuals: List[Dict[str, Any]] = []

            for rx in problem.reactions:
                ev = self._single_letter_residual(
                    rx,
                    working=working,
                    assigned_full=assigned_full,
                    candidate_formula=candidate_formula,
                    unknown_token=unknown_token,
                )
                kind = str(ev.get("kind", "skip"))

                if kind == "contradiction":
                    self.last_unknown_formula_hints = {}
                    self.last_multi_unknown_residuals = group_residuals
                    self.last_contradiction = dict(ev)
                    logger.debug("Partial-unknown contradiction: %s", ev)
                    return {str(L): [] for L in working}, True

                if kind == "group":
                    group_residuals.append(ev)
                    continue

                if kind != "single":
                    continue

                L = str(ev["letter"])
                counts = {str(k): int(v) for k, v in dict(ev["counts"]).items() if int(v) != 0}
                slot = per_letter.setdefault(
                    L,
                    {
                        "letter": L,
                        "counts": counts,
                        "formula": ev["formula"],
                        "hill_formula": ev["hill_formula"],
                        "reactions": [],
                        "is_latent": bool(ev.get("is_latent", False)),
                    },
                )

                if not self._counts_equal(slot["counts"], counts):
                    contradiction = {
                        "kind": "contradiction",
                        "reason": "inconsistent_unknown_formula",
                        "letter": L,
                        "reaction": str(ev.get("reaction", "")),
                        "existing_counts": dict(slot["counts"]),
                        "new_counts": counts,
                    }
                    self.last_unknown_formula_hints = {}
                    self.last_multi_unknown_residuals = group_residuals
                    self.last_contradiction = contradiction
                    logger.debug("Partial-unknown contradiction: %s", contradiction)
                    return {str(L2): [] for L2 in working}, True

                slot["reactions"].append(str(ev["reaction"]))
                slot["is_latent"] = bool(slot.get("is_latent", False) or ev.get("is_latent", False))

            for L, payload in per_letter.items():
                kept = self._prune_letter_to_exact_counts(
                    L,
                    working=working,
                    candidate_formula=candidate_formula,
                    target_counts=payload["counts"],
                    unknown_token=unknown_token,
                )
                if not kept:
                    contradiction = {
                        "kind": "contradiction",
                        "reason": "empty_after_exact_formula_prune",
                        "letter": L,
                        "formula": payload["formula"],
                        "counts": dict(payload["counts"]),
                    }
                    self.last_unknown_formula_hints = {}
                    self.last_multi_unknown_residuals = group_residuals
                    self.last_contradiction = contradiction
                    logger.debug("Partial-unknown contradiction: %s", contradiction)
                    return {str(L2): [] for L2 in working}, True

                if len(kept) < len(working.get(L, [])):
                    working[L] = kept
                    changed = True

            self.last_unknown_formula_hints = {
                L: payload for L, payload in per_letter.items() if bool(payload.get("is_latent", False))
            }
            self.last_multi_unknown_residuals = group_residuals
            self.last_contradiction = None

        return working, False

    def infer_missing_species(
        self,
        problem: Any,
        assignment: Mapping[str, str],
    ) -> Dict[str, Any]:
        """
        Infer likely formulas for letters assigned to the unknown token.
        """
        unknown_token = str(getattr(problem, "unknown_token", self.unknown_token))
        working = {str(L): [str(assignment.get(L, unknown_token))] for L in problem.letters}
        _, contradiction = self.iterative_prune(
            problem,
            domains=working,
            assigned={str(k): str(v) for k, v in dict(assignment).items()},
            max_iters=3,
        )
        return {
            "contradiction": bool(contradiction),
            "contradiction_detail": None if self.last_contradiction is None else dict(self.last_contradiction),
            "per_letter": dict(self.last_unknown_formula_hints),
            "multi_unknown_groups": list(self.last_multi_unknown_residuals),
        }
