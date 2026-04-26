from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..Chem.formula import HillFormula
from ..Chem.formula_ops import element_counts
from .partial_unknown_rebalancer import PartialUnknownRebalancer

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

    Structure policy
    ----------------
    - Optional SynKit RBL rebalancing can infer a concrete structure for a
      single unresolved letter in a reaction.
    - Inferred structures are converted to formulas and fed back into the
      residual-formula pruning loop.
    """

    def __init__(
        self,
        *,
        unknown_token: str = "__UNKNOWN__",
        use_rbl_structure_inference: bool = True,
        rbl_implicit_temp: bool = False,
        allow_reuse: bool = True,
        allow_reverse_inference: bool = True,
    ) -> None:
        self.unknown_token = str(unknown_token)
        self.use_rbl_structure_inference = bool(use_rbl_structure_inference)
        self.rbl_implicit_temp = bool(rbl_implicit_temp)
        self.allow_reuse = bool(allow_reuse)
        self.allow_reverse_inference = bool(allow_reverse_inference)

        self.last_unknown_formula_hints: Dict[str, Dict[str, Any]] = {}
        self.last_unknown_structure_hints: Dict[str, Dict[str, Any]] = {}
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

    @staticmethod
    def _counts_signature(counts: Mapping[str, int]) -> Tuple[Tuple[str, int], ...]:
        return tuple(sorted((str(k), int(v)) for k, v in counts.items() if int(v) != 0))

    @staticmethod
    def _sorted_payload_dict(mapping: Mapping[str, Any]) -> Dict[str, Any]:
        return {str(k): mapping[k] for k in sorted(mapping)}

    @staticmethod
    def _used_assigned_pool_values(
        assigned_full: Mapping[str, str],
        candidate_formula: Mapping[str, Any],
        *,
        exclude_letter: Optional[str] = None,
        unknown_token: str,
    ) -> Set[str]:
        out: Set[str] = set()
        for L, v in assigned_full.items():
            sL = str(L)
            sv = str(v)
            if exclude_letter is not None and sL == str(exclude_letter):
                continue
            if sv == str(unknown_token):
                continue
            if sv in candidate_formula:
                out.add(sv)
        return out

    @staticmethod
    def _explicit_latent_letters(
        *,
        working: Mapping[str, Sequence[str]],
        assigned_full: Mapping[str, str],
        unknown_token: str,
    ) -> Set[str]:
        """
        Return letters that are explicitly assigned to the unknown token.

        This is intentionally stricter than "currently unresolved". During
        normal search, an unassigned pool letter may temporarily be the only
        missing species in a reaction, but it should still be allowed to take a
        molecule from the pool later. SynRBL latent-species inference should
        therefore run only for letters that the search has explicitly assigned
        to the unknown token, or whose branch-local domain has already been
        collapsed to the unknown token.
        """
        unk = str(unknown_token)
        latent: Set[str] = {str(L) for L, v in assigned_full.items() if str(v) == unk}
        for L, vals in working.items():
            vals_s = [str(v) for v in vals]
            if vals_s and all(v == unk for v in vals_s):
                latent.add(str(L))
        return latent

    @classmethod
    def _letter_formula_if_concrete(
        cls,
        letter: str,
        *,
        working: Mapping[str, Sequence[str]],
        assigned_full: Mapping[str, str],
        candidate_formula: Mapping[str, Any],
        unknown_token: str,
        formula_hints: Optional[Mapping[str, Dict[str, int]]] = None,
        structure_hints: Optional[Mapping[str, str]] = None,
    ) -> Optional[Dict[str, int]]:
        L = str(letter)
        if formula_hints and L in formula_hints:
            return {str(k): int(v) for k, v in dict(formula_hints[L]).items() if int(v) != 0}

        if structure_hints and L in structure_hints:
            try:
                return element_counts(HillFormula.from_smiles(str(structure_hints[L]), sum_comp=True))
            except Exception:
                return None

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
        formula_hints: Optional[Mapping[str, Dict[str, int]]] = None,
        structure_hints: Optional[Mapping[str, str]] = None,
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
                formula_hints=formula_hints,
                structure_hints=structure_hints,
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
                "source": "exact_residual_formula",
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
            "source": "exact_group_residual_formula",
        }

    def _merge_formula_hint(
        self,
        letter: str,
        payload: Dict[str, Any],
        *,
        per_letter: Dict[str, Dict[str, Any]],
        group_residuals: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        L = str(letter)
        counts = {str(k): int(v) for k, v in dict(payload["counts"]).items() if int(v) != 0}
        slot = per_letter.setdefault(
            L,
            {
                "letter": L,
                "counts": counts,
                "formula": payload["formula"],
                "hill_formula": payload["hill_formula"],
                "reactions": [],
                "is_latent": bool(payload.get("is_latent", False)),
                "source": str(payload.get("source", "exact_residual_formula")),
            },
        )

        if not self._counts_equal(slot["counts"], counts):
            contradiction = {
                "kind": "contradiction",
                "reason": "inconsistent_unknown_formula",
                "letter": L,
                "existing_counts": dict(slot["counts"]),
                "new_counts": counts,
            }
            self.last_unknown_formula_hints = {}
            self.last_unknown_structure_hints = {}
            self.last_multi_unknown_residuals = list(group_residuals)
            self.last_contradiction = contradiction
            logger.debug("Partial-unknown contradiction: %s", contradiction)
            return contradiction

        slot["reactions"].append(str(payload.get("reaction", "")))
        slot["is_latent"] = bool(slot.get("is_latent", False) or payload.get("is_latent", False))
        return None

    def iterative_prune(
        self,
        problem: Any,
        *,
        domains: Dict[str, List[str]],
        assigned: Optional[Mapping[str, str]] = None,
        max_iters: int = 3,
        rxn2temp_map: Optional[Mapping[Any, Any]] = None,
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
        self.last_unknown_structure_hints = {}
        self.last_multi_unknown_residuals = []
        self.last_contradiction = None

        structure_hints: Dict[str, Dict[str, Any]] = {}
        formula_hints_counts: Dict[str, Dict[str, int]] = {}
        explicit_latent_letters = self._explicit_latent_letters(
            working=working,
            assigned_full=assigned_full,
            unknown_token=unknown_token,
        )

        changed = True
        it = 0
        while changed and it < int(max_iters):
            changed = False
            it += 1

            per_letter: Dict[str, Dict[str, Any]] = dict(self.last_unknown_formula_hints)
            group_residuals: List[Dict[str, Any]] = []

            # 1) exact residual formulas
            for rx in problem.reactions:
                ev = self._single_letter_residual(
                    rx,
                    working=working,
                    assigned_full=assigned_full,
                    candidate_formula=candidate_formula,
                    unknown_token=unknown_token,
                    formula_hints=formula_hints_counts,
                    structure_hints={L: str(v["structure"]) for L, v in structure_hints.items()},
                )
                kind = str(ev.get("kind", "skip"))

                if kind == "contradiction":
                    self.last_unknown_formula_hints = {}
                    self.last_unknown_structure_hints = dict(structure_hints)
                    self.last_multi_unknown_residuals = group_residuals
                    self.last_contradiction = dict(ev)
                    logger.debug("Partial-unknown contradiction: %s", ev)
                    return {str(L): [] for L in working}, True

                if kind == "group":
                    group_residuals.append(ev)
                    continue

                if kind != "single":
                    continue

                contradiction = self._merge_formula_hint(
                    str(ev["letter"]),
                    ev,
                    per_letter=per_letter,
                    group_residuals=group_residuals,
                )
                if contradiction is not None:
                    return {str(L): [] for L in working}, True

            # 2) optional structure inference by reaction rebalancing
            if self.use_rbl_structure_inference and getattr(problem, "tpool", None):
                rebalancer = PartialUnknownRebalancer(
                    unknown_token=unknown_token,
                    implicit_temp=self.rbl_implicit_temp,
                    remove_aam=True,
                    allow_reverse_inference=self.allow_reverse_inference,
                )
                new_structs, contradiction = rebalancer.infer_all_single_unknown_structures(
                    problem,
                    working=working,
                    assigned_full=assigned_full,
                    rxn2temp_map=rxn2temp_map,
                    structure_hints={L: str(v["structure"]) for L, v in structure_hints.items() if v.get("structure") is not None},
                )
                if contradiction is not None:
                    self.last_unknown_formula_hints = {}
                    self.last_unknown_structure_hints = dict(structure_hints)
                    self.last_multi_unknown_residuals = group_residuals
                    self.last_contradiction = dict(contradiction)
                    logger.debug("Partial-unknown contradiction: %s", contradiction)
                    return {str(L): [] for L in working}, True

                for L, payload in new_structs.items():
                    L = str(L)

                    # Critical: do not treat an ordinary unassigned pool letter
                    # as a latent missing species. Example: in G + D >> H, H
                    # may be unassigned while D and G are known. RBL can infer
                    # H as a pool molecule, but that should only prune H's
                    # formula/domain; it must not be rejected as an inferred
                    # pool-member under allow_reuse=False. Only letters
                    # explicitly assigned to the unknown token are eligible for
                    # RBL latent-structure inference here.
                    if L not in explicit_latent_letters:
                        continue

                    candidates = [dict(c) for c in list(payload.get("candidates", []))]
                    if not candidates:
                        continue

                    if not self.allow_reuse:
                        used_elsewhere = self._used_assigned_pool_values(
                            assigned_full,
                            candidate_formula,
                            exclude_letter=L,
                            unknown_token=unknown_token,
                        )
                        candidates = [
                            cand for cand in candidates
                            if not (
                                str(cand.get("structure")) in candidate_formula
                                or str(cand.get("structure")) in used_elsewhere
                            )
                        ]
                        if not candidates:
                            contradiction = {
                                "kind": "contradiction",
                                "reason": "no_rbl_candidates_after_reuse_filter",
                                "letter": L,
                                "used_elsewhere": sorted(used_elsewhere),
                            }
                            self.last_unknown_formula_hints = {}
                            self.last_unknown_structure_hints = dict(structure_hints)
                            self.last_multi_unknown_residuals = group_residuals
                            self.last_contradiction = contradiction
                            logger.debug("Partial-unknown contradiction: %s", contradiction)
                            return {str(L2): [] for L2 in working}, True

                    uniq_structs = sorted({str(c.get("structure")) for c in candidates if c.get("structure") is not None})
                    formula_groups: Dict[Tuple[Tuple[str, int], ...], Tuple[HillFormula, Dict[str, int]]] = {}
                    for cand in candidates:
                        structure = str(cand.get("structure"))
                        hill = cand.get("hill_formula")
                        if hill is None:
                            try:
                                hill = HillFormula.from_smiles(structure, sum_comp=True)
                            except Exception:
                                hill = None
                        if hill is None:
                            continue
                        counts = {str(k): int(v) for k, v in element_counts(hill).items() if int(v) != 0}
                        formula_groups[self._counts_signature(counts)] = (hill, counts)

                    structure_hints[L] = {
                        "letter": L,
                        "structures": uniq_structs,
                        "structure": uniq_structs[0] if len(uniq_structs) == 1 else None,
                        "supporting_reactions": list(dict.fromkeys(str(x) for x in payload.get("supporting_reactions", []))),
                        "candidates": [dict(c) for c in candidates],
                        "is_latent": True,
                        "source": "rbl_rebalance",
                    }
                    if len(uniq_structs) == 1 and candidates:
                        structure_hints[L]["rule"] = str(candidates[0].get("rule", ""))
                        structure_hints[L]["rebalanced_rsmi"] = str(candidates[0].get("rebalanced_rsmi", ""))

                    if len(formula_groups) == 1:
                        hill, counts = next(iter(formula_groups.values()))
                        formula_payload = {
                            "letter": L,
                            "counts": counts,
                            "formula": self._repr_formula(hill),
                            "hill_formula": hill,
                            "reaction": "; ".join(structure_hints[L].get("supporting_reactions", [])),
                            "is_latent": True,
                            "source": "rbl_rebalance",
                        }
                        contradiction = self._merge_formula_hint(
                            L,
                            formula_payload,
                            per_letter=per_letter,
                            group_residuals=group_residuals,
                        )
                        if contradiction is not None:
                            return {str(L2): [] for L2 in working}, True

            # refresh counts cache from accumulated hints
            formula_hints_counts = {
                str(L): {str(k): int(v) for k, v in dict(payload["counts"]).items() if int(v) != 0}
                for L, payload in per_letter.items()
            }

            # 3) prune domains to exact formula when we know the latent formula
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
                    self.last_unknown_structure_hints = dict(structure_hints)
                    self.last_multi_unknown_residuals = group_residuals
                    self.last_contradiction = contradiction
                    logger.debug("Partial-unknown contradiction: %s", contradiction)
                    return {str(L2): [] for L2 in working}, True

                if len(kept) < len(working.get(L, [])):
                    working[L] = kept
                    changed = True

            old_formula = self.last_unknown_formula_hints
            old_struct = self.last_unknown_structure_hints
            self.last_unknown_formula_hints = self._sorted_payload_dict({
                L: payload for L, payload in per_letter.items() if bool(payload.get("is_latent", False))
            })
            self.last_unknown_structure_hints = self._sorted_payload_dict({
                L: payload for L, payload in structure_hints.items() if bool(payload.get("is_latent", False))
            })
            self.last_multi_unknown_residuals = group_residuals
            self.last_contradiction = None

            if self.last_unknown_formula_hints != old_formula or self.last_unknown_structure_hints != old_struct:
                changed = True

        return working, False

    def infer_missing_species(
        self,
        problem: Any,
        assignment: Mapping[str, str],
        *,
        domains: Optional[Mapping[str, Sequence[str]]] = None,
        rxn2temp_map: Optional[Mapping[Any, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Infer likely formulas and structures for letters assigned to the unknown token.

        In addition to the iterative partial-unknown pruning pass, this method
        performs one direct RBL structure-suggestion pass on the final
        representative assignment so structure hints are still surfaced even if
        the pruning loop converged mainly through formula residuals.
        """
        unknown_token = str(getattr(problem, "unknown_token", self.unknown_token))
        if domains is None:
            working = {str(L): [str(assignment.get(L, unknown_token))] for L in problem.letters}
        else:
            working = {str(k): [str(v) for v in vals] for k, vals in domains.items()}
            for L in problem.letters:
                if str(L) not in working:
                    working[str(L)] = [str(assignment.get(L, unknown_token))]

        assigned_full = {str(k): str(v) for k, v in dict(assignment).items()}
        _, contradiction = self.iterative_prune(
            problem,
            domains=working,
            assigned=assigned_full,
            max_iters=3,
            rxn2temp_map=rxn2temp_map,
        )

        direct_structure_hints: Dict[str, Dict[str, Any]] = {}
        if self.use_rbl_structure_inference and getattr(problem, "tpool", None):
            try:
                rebalancer = PartialUnknownRebalancer(
                    unknown_token=unknown_token,
                    implicit_temp=self.rbl_implicit_temp,
                    remove_aam=True,
                    allow_reverse_inference=self.allow_reverse_inference,
                )
                seed_structs = {
                    str(L): str(payload["structure"])
                    for L, payload in dict(self.last_unknown_structure_hints).items()
                    if payload.get("structure") is not None
                }
                new_structs, _ = rebalancer.infer_all_single_unknown_structures(
                    problem,
                    working=working,
                    assigned_full=assigned_full,
                    rxn2temp_map=rxn2temp_map,
                    structure_hints=seed_structs,
                )
                for L, payload in dict(new_structs).items():
                    sL = str(L)
                    candidates = [dict(c) for c in list(payload.get("candidates", []))]
                    if not candidates:
                        continue
                    if not self.allow_reuse:
                        used_elsewhere = self._used_assigned_pool_values(
                            assigned_full,
                            getattr(problem, "fpool", {}),
                            exclude_letter=sL,
                            unknown_token=unknown_token,
                        )
                        candidates = [
                            cand for cand in candidates
                            if not (
                                str(cand.get("structure")) in getattr(problem, "fpool", {})
                                or str(cand.get("structure")) in used_elsewhere
                            )
                        ]
                        if not candidates:
                            continue
                    structures = sorted({str(c.get("structure")) for c in candidates if c.get("structure") is not None})
                    if not structures:
                        continue
                    merged = dict(self.last_unknown_structure_hints.get(sL, {}))
                    merged.update({
                        "letter": sL,
                        "structures": structures,
                        "structure": structures[0] if len(structures) == 1 else merged.get("structure"),
                        "candidates": candidates,
                        "supporting_reactions": list(dict.fromkeys(
                            [str(x) for x in merged.get("supporting_reactions", [])] +
                            [str(x) for x in payload.get("supporting_reactions", [])]
                        )),
                        "is_latent": True,
                        "source": "rbl_rebalance",
                    })
                    if len(structures) == 1:
                        only = candidates[0]
                        if only.get("rule") is not None:
                            merged["rule"] = str(only.get("rule"))
                        if only.get("rebalanced_rsmi") is not None:
                            merged["rebalanced_rsmi"] = str(only.get("rebalanced_rsmi"))
                        if only.get("hill_formula") is not None:
                            merged["hill_formula"] = only.get("hill_formula")
                    direct_structure_hints[sL] = merged
            except Exception:
                direct_structure_hints = {}

        merged_structure_hints: Dict[str, Dict[str, Any]] = {}
        for L in sorted(set(self.last_unknown_structure_hints) | set(direct_structure_hints)):
            base = dict(self.last_unknown_structure_hints.get(L, {}))
            extra = dict(direct_structure_hints.get(L, {}))
            structures = sorted(set(str(x) for x in base.get("structures", []) + extra.get("structures", []) if x is not None))
            out = dict(base)
            out.update(extra)
            if structures:
                out["structures"] = structures
                if len(structures) == 1:
                    out["structure"] = structures[0]
            merged_structure_hints[str(L)] = out

        per_letter: Dict[str, Dict[str, Any]] = {}
        all_letters = sorted(set(self.last_unknown_formula_hints) | set(merged_structure_hints))
        for L in all_letters:
            merged: Dict[str, Any] = {"letter": str(L), "is_latent": True}
            fp = self.last_unknown_formula_hints.get(L)
            if fp is not None:
                merged["counts"] = {str(k): int(v) for k, v in dict(fp.get("counts", {})).items() if int(v) != 0}
                if fp.get("hill_formula") is not None:
                    merged["hill_formula"] = fp.get("hill_formula")
                merged["reactions"] = list(dict.fromkeys(str(x) for x in fp.get("reactions", [])))
                merged["source"] = str(fp.get("source", "exact_residual_formula"))
            sp = merged_structure_hints.get(L)
            if sp is not None:
                if sp.get("structure") is not None:
                    merged["structure"] = str(sp.get("structure"))
                structures = [str(x) for x in sp.get("structures", [])]
                if structures:
                    merged["structures"] = sorted(structures)
                if sp.get("hill_formula") is not None and merged.get("hill_formula") is None:
                    merged["hill_formula"] = sp.get("hill_formula")
                if sp.get("supporting_reactions"):
                    merged.setdefault("reactions", [])
                    merged["reactions"] = list(dict.fromkeys(list(merged["reactions"]) + [str(x) for x in sp.get("supporting_reactions", [])]))
                if sp.get("rule") is not None:
                    merged["rule"] = str(sp.get("rule"))
                if sp.get("rebalanced_rsmi") is not None:
                    merged["rebalanced_rsmi"] = str(sp.get("rebalanced_rsmi"))
                merged["source"] = "rbl_rebalance" if merged.get("structures") else merged.get("source", "exact_residual_formula")
            per_letter[str(L)] = merged

        return {
            "contradiction": bool(contradiction),
            "contradiction_detail": None if self.last_contradiction is None else dict(self.last_contradiction),
            "per_letter": self._sorted_payload_dict(per_letter),
            "multi_unknown_groups": list(self.last_multi_unknown_residuals),
        }
