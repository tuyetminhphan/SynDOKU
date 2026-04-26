from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..Chem.utils import canonicalize_smiles
from ..Chem.formula import HillFormula
from ..Chem.formula_ops import element_counts

try:
    from rdkit import Chem
except Exception:  # pragma: no cover - RDKit is optional at import time
    Chem = None

logger = logging.getLogger("syndoku.partial_unknown_rebalancer")


class PartialUnknownRebalancer:
    """
    Infer candidate structures for a single unknown letter in a reaction by
    running SynKit's RBL engine against one or more rules.

    This version integrates the robust rule/output handling used in the
    PartialUnk v0.11 codebase:

    - Template objects are resolved to their ``.smirks`` field instead of using
      the dataclass ``repr``.
    - SynKit Standardize is used when available, but older signatures and
      fallback atom-map removal are tolerated.
    - The engine keeps *all* valid SynRBL candidates so the solver can branch
      over them rather than silently choosing the first one.
    """

    def __init__(
        self,
        *,
        unknown_token: str = "__UNKNOWN__",
        implicit_temp: bool = False,
        remove_aam: bool = True,
        allow_reverse_inference: bool = True,
    ) -> None:
        self.unknown_token = str(unknown_token)
        self.implicit_temp = bool(implicit_temp)
        self.remove_aam = bool(remove_aam)
        self.allow_reverse_inference = bool(allow_reverse_inference)
        self.last_contradiction: Optional[Dict[str, Any]] = None

    @staticmethod
    def _collapse_terms(terms: Iterable[Any]) -> Dict[str, int]:
        out: Dict[str, int] = Counter()
        for t in terms:
            out[str(t.letter)] += int(t.coeff)
        return dict(out)

    @staticmethod
    def _split_rsmi(rsmi: str) -> Tuple[str, str]:
        lhs, rhs = str(rsmi).split(">>", 1)
        return lhs, rhs

    @staticmethod
    def _split_side(side: str) -> List[str]:
        return [tok for tok in str(side).split(".") if tok]

    @classmethod
    def _side_counter(cls, side: str) -> Counter:
        """Return a molecule multiset for one reaction side.

        SynRBL/Standardize can emit equivalent molecules with different SMILES
        spellings, e.g. ``CCC=C`` versus ``C=CCC``.  The extraction logic must
        compare molecules, not raw strings, otherwise a valid rebalanced
        reaction can be discarded before the missing component is read.
        """
        return Counter(canonicalize_smiles(tok) for tok in cls._split_side(side))

    @staticmethod
    def _counter_contains(big: Counter, small: Counter) -> bool:
        for key, val in small.items():
            if int(big.get(key, 0)) < int(val):
                return False
        return True

    @staticmethod
    def _counter_subtract(big: Counter, small: Counter) -> Counter:
        out = Counter(big)
        for key, val in small.items():
            out[key] -= int(val)
            if out[key] <= 0:
                out.pop(key, None)
        return out

    @staticmethod
    def _counter_total(counter: Counter) -> int:
        return sum(int(v) for v in counter.values())

    @staticmethod
    def _counter_unique_singleton(counter: Counter) -> Optional[str]:
        if not counter or len(counter) != 1:
            return None
        key, val = next(iter(counter.items()))
        if int(val) != 1:
            return None
        return str(key)

    @staticmethod
    def _expand_components(structure: str, coeff: int) -> List[str]:
        c = int(coeff)
        if c <= 0:
            return []
        return [str(structure)] * c

    @staticmethod
    def _formula_signature(hill: Optional[HillFormula]) -> Optional[Tuple[Tuple[str, int], ...]]:
        if hill is None:
            return None
        try:
            counts = element_counts(hill)
            return tuple(sorted((str(k), int(v)) for k, v in counts.items() if int(v) != 0))
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Normalization helpers ported/adapted from PartialUnk v0.11
    # ------------------------------------------------------------------
    def _standardize_reaction(self, rsmi: str) -> str:
        try:
            from synkit.Chem.Reaction.standardize import Standardize

            std = Standardize()
            try:
                return str(std.fit(str(rsmi), remove_aam=bool(self.remove_aam), ignore_stereo=True))
            except TypeError:
                return str(std.fit(str(rsmi), remove_aam=bool(self.remove_aam)))
        except Exception:
            if self.remove_aam:
                return self._remove_atom_maps_from_reaction(str(rsmi))
            return str(rsmi)

    @staticmethod
    def _remove_atom_maps_from_smiles(smiles: str) -> str:
        if Chem is None:
            return str(smiles)
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return str(smiles)
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            pass
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

    @classmethod
    def _remove_atom_maps_from_reaction(cls, rsmi: str) -> str:
        text = str(rsmi)
        if ">>" not in text:
            return ".".join(cls._remove_atom_maps_from_smiles(x) for x in text.split(".") if x.strip())
        lhs, rhs = text.split(">>", 1)
        lhs2 = ".".join(cls._remove_atom_maps_from_smiles(x) for x in lhs.split(".") if x.strip())
        rhs2 = ".".join(cls._remove_atom_maps_from_smiles(x) for x in rhs.split(".") if x.strip())
        return f"{lhs2}>>{rhs2}"


    def rebalance(
        self,
        rsmi: str,
        rule: str,
        *,
        invert: bool = False,
    ) -> List[str]:
        from synkit.Chem.utils import reverse_reaction
        from synkit.Synthesis.Reactor.rbl_engine import RBLEngine

        work_rsmi = str(rsmi)
        work_rule = str(rule)
        if invert:
            work_rsmi = reverse_reaction(work_rsmi)
            work_rule = reverse_reaction(work_rule)

        engine = RBLEngine(
            early_stop=False,
            fast_paths_only=True,
            implicit_temp=bool(self.implicit_temp),
            explicit_h=False,
            embed_threshold=5000,
        ).process(work_rsmi, work_rule)

        raw = list(getattr(engine, "fused_rsmis", []) or [])
        if raw and isinstance(raw[0], (list, tuple, set)):
            raw_results = list(raw[0])
        else:
            raw_results = list(raw)

        if invert:
            raw_results = [reverse_reaction(str(r)) for r in raw_results]

        out: List[str] = []
        seen = set()
        for r in raw_results:
            rr = self._standardize_reaction(str(r))
            if rr not in seen:
                out.append(rr)
                seen.add(rr)
        return out

    def _extract_rules_for_reaction(
        self,
        rx: Any,
        *,
        rxn2temp_map: Optional[Mapping[Any, Any]],
        tpool: Optional[Mapping[str, str]],
    ) -> List[str]:
        """Return executable SMIRKS rules for ``rx``.

        ``rxn2temp`` may return template IDs, raw SMIRKS strings, or Template
        objects.  This method normalizes all of these to raw SMIRKS strings.
        """
        def as_rule(obj: Any) -> Optional[str]:
            if obj is None:
                return None
            if hasattr(obj, "smirks"):
                return str(getattr(obj, "smirks"))
            key = str(obj)
            if tpool and key in tpool:
                val = tpool[key]
                if hasattr(val, "smirks"):
                    return str(getattr(val, "smirks"))
                return str(val)
            if ">>" in key or key.count(">") == 2:
                return key
            return None

        rules: List[str] = []
        if rxn2temp_map is not None:
            raw = rxn2temp_map.get(rx)
            if raw is not None:
                seq: Sequence[Any]
                if isinstance(raw, (list, tuple, set)):
                    seq = list(raw)
                else:
                    seq = [raw]
                for item in seq:
                    rule = as_rule(item)
                    if rule:
                        rules.append(rule)

        if not rules and tpool:
            for value in tpool.values():
                rule = as_rule(value)
                if rule:
                    rules.append(rule)

        seen = set()
        out: List[str] = []
        for r in rules:
            if r not in seen:
                out.append(r)
                seen.add(r)
        return out

    # ------------------------------------------------------------------
    # Building and decoding incomplete reaction SMILES
    # ------------------------------------------------------------------
    def _letter_structure_if_concrete(
        self,
        letter: str,
        *,
        working: Mapping[str, Sequence[str]],
        assigned_full: Mapping[str, str],
        structure_hints: Optional[Mapping[str, str]] = None,
    ) -> Optional[str]:
        L = str(letter)
        if structure_hints and L in structure_hints:
            return str(structure_hints[L])

        if L in assigned_full:
            val = str(assigned_full[L])
            if val != self.unknown_token:
                return val
            return None

        vals = [str(v) for v in working.get(L, ())]
        if len(vals) == 1 and vals[0] != self.unknown_token:
            return vals[0]
        return None

    def _build_partial_rsmi(
        self,
        rx: Any,
        *,
        working: Mapping[str, Sequence[str]],
        assigned_full: Mapping[str, str],
        structure_hints: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        lhs = self._collapse_terms(rx.lhs)
        rhs = self._collapse_terms(rx.rhs)
        letters = sorted(set(lhs) | set(rhs))

        unresolved: List[str] = []
        known_struct: Dict[str, str] = {}
        for L in letters:
            s = self._letter_structure_if_concrete(
                L,
                working=working,
                assigned_full=assigned_full,
                structure_hints=structure_hints,
            )
            if s is None:
                unresolved.append(L)
            else:
                known_struct[L] = s

        if len(unresolved) != 1:
            return {"kind": "skip"}

        X = unresolved[0]
        lhs_unknown = X in lhs
        rhs_unknown = X in rhs
        if lhs_unknown == rhs_unknown:
            return {"kind": "skip"}

        # This list-comprehension intentionally raises KeyError if a supposedly
        # known letter is missing.  The checks below make this defensive in
        # normal execution, but the explicit structure makes debugging easier.
        if lhs_unknown and any(L in rhs and L not in known_struct for L in rhs):
            return {"kind": "skip"}
        if rhs_unknown and any(L in lhs and L not in known_struct for L in lhs):
            return {"kind": "skip"}
        if any(L != X and L not in known_struct for L in lhs):
            return {"kind": "skip"}
        if any(L != X and L not in known_struct for L in rhs):
            return {"kind": "skip"}

        lhs_side = [
            comp
            for L, coeff in lhs.items()
            if L != X
            for comp in self._expand_components(known_struct[L], int(coeff))
        ]
        rhs_side = [
            comp
            for L, coeff in rhs.items()
            if L != X
            for comp in self._expand_components(known_struct[L], int(coeff))
        ]

        partial_rsmi = f"{'.'.join(lhs_side)}>>{'.'.join(rhs_side)}"
        try:
            partial_rsmi_std = self._standardize_reaction(partial_rsmi)
        except Exception:
            partial_rsmi_std = partial_rsmi

        return {
            "kind": "single",
            "letter": X,
            "unknown_on_lhs": bool(lhs_unknown),
            "coeff": int(lhs.get(X, 0) or rhs.get(X, 0) or 0),
            "partial_rsmi": partial_rsmi_std,
            "lhs_known_counter": self._side_counter(self._split_rsmi(partial_rsmi_std)[0]),
            "rhs_known_counter": self._side_counter(self._split_rsmi(partial_rsmi_std)[1]),
            "reaction": str(rx),
        }

    def _extract_unknown_from_result(
        self,
        result_rsmi: str,
        *,
        lhs_known_counter: Counter,
        rhs_known_counter: Counter,
        unknown_on_lhs: bool,
        coeff: int,
    ) -> Optional[str]:
        lhs, rhs = self._split_rsmi(result_rsmi)
        lhs_counter = self._side_counter(lhs)
        rhs_counter = self._side_counter(rhs)

        if unknown_on_lhs:
            if not self._counter_contains(rhs_counter, rhs_known_counter):
                return None
            if self._counter_subtract(rhs_counter, rhs_known_counter):
                return None
            if not self._counter_contains(lhs_counter, lhs_known_counter):
                return None
            extra = self._counter_subtract(lhs_counter, lhs_known_counter)
        else:
            if not self._counter_contains(lhs_counter, lhs_known_counter):
                return None
            if self._counter_subtract(lhs_counter, lhs_known_counter):
                return None
            if not self._counter_contains(rhs_counter, rhs_known_counter):
                return None
            extra = self._counter_subtract(rhs_counter, rhs_known_counter)

        total = self._counter_total(extra)
        if int(coeff) <= 0 or total != int(coeff):
            return None

        if int(coeff) == 1:
            return self._counter_unique_singleton(extra)

        if len(extra) == 1:
            key, val = next(iter(extra.items()))
            if int(val) == int(coeff):
                return str(key)
        return None

    # ------------------------------------------------------------------
    # Inference API
    # ------------------------------------------------------------------
    def infer_single_unknown_structures(
        self,
        rx: Any,
        *,
        working: Mapping[str, Sequence[str]],
        assigned_full: Mapping[str, str],
        rxn2temp_map: Optional[Mapping[Any, Any]] = None,
        tpool: Optional[Mapping[str, str]] = None,
        structure_hints: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        prep = self._build_partial_rsmi(
            rx,
            working=working,
            assigned_full=assigned_full,
            structure_hints=structure_hints,
        )
        if prep.get("kind") != "single":
            return {"kind": "skip"}

        rules = self._extract_rules_for_reaction(
            rx,
            rxn2temp_map=rxn2temp_map,
            tpool=tpool,
        )
        if not rules:
            return {"kind": "skip"}

        X = str(prep["letter"])
        invert = bool(prep["unknown_on_lhs"])
        if invert and not self.allow_reverse_inference:
            return {"kind": "skip", "reason": "reverse_inference_disabled", "letter": X}
        coeff = int(prep["coeff"])
        rsmi = str(prep["partial_rsmi"])
        lhs_known_counter = Counter(prep["lhs_known_counter"])
        rhs_known_counter = Counter(prep["rhs_known_counter"])

        hits_by_structure: Dict[str, Dict[str, Any]] = {}
        for rule in rules:
            try:
                results = self.rebalance(rsmi, str(rule), invert=invert)
            except Exception as exc:
                logger.debug(
                    "RBL rebalance failed | reaction=%s | rule=%s | exc=%r",
                    prep.get("reaction"),
                    rule,
                    exc,
                )
                continue

            for rr in results:
                try:
                    rr_std = self._standardize_reaction(rr)
                except Exception:
                    rr_std = str(rr)
                inferred = self._extract_unknown_from_result(
                    rr_std,
                    lhs_known_counter=lhs_known_counter,
                    rhs_known_counter=rhs_known_counter,
                    unknown_on_lhs=invert,
                    coeff=coeff,
                )
                if inferred is None:
                    continue
                s_inferred = canonicalize_smiles(str(inferred))
                try:
                    hill = HillFormula.from_smiles(s_inferred, sum_comp=True)
                except Exception:
                    hill = None
                payload = hits_by_structure.setdefault(
                    s_inferred,
                    {
                        "letter": X,
                        "structure": s_inferred,
                        "rule": str(rule),
                        "reaction": str(prep.get("reaction", "")),
                        "partial_rsmi": rsmi,
                        "unknown_on_lhs": invert,
                        "rebalanced_rsmi": rr_std,
                        "hill_formula": hill,
                        "supporting_rules": [],
                        "supporting_reactions": [],
                    },
                )
                payload["supporting_rules"].append(str(rule))
                payload["supporting_reactions"].append(str(prep.get("reaction", "")))

        if not hits_by_structure:
            return {"kind": "skip"}

        candidates = [hits_by_structure[k] for k in sorted(hits_by_structure)]
        common_formula_sig = None
        if candidates:
            common_formula_sig = self._formula_signature(candidates[0].get("hill_formula"))
            for cand in candidates[1:]:
                if self._formula_signature(cand.get("hill_formula")) != common_formula_sig:
                    common_formula_sig = None
                    break

        out: Dict[str, Any] = {
            "kind": "candidates",
            "letter": X,
            "structures": sorted(hits_by_structure),
            "candidates": candidates,
            "reaction": str(prep.get("reaction", "")),
        }
        if len(candidates) == 1:
            out["structure"] = str(candidates[0]["structure"])
            out["hill_formula"] = candidates[0].get("hill_formula")
        elif common_formula_sig is not None:
            out["common_hill_formula"] = candidates[0].get("hill_formula")
        return out

    def infer_all_single_unknown_structures(
        self,
        problem: Any,
        *,
        working: Mapping[str, Sequence[str]],
        assigned_full: Mapping[str, str],
        rxn2temp_map: Optional[Mapping[Any, Any]] = None,
        structure_hints: Optional[Mapping[str, str]] = None,
    ) -> Tuple[Dict[str, Dict[str, Any]], Optional[Dict[str, Any]]]:
        hints: Dict[str, Dict[str, Any]] = {}
        self.last_contradiction = None

        tpool = getattr(problem, "tpool", None)
        for rx in getattr(problem, "reactions", ()):
            out = self.infer_single_unknown_structures(
                rx,
                working=working,
                assigned_full=assigned_full,
                rxn2temp_map=rxn2temp_map,
                tpool=tpool,
                structure_hints=structure_hints,
            )
            kind = str(out.get("kind", "skip"))
            if kind == "skip":
                continue

            L = str(out["letter"])
            new_cands = {str(c["structure"]): dict(c) for c in list(out.get("candidates", []))}
            if not new_cands:
                continue

            if L not in hints:
                hints[L] = {
                    "letter": L,
                    "candidates": [new_cands[k] for k in sorted(new_cands)],
                    "structures": sorted(new_cands),
                    "supporting_reactions": [str(out.get("reaction", ""))],
                }
            else:
                old_cands = {str(c["structure"]): dict(c) for c in list(hints[L].get("candidates", []))}
                common = sorted(set(old_cands) & set(new_cands))
                if not common:
                    contradiction = {
                        "kind": "contradiction",
                        "reason": "inconsistent_rebalanced_unknown_structure",
                        "letter": L,
                        "structures_existing": sorted(old_cands),
                        "structures_new": sorted(new_cands),
                    }
                    self.last_contradiction = contradiction
                    return {}, contradiction
                merged = [old_cands[s] for s in common]
                hints[L]["candidates"] = merged
                hints[L]["structures"] = common
                hints[L].setdefault("supporting_reactions", []).append(str(out.get("reaction", "")))

            if len(hints[L]["structures"]) == 1:
                only = hints[L]["candidates"][0]
                hints[L]["structure"] = str(only["structure"])
                hints[L]["hill_formula"] = only.get("hill_formula")
            else:
                hints[L].pop("structure", None)
                common_formula_sig = None
                cands = list(hints[L].get("candidates", []))
                if cands:
                    common_formula_sig = self._formula_signature(cands[0].get("hill_formula"))
                    for cand in cands[1:]:
                        if self._formula_signature(cand.get("hill_formula")) != common_formula_sig:
                            common_formula_sig = None
                            break
                if common_formula_sig is not None and cands:
                    hints[L]["common_hill_formula"] = cands[0].get("hill_formula")
                else:
                    hints[L].pop("common_hill_formula", None)

        return hints, None
