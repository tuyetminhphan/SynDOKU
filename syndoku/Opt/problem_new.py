from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Iterable, Optional, Any

from ..Chem.formula import HillFormula
from ..Chem.reaction import Reaction, ReactionNetwork
from ..Chem.pool import FormulaPool, StructurePool

from syndoku.Topo.hasse import MassRelationGraph, MassPoset


@dataclass
class Problem:
    """
    Assignment instance: letters, pool, reactions, mass_poset.
    """

    letters: Tuple[str, ...]
    reactions: Tuple[Reaction, ...]
    fpool: Dict[str, HillFormula]
    spool: Dict[str, str]
    tpool: Dict[str, str]

    # NEW: mass poset
    mass_poset: Optional[MassPoset] = None

    @staticmethod
    def parse(
        reactions: Iterable[str],
        letters: Optional[Iterable[str]] = None,
        spool: Optional[Iterable[str]] = None,
        fpool: Optional[Iterable[str]] = None,
        tpool: Optional[Dict[str, str]] = None,
        *,
        build_mass_poset: bool = True,
    ) -> "Problem":
        rxns = ReactionNetwork.from_str(reactions)
        referenced = rxns.species

        if letters is None:
            inferred_letters = tuple(sorted(referenced))
        else:
            provided_seq = tuple(letters)
            if len(set(provided_seq)) != len(provided_seq):
                raise ValueError("`letters` contains duplicate characters.")
            missing = referenced - set(provided_seq)
            if missing:
                raise ValueError(
                    "Reactions reference unknown letters not present in `letters`: "
                    + ", ".join(sorted(missing))
                )
            keep = set(referenced) & set(provided_seq)
            inferred_letters = tuple(sorted(keep))
            if not inferred_letters:
                raise ValueError("No provided letters are referenced by the reactions.")

        if spool:
            spool_map = StructurePool.s2h(list(spool), strict=True)
            fpool_map = spool_map.to_fpool(key="smiles")
        else:
            spool_map = {}
            if fpool is None:
                raise ValueError("Provide `spool` or `fpool`.")
            fpool_map = FormulaPool.parse(list(fpool))

        mass_poset: Optional[MassPoset] = None
        if build_mass_poset:
            # Build from reaction structure (not caching patterns; just building relations)
            rel = MassRelationGraph.from_reactions(rxns)
            mass_poset = rel.to_hasse()

        return Problem(
            letters=inferred_letters,
            reactions=rxns,
            fpool=fpool_map,
            spool=spool_map,
            tpool=tpool or {},
            mass_poset=mass_poset,
        )

    def domain(self) -> "Domain":
        from .domain import Domain

        return Domain.from_problem(self)

    def domain_from_mapping(self, mapping: Dict[str, Tuple[str, ...]]) -> "Domain":
        from .domain import Domain

        return Domain.from_mapping(mapping)

    def letter_frequencies(self, weight_by_coeff: bool = True) -> Dict[str, int]:
        S = self.reactions.stoichiometric_matrix()
        if len(S) != len(self.letters):
            raise ValueError(
                "Stoichiometric matrix row count does not match number of letters."
            )

        freqs: Dict[str, int] = {}
        for i, L in enumerate(self.letters):
            row = S[i]
            if weight_by_coeff:
                total = 0
                for x in row:
                    total += abs(int(x))
            else:
                total = 0
                for x in row:
                    if int(x) != 0:
                        total += 1
            freqs[L] = total
        return freqs
