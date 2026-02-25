from dataclasses import dataclass
from typing import Iterable, Tuple, List, Dict
from collections import defaultdict
from .reaction import Reaction, ReactionTerm


@dataclass(frozen=True)
class Template:
    """
    Reaction template wrapper.

    Stores:
      - template ID
      - raw SMIRKS
      - parsed LHS and RHS strings
      - provides arity and convenience properties
    """

    tid: str
    smirks: str
    lhs: str
    rhs: str

    @classmethod
    def from_smirks(cls, tid: str, smirks: str) -> "Template":
        """
        Construct a Template from a SMIRKS string.

        Supports both:
          - 'reactants>>products'
          - 'reactants>agents>products'
        """
        if ">>" in smirks:
            lhs, rhs = smirks.split(">>")
        else:
            parts = smirks.split(">")
            if len(parts) == 3:
                lhs, _, rhs = parts
            else:
                raise ValueError(f"Cannot parse SMIRKS: {smirks!r}")
        return cls(tid=tid, smirks=smirks, lhs=lhs.strip(), rhs=rhs.strip())

    @staticmethod
    def _count_side(side: str) -> int:
        """
        Count number of dot-separated components on a SMIRKS side.

        Example:
          '[C:1]#[C:2].[H:3][H:4]' -> 2
        """
        return sum(1 for mol in side.split(".") if mol.strip())

    @property
    def arity(self) -> Tuple[int, int]:
        """
        (n_reactants, n_products) based on dot-separated components.

        :return: (n_lhs, n_rhs)
        :rtype: Tuple[int, int]
        """
        return self._count_side(self.lhs), self._count_side(self.rhs)

    @property
    def n_reactants(self) -> int:
        """Number of reactant components (dot-separated) on LHS."""
        return self._count_side(self.lhs)

    @property
    def n_products(self) -> int:
        """Number of product components (dot-separated) on RHS."""
        return self._count_side(self.rhs)


def rxn2temp(
    reactions: Iterable[Reaction],
    tpool: Dict[str, str],
    *,
    relaxed: bool = True
) -> Dict[Reaction, List[str]]:
    """
    Map each Reaction to applicable template IDs using either:

    - strict arity match (relaxed=False):
        arity(τ) == arity(r)
      where arity is counted by dot-separated components on both sides.

    - relaxed arity compatibility (relaxed=True):
        n_L(τ) >= n_L(r)  and  n_R(τ) == n_R(r)
      where:
        * n_L(τ), n_R(τ): dot-separated components in template SMIRKS
        * n_L(r), n_R(r): expanded stoichiometric molecule-terms in reaction
    """
    # Parse templates once
    templates = [Template.from_smirks(tid, smirks) for tid, smirks in tpool.items()]

    if not relaxed:
        # ----- Old / strict method -----
        # Index: (n_L(τ), n_R(τ)) -> [Template]
        arity_index: Dict[Tuple[int, int], List[Template]] = defaultdict(list)
        for tmpl in templates:
            arity_index[tmpl.arity].append(tmpl)

        mapping: Dict[Reaction, List[str]] = {}
        for rxn in reactions:
            mapping[rxn] = arity_index.get(rxn.arity, [])

        return mapping

    # ----- Relaxed method -----
    # Index by RHS arity since n_R must match exactly
    rhs_index: Dict[int, List[Template]] = defaultdict(list)
    for tmpl in templates:
        rhs_index[tmpl.n_products].append(tmpl)

    mapping: Dict[Reaction, List[str]] = {}
    for rxn in reactions:
        n_l, n_r = rxn.arity
        candidates = rhs_index.get(n_r, [])
        mapping[rxn] = [t for t in candidates if t.n_reactants >= n_l]

    return mapping
