from dataclasses import dataclass
from typing import Iterable, Tuple, List, Dict
from collections import defaultdict
from .reaction import Reaction


@dataclass(frozen=True)
class ReactionTerm:
    """
    Stoichiometric term: coefficient x letter (e.g., '2A').

    :param coeff: Positive integer coefficient.
    :type coeff: int
    :param letter: Single uppercase species label, e.g., 'A'.
    :type letter: str
    """

    coeff: int
    letter: str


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
) -> Dict[Reaction, List[str]]:
    """
    Map each Reaction to the list of template IDs whose arity matches.

    :param reactions: List of Reaction objects.
    :param tpool: Mapping from template ID -> SMIRKS string.
    :return: Mapping from Reaction -> list of applicable template IDs.
    """
    # Build an index from (n_lhs, n_rhs) -> [template_ids]
    arity_index: Dict[Tuple[int, int], List[str]] = defaultdict(list)
    for tid, smirks in tpool.items():
        tmpl = Template.from_smirks(tid, smirks)
        arity_index[tmpl.arity].append(tmpl)

    mapping: Dict[Reaction, List[str]] = {}
    for rxn in reactions:
        mapping[rxn] = arity_index.get(rxn.arity, [])

    return mapping
