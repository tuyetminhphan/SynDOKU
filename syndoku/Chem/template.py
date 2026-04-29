from dataclasses import dataclass
from typing import Iterable, Tuple, List, Dict, Mapping, Union
from collections import defaultdict
from .reaction import Reaction, ReactionTerm


@dataclass(frozen=True)
class Template:
    """
    Reaction template wrapper.

    Stores the template ID, raw SMIRKS, parsed left-hand side, and parsed
    right-hand side.

    :param tid: Template identifier.
    :type tid: str
    :param smirks: Raw SMIRKS string.
    :type smirks: str
    :param lhs: Left-hand side of the SMIRKS.
    :type lhs: str
    :param rhs: Right-hand side of the SMIRKS.
    :type rhs: str

    **Example**

    .. code-block:: python

        >>> tmpl = Template.from_smirks("T1", "[C:1].[O:2]>>[C:1][O:2]")
        >>> tmpl.tid
        'T1'

        >>> tmpl.arity
        (2, 1)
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
        Count dot-separated molecular components on one SMIRKS side.

        :param side: One side of a SMIRKS string.
        :type side: str
        :return: Number of dot-separated components.
        :rtype: int

        **Example**

        .. code-block:: python

            >>> Template._count_side("[C:1].[O:2]")
            2
        """
        return sum(1 for mol in side.split(".") if mol.strip())

    @property
    def arity(self) -> Tuple[int, int]:
        """
        Return ``(n_reactants, n_products)`` for this template.

        Counts dot-separated components on each side of the SMIRKS.

        :return: Template arity.
        :rtype: Tuple[int, int]

        **Example**

        .. code-block:: python

            >>> tmpl = Template.from_smirks("T1", "[C:1].[O:2]>>[C:1][O:2]")
            >>> tmpl.arity
            (2, 1)
        """
        return self.n_reactants, self.n_products

    @property
    def n_reactants(self) -> int:
        """
        Number of reactant components on the template LHS.

        :return: Number of reactants.
        :rtype: int
        """
        return self._count_side(self.lhs)

    @property
    def n_products(self) -> int:
        """
        Number of product components on the template RHS.

        :return: Number of products.
        :rtype: int
        """
        return self._count_side(self.rhs)
