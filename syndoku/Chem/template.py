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


def rxn2temp(
    reactions: Iterable[Union[Reaction, str]],
    tpool: Mapping[str, str],
    *,
    relaxed: bool = True,
) -> Dict[str, List[Template]]:
    """
    Map each reaction string to applicable Template objects.

    The returned dictionary uses ``Reaction.rxn_str`` as the key and returns
    full :class:`Template` objects as values.

    Matching can be done in two modes:

    - strict arity match, when ``relaxed=False``:

      ``arity(template) == arity(reaction)``

    - relaxed arity compatibility, when ``relaxed=True``:

      ``n_L(template) >= n_L(reaction)`` and ``n_R(template) == n_R(reaction)``

    Here, template arity is counted using dot-separated SMIRKS components,
    while reaction arity is counted using expanded stoichiometric coefficients.

    :param reactions: Reactions to match.
    :type reactions: Iterable[Reaction]
    :param tpool: Mapping from template ID to SMIRKS string.
    :type tpool: Mapping[str, str]
    :param relaxed: Whether to use relaxed arity compatibility.
    :type relaxed: bool
    :return: Mapping from reaction string to matching Template objects.
    :rtype: Dict[str, List[Template]]

    **Example**

    .. code-block:: python

        >>> rxns = [Reaction.parse("2A>>B")]
        >>> tpool = {
        ...     "T1": "[C:1].[C:2]>>[C:1][C:2]",
        ...     "T2": "[C:1]>>[C:1]",
        ... }
        >>> matches = rxn2temp(rxns, tpool, relaxed=True)
        >>> [tmpl.tid for tmpl in matches["2A>>B"]]
        ['T1']
    """
    rxn_objs = [
        Reaction.parse(rxn) if isinstance(rxn, str) else rxn
        for rxn in reactions
    ]

    templates = [
        Template.from_smirks(tid, smirks)
        for tid, smirks in tpool.items()
    ]

    if not relaxed:
        arity_index: Dict[Tuple[int, int], List[Template]] = defaultdict(list)

        for tmpl in templates:
            arity_index[tmpl.arity].append(tmpl)

        return {
            rxn.rxn_str: list(arity_index.get(rxn.arity, []))
            for rxn in rxn_objs
        }

    rhs_index: Dict[int, List[Template]] = defaultdict(list)

    for tmpl in templates:
        rhs_index[tmpl.n_products].append(tmpl)

    mapping: Dict[str, List[Template]] = {}

    for rxn in rxn_objs:
        n_l, n_r = rxn.arity
        candidates = rhs_index.get(n_r, [])

        mapping[rxn.rxn_str] = [
            tmpl
            for tmpl in candidates
            if tmpl.n_reactants >= n_l
        ]

    return mapping