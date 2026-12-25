"""Reaction-template representations and matching."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping as MappingABC
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple, Union

import networkx as nx
from synkit.IO import its_to_rsmi

TemplateRecord = Mapping[str, Any]
TemplateLike = Union[str, nx.Graph, "Template", TemplateRecord]


@dataclass(frozen=True)
class Template:
    """
    Reaction template wrapper.

    A Template can store both:

    - ``rule``: string rule / SMIRKS / reaction-SMILES-like rule
    - ``rc``: optional NetworkX reaction-center / ITS graph

    When passing a template to SynReactor, use :attr:`template`:

    - if ``rc`` is not ``None``, return ``rc``
    - otherwise return ``rule``

    Arity matching needs a string rule. Use :meth:`get_rule`:

    - if ``rule`` is not ``None``, return ``rule``
    - otherwise, if ``rc`` is not ``None``, return ``its_to_rsmi(rc)``
    - otherwise return ``None``

    :param tid: Template identifier.
    :param rule: Optional rule string.
    :param lhs: Parsed left-hand side of the rule used for arity matching.
    :param rhs: Parsed right-hand side of the rule used for arity matching.
    :param rc: Optional reaction-center / ITS graph.

    **Example**

    .. code-block:: pycon

        >>> tmpl = Template.from_rule("T1", "[C:1].[O:2]>>[C:1][O:2]")
        >>> tmpl.rule
        '[C:1].[O:2]>>[C:1][O:2]'

        >>> tmpl.smirks
        '[C:1].[O:2]>>[C:1][O:2]'

        >>> tmpl.arity
        (2, 1)
    """

    tid: str
    rule: Optional[str] = None
    lhs: str = ""
    rhs: str = ""
    rc: Optional[nx.Graph] = None

    def __post_init__(self) -> None:
        arity_rule = self.rule

        if arity_rule is not None:
            lhs, rhs = self._split_rule(arity_rule)
            object.__setattr__(self, "lhs", lhs)
            object.__setattr__(self, "rhs", rhs)

    @property
    def template(self) -> nx.Graph | str | None:
        """
        Object to pass to SynReactor as ``template=...``.

        If ``rc`` exists, return the graph. Otherwise return the string rule.

        :return: Reaction-center graph, rule string, or ``None`` if both are absent.

        **Example**

        .. code-block:: python

            template = Template.from_rule("T1", "[C:1][O:2]>>[C:1]=[O:2]")
            template.template
        """
        return self.rc if self.rc is not None else self.rule

    def get_rule(self) -> Optional[str]:
        """
        Return a string rule used for arity parsing.

        This does not control SynReactor execution. For execution, use
        :attr:`template`, which returns ``rc`` when available.

        Priority for arity parsing:

        - use ``rule`` if available
        - otherwise convert ``rc`` to a rule string with ``its_to_rsmi(rc)``

        :return: Rule string, if available.

        **Example**

        .. code-block:: python

            template = Template.from_rule("T1", "[C:1][O:2]>>[C:1]=[O:2]")
            template.get_rule()
        """
        if self.rule:
            return str(self.rule).strip()

        if self.rc is not None:
            return str(its_to_rsmi(self.rc)).strip()

        return None

    @property
    def smirks(self) -> Optional[str]:
        """
        Backward-compatible alias for ``rule``.

        :return: Rule string.

        **Example**

        .. code-block:: python

            template = Template.from_rule("T1", "[C:1][O:2]>>[C:1]=[O:2]")
            template.smirks
        """
        return self.rule

    @classmethod
    def from_rule(
        cls,
        tid: str,
        rule: Optional[str] = None,
        *,
        rc: Optional[nx.Graph] = None,
    ) -> "Template":
        """
        Construct a Template from a rule string and optional reaction-center graph.

        :param tid: Template identifier.
        :param rule: Optional rule string.
        :param rc: Optional reaction-center graph.
        :return: Template instance.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.chem.template import Template
            >>> template = Template.from_rule("T1", "[C:1][O:2]>>[C:1]=[O:2]")
            >>> template.arity
            (1, 1)
        """
        clean_rule = None if rule is None else str(rule).strip()
        return cls(tid=str(tid), rule=clean_rule or None, rc=rc)

    @classmethod
    def from_smirks(
        cls,
        tid: str,
        smirks: Optional[str] = None,
        *,
        rc: Optional[nx.Graph] = None,
    ) -> "Template":
        """
        Backward-compatible constructor.

        :param tid: Template identifier.
        :param smirks: Optional SMIRKS/rule string.
        :param rc: Optional reaction-center graph.
        :return: Template instance.

        **Example**

        .. code-block:: python

            template = Template.from_smirks("T1", "[C:1][O:2]>>[C:1]=[O:2]")
        """
        return cls.from_rule(tid=tid, rule=smirks, rc=rc)

    @classmethod
    def from_record(
        cls,
        record: Mapping[str, Any],
        *,
        tid: Optional[str] = None,
    ) -> "Template":
        """
        Construct a Template from one data record.

        If ``rule`` is missing/None but ``rc`` exists, ``rule`` is generated with
        ``its_to_rsmi(rc)``. The original ``rc`` is still stored and will be used
        for SynReactor execution through ``template``.

        :param record: Template data record.
        :param tid: Optional fallback template ID.
        :return: Template instance.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.chem.template import Template
            >>> template = Template.from_record({"rule": "[C:1][O:2]>>[C:1]=[O:2]"}, tid="T1")
            >>> template.rule
            '[C:1][O:2]>>[C:1]=[O:2]'
        """
        template_id = tid or record.get("id") or record.get("tid")
        if template_id is None:
            raise ValueError(
                "Template record must contain 'id' or caller must pass tid="
            )

        rc = record.get("rc")

        rule = record.get("rule")
        if rule is None:
            rule = record.get("smirks")

        if rule is None and rc is not None:
            rule = its_to_rsmi(rc)

        return cls.from_rule(
            tid=str(template_id),
            rule=None if rule is None else str(rule),
            rc=rc,
        )

    @staticmethod
    def _split_rule(rule: str) -> Tuple[str, str]:
        """
        Split a rule string into LHS and RHS.

        Supports both ``lhs>>rhs`` and ``lhs>agents>rhs``.

        :param rule: Rule string.
        :return: Tuple ``(lhs, rhs)``.
        """
        text = str(rule).strip()

        if ">>" in text:
            lhs, rhs = text.split(">>", 1)
            return lhs.strip(), rhs.strip()

        parts = text.split(">")
        if len(parts) == 3:
            lhs, _, rhs = parts
            return lhs.strip(), rhs.strip()

        raise ValueError(f"Cannot parse rule: {rule!r}")

    @staticmethod
    def _count_side(side: str) -> int:
        """
        Count dot-separated molecular components on one rule side.

        :param side: One side of a rule string.
        :return: Number of molecular components.
        """
        return sum(1 for mol in str(side).split(".") if mol.strip())

    @property
    def arity(self) -> Tuple[int, int]:
        """
        Return ``(n_reactants, n_products)`` for this template.

        :return: Template arity.

        **Example**

        .. code-block:: python

            template = Template.from_rule("T1", "[C:1][O:2]>>[C:1]=[O:2]")
            template.arity
        """
        return self.n_reactants, self.n_products

    @property
    def n_reactants(self) -> int:
        """
        Number of reactant components.

        :return: Number of reactants.

        **Example**

        .. code-block:: python

            template = Template.from_rule("T1", "[C:1][O:2]>>[C:1]=[O:2]")
            template.n_reactants
        """
        return self._count_side(self.lhs)

    @property
    def n_products(self) -> int:
        """
        Number of product components.

        :return: Number of products.

        **Example**

        .. code-block:: python

            template = Template.from_rule("T1", "[C:1][O:2]>>[C:1]=[O:2]")
            template.n_products
        """
        return self._count_side(self.rhs)


def _template_from_tpool_item(tid: str, value: TemplateLike) -> Template:
    """
    Normalize one template-pool entry into a Template.

    Supports:

    - ``tid -> rule_string``
    - ``tid -> nx.Graph``
    - ``tid -> Template``
    - ``tid -> {"id": ..., "rule": ..., "rc": ...}``

    :param tid: Template ID from the mapping key.
    :param value: Template-like value.
    :return: Template instance.
    """
    if isinstance(value, Template):
        return value

    if isinstance(value, nx.Graph):
        return Template.from_rule(tid=tid, rule=its_to_rsmi(value), rc=value)

    if isinstance(value, str):
        return Template.from_rule(tid=tid, rule=value)

    if isinstance(value, MappingABC):
        return Template.from_record(value, tid=tid)

    raise TypeError(
        "tpool values must be rule strings, nx.Graph objects, Template objects, "
        "or records containing 'rule'/'smirks' and optional 'rc'"
    )


def records_to_tpool(
    records: Iterable[Mapping[str, Any]],
) -> Dict[str, Mapping[str, Any]]:
    """
    Convert records like your data into a tpool mapping.

    :param records: Iterable of records with ``id``.
    :return: Mapping from record ID to full record.

    **Example**

    .. code-block:: python

        tpool = records_to_tpool(data)
        matches = rxn2temp(["A+B>>C+D"], tpool)
    """
    out: Dict[str, Mapping[str, Any]] = {}

    for record in records:
        tid = record.get("id")
        if tid is None:
            raise ValueError("Each template record must contain an 'id' field")

        out[str(tid)] = record

    return out
