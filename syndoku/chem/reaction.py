"""Reaction parsing, normalization, and stoichiometry."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple, List, Sequence, Set, Iterator

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ReactionTerm:
    """
    A stoichiometric coefficient and an entity label, such as ``2A``.

    :param coeff: Positive integer coefficient.
    :param entity_label: Alphabetic entity label, such as ``A`` or ``ATP``.
    :param letter: Compatibility keyword for ``entity_label``. Supply one label.
    """

    coeff: int
    #: Identifier of the abstract entity in this term.
    entity_label: str

    def __init__(
        self, coeff: int, entity_label: str | None = None, *, letter: str | None = None
    ) -> None:
        if entity_label is None:
            entity_label = letter
        elif letter is not None:
            raise TypeError("Pass either entity_label or letter.")
        if entity_label is None:
            raise TypeError("An entity label is required.")
        object.__setattr__(self, "coeff", coeff)
        object.__setattr__(self, "entity_label", entity_label)

    @property
    def letter(self) -> str:
        """Compatibility alias for :attr:`entity_label`."""
        return self.entity_label


@dataclass(frozen=True)
class Reaction:
    """
    A reaction: sum(lhs) >> sum(rhs).

    :param rxn_str: Text representation stored as the reaction identifier.
    :param lhs: Left-hand side terms.
    :param rhs: Right-hand side terms.

    **Example**

    .. code-block:: pycon

        >>> from syndoku.chem.reaction import Reaction

        >>> rxn = Reaction.parse("2A+H >> B")
        >>> rxn.text()
        '2A+H>>B'

        >>> rxn.lhs
        (ReactionTerm(coeff=2, entity_label='A'), ReactionTerm(coeff=1, entity_label='H'))

        >>> rxn.rhs
        (ReactionTerm(coeff=1, entity_label='B'),)

    """

    rxn_str: str
    lhs: Tuple[ReactionTerm, ...]
    rhs: Tuple[ReactionTerm, ...]

    @staticmethod
    def parse(text: str, split_by: str = "+") -> "Reaction":
        """
        Parse a compact reaction string like '2A>>B', 'H+3C>>G'.

        :param text: Reaction text '...>>...'; terms separated by '+'; coeff optional (=1).
        :return: Reaction object.
        :param split_by: Separator between entities on either side of an abstract reaction.

        **Example**

        .. code-block:: pycon

            >>> f = Reaction.parse("A.B>>C", split_by=".")
            >>> f.text(join_by="+")
            'A+B>>C'
        """

        t = text.strip().replace(" ", "")
        if ">>" not in t:
            raise ValueError(f"Bad reaction: {text}")

        l, r = t.split(">>", 1)

        return Reaction(
            rxn_str=t,
            lhs=tuple(Reaction._parse_side(l, split_by)),
            rhs=tuple(Reaction._parse_side(r, split_by)),
        )

    @property
    def entities(self) -> Set[str]:
        """
        Return all entity labels appearing in the reaction.

        :return: Set of entity labels.

        **Example**

        .. code-block:: pycon

            >>> rxn = Reaction.parse("2A+H>>B")
            >>> sorted(rxn.entities)
            ['A', 'B', 'H']
        """
        return {term.entity_label for term in self.lhs} | {term.entity_label for term in self.rhs}

    @property
    def distinct_arity(self) -> Tuple[int, int]:
        """
        Return the number of distinct entities on each reaction side.
        Stoichiometric coefficients do not increase this count. Therefore
        ``2A>>B`` has distinct arity ``(1, 1)``.

        :return: The number of distinct entities on each reaction side.

        **Example**

        .. code-block:: python

            reaction = Reaction.parse("2A>>B")
            reaction.distinct_arity
        """
        return len({term.entity_label for term in self.lhs}), len(
            {term.entity_label for term in self.rhs}
        )

    @property
    def pattern(self) -> str:
        """
        Return the coarse reaction-pattern class.
        Classes are based on distinct entity counts:

        - ``one_to_one``: one distinct entity on both sides;
        - ``one_to_many``: one distinct entity on one side and at least two
          on the other;
        - ``many_to_many``: at least two distinct entities on both sides.

        :return: The coarse reaction-pattern class.

        **Example**

        .. code-block:: python

            reaction = Reaction.parse("2A>>B")
            reaction.pattern
        """
        n_lhs, n_rhs = self.distinct_arity

        if n_lhs == 1 and n_rhs == 1:
            return "one_to_one"
        if min(n_lhs, n_rhs) == 1 and max(n_lhs, n_rhs) >= 2:
            return "one_to_many"
        return "many_to_many"

    @property
    def pattern_rank(self) -> int:
        """
        Return the ascending sort rank of :attr:`pattern`.

        :return: The ascending sort rank of :attr:`pattern`.

        **Example**

        .. code-block:: python

            reaction = Reaction.parse("2A>>B")
            reaction.pattern_rank
        """
        return {
            "one_to_one": 0,
            "one_to_many": 1,
            "many_to_many": 2,
        }[self.pattern]

    @property
    def arity(self) -> Tuple[int, int]:
        """
        Total number of molecules on each side, including coefficients.

        This property delegates to :meth:`reaction_arity` using ``include_coeff=True``.

        :return: Tuple ``(n_lhs, n_rhs)``.

        **Example**

        .. code-block:: pycon

            >>> rxn = Reaction.parse("2A+B>>C")
            >>> rxn.arity
            (3, 1)
        """

        return self.reaction_arity(self.rxn_str, include_coeff=True)

    @staticmethod
    def reaction_arity(reaction: str, include_coeff: bool = False) -> Tuple[int, int]:
        """
        Compute ``(n_reactants, n_products)`` for an abstract reaction string.

        If ``include_coeff`` is ``False``, each separated term counts as ``1``,
        regardless of coefficient. For example, ``"2A+B"`` counts as ``2``.

        If ``include_coeff`` is ``True``, leading integer coefficients are summed.
        For example, ``"2A+B"`` counts as ``3``.

        :param reaction: Abstract reaction string using ``">>"`` as the arrow.
        :param include_coeff: Whether to count stoichiometric coefficients.
        :return: Tuple ``(n_lhs, n_rhs)``.

        :raises ValueError: If the reaction string does not contain ``">>"``.

        **Example**

        .. code-block:: pycon

            >>> Reaction.reaction_arity("A+B>>C+D")
            (2, 2)

            >>> Reaction.reaction_arity("2A+B>>C", include_coeff=True)
            (3, 1)
        """

        if ">>" not in reaction:
            raise ValueError(f"Bad reaction: {reaction}")

        lhs, rhs = reaction.split(">>", 1)

        return (
            Reaction._count_side(lhs, include_coeff=include_coeff),
            Reaction._count_side(rhs, include_coeff=include_coeff),
        )

    @staticmethod
    def _expand_side(side: Sequence[ReactionTerm]) -> List[str]:
        """
        Expand a reaction side to a flat list of entity labels respecting stoichiometry.

        :param side: Reaction side.
        :return: Expanded list of entity labels.

        **Example**

        .. code-block:: pycon

            >>> Reaction._expand_side((ReactionTerm(2, "A"), ReactionTerm(1, "B")))
            ['A', 'A', 'B']
        """

        out: List[str] = []
        for term in side:
            out.extend([term.entity_label] * term.coeff)
        return out

    @property
    def lhs_expanded(self) -> List[str]:
        """
        Left-hand side as a flat list of entity labels, respecting stoichiometry.

        :return: Expanded left-hand side.

        **Example**

        .. code-block:: pycon

            >>> rxn = Reaction.parse("2A+B>>C")
            >>> rxn.lhs_expanded
            ['A', 'A', 'B']
        """

        return self._expand_side(self.lhs)

    @property
    def rhs_expanded(self) -> List[str]:
        """
        Right-hand side as a flat list of entity labels, respecting stoichiometry.

        :return: Expanded right-hand side.

        **Example**

        .. code-block:: pycon

            >>> rxn = Reaction.parse("A>>2C")
            >>> rxn.rhs_expanded
            ['C', 'C']
        """
        return self._expand_side(self.rhs)

    def side(self, side: str) -> Tuple[ReactionTerm, ...]:
        """
        Return one side of the reaction.

        :param side: Side name, either ``"lhs"`` or ``"rhs"``.
        :return: Requested reaction side.

        :raises ValueError: If ``side`` is not ``"lhs"`` or ``"rhs"``.

        **Example**

        .. code-block:: pycon

            >>> rxn = Reaction.parse("A>>B")
            >>> rxn.side("lhs")
            (ReactionTerm(coeff=1, entity_label='A'),)
        """

        if side == "lhs":
            return self.lhs
        if side == "rhs":
            return self.rhs
        raise ValueError(f"Unknown side: {side!r}")

    def opposite_side(self, side: str) -> str:
        """
        Return the opposite side name.

        :param side: Side name, either ``"lhs"`` or ``"rhs"``.
        :return: Opposite side name.

        :raises ValueError: If ``side`` is not ``"lhs"`` or ``"rhs"``.

        **Example**

        .. code-block:: pycon

            >>> rxn = Reaction.parse("A>>B")
            >>> rxn.opposite_side("lhs")
            'rhs'
        """

        if side == "lhs":
            return "rhs"
        if side == "rhs":
            return "lhs"
        raise ValueError(f"Unknown side: {side!r}")

    def text(self, join_by: str = "+") -> str:
        """
        Render reaction as text.

        :param join_by: Separator used when joining entities.
        :return: Rendered reaction string.

        **Example**

        .. code-block:: pycon

            >>> rxn = Reaction.parse("A.B>>C", split_by=".")
            >>> rxn.text(join_by="+")
            'A+B>>C'
        """

        def fmt(term: ReactionTerm) -> str:
            return f"{term.coeff}{term.entity_label}" if term.coeff != 1 else term.entity_label

        lhs = join_by.join(fmt(term) for term in self.lhs)
        rhs = join_by.join(fmt(term) for term in self.rhs)

        return f"{lhs}>>{rhs}"

    @staticmethod
    def _parse_side(side: str, split_by: str = "+") -> Iterable[ReactionTerm]:
        """
        Parse one reaction side into :class:`ReactionTerm` objects.

        Terms are separated by ``split_by``. Each term may have an optional
        integer coefficient prefix.

        :param side: Reaction side string, e.g. ``"2A+H"``.
        :param split_by: Delimiter separating terms.
        :return: Parsed reaction terms.

        :raises ValueError: If a term is malformed.

        **Example**

        .. code-block:: pycon

            >>> list(Reaction._parse_side("2A+H"))
            [ReactionTerm(coeff=2, entity_label='A'), ReactionTerm(coeff=1, entity_label='H')]
        """

        side = side.strip()
        if not side:
            return []

        for chunk in side.split(split_by):
            chunk = chunk.strip()
            if not chunk:
                continue

            k = 0
            while k < len(chunk) and chunk[k].isdigit():
                k += 1

            coeff = int(chunk[:k]) if k else 1

            if k >= len(chunk):
                raise ValueError(f"Missing entity label in term '{chunk}'")

            entity_label = chunk[k:].upper()

            if not entity_label.isalpha():
                raise ValueError(f"Expected an alphabetic entity label, got '{entity_label}'")

            yield ReactionTerm(coeff, entity_label)

    @staticmethod
    def _count_side(side: str, include_coeff: bool = False) -> int:
        """
        Count terms or stoichiometric molecules on one reaction side.

        :param side: One reaction side string.
        :param include_coeff: Whether to count stoichiometric coefficients.
        :return: Side count.

        **Example**

        .. code-block:: pycon

            >>> Reaction._count_side("2A+B")
            2

            >>> Reaction._count_side("2A+B", include_coeff=True)
            3
        """

        n = 0

        for term in side.split("+"):
            term = term.strip()
            if not term:
                continue

            if not include_coeff:
                n += 1
                continue

            i = 0
            while i < len(term) and term[i].isdigit():
                i += 1

            coeff = int(term[:i]) if i else 1
            n += coeff

        return n


@dataclass(frozen=True)
class ReactionNetwork:
    """
    Container for a collection of Reaction objects.

    :param reactions: Tuple of Reaction instances that form the network.
    """

    reactions: Tuple["Reaction", ...]

    @classmethod
    def from_str(
        cls, reactions: Iterable[str], split_by: str = "+"
    ) -> "ReactionNetwork":
        """
        Build a ReactionNetwork by parsing reaction strings.

        Example reaction strings: "2A+H>>B", "A>>B+C", ">>A" (empty lhs allowed).

        :param reactions: Iterable of reaction text strings.
        :return: ReactionNetwork
        :param split_by: Separator between entities on either side of an abstract reaction.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.chem.reaction import ReactionNetwork
            >>> network = ReactionNetwork.from_str(["2A>>B", "B>>C"])
            >>> network.text()
            ('2A>>B', 'B>>C')
        """
        return cls(tuple(Reaction.parse(s, split_by=split_by) for s in reactions))

    @classmethod
    def from_rxn(cls, reactions: Iterable["Reaction"]) -> "ReactionNetwork":
        """
        Build a ReactionNetwork from existing Reaction objects.

        :param reactions: Iterable of Reaction instances.
        :return: ReactionNetwork

        **Example**

        .. code-block:: python

            reaction = Reaction.parse("2A>>B")
            network = ReactionNetwork.from_rxn([reaction])
        """
        return cls(tuple(reactions))

    @property
    def n_reactions(self) -> int:
        """
        Return the number of reactions in the network.

        :return: Number of reactions.

        **Example**

        .. code-block:: pycon

            >>> rn = ReactionNetwork.from_str(["A>>B", "B>>C"])
            >>> rn.n_reactions
            2
        """
        return len(self.reactions)

    @property
    def entities(self) -> Tuple[str, ...]:
        """
        Return the sorted entity labels appearing in the network.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.chem.reaction import ReactionNetwork
            >>> network = ReactionNetwork.from_str(["2A>>B"])
            >>> network.entities
            ('A', 'B')
        """
        s = set()
        for rxn in self.reactions:
            for term in rxn.lhs:
                s.add(term.entity_label)
            for term in rxn.rhs:
                s.add(term.entity_label)
        return tuple(sorted(s))

    @property
    def n_entities(self) -> int:
        """
        Return the number of unique entities in the network.

        :return: Number of entities.

        **Example**

        .. code-block:: pycon

            >>> rn = ReactionNetwork.from_str(["A>>B", "B>>C"])
            >>> rn.n_entities
            3
        """
        return len(self.entities)

    @property
    def lhs_entities(self) -> Tuple[str, ...]:
        """
        Return sorted unique entities appearing on left-hand sides.

        :return: Left-hand-side entity labels.

        **Example**

        .. code-block:: pycon

            >>> rn = ReactionNetwork.from_str(["A+B>>C", "C>>D"])
            >>> rn.lhs_entities
            ('A', 'B', 'C')
        """
        return tuple(
            sorted({term.entity_label for rxn in self.reactions for term in rxn.lhs})
        )

    @property
    def rhs_entities(self) -> Tuple[str, ...]:
        """
        Return sorted unique entities appearing on right-hand sides.

        :return: Right-hand-side entity labels.

        **Example**

        .. code-block:: pycon

            >>> rn = ReactionNetwork.from_str(["A+B>>C", "C>>D"])
            >>> rn.rhs_entities
            ('C', 'D')
        """
        return tuple(
            sorted({term.entity_label for rxn in self.reactions for term in rxn.rhs})
        )

    @property
    def source_entities(self) -> Tuple[str, ...]:
        """
        Return entities that appear only on the left-hand side.

        :return: Entities consumed but never produced.

        **Example**

        .. code-block:: pycon

            >>> rn = ReactionNetwork.from_str(["A>>B", "B>>C"])
            >>> rn.source_entities
            ('A',)
        """
        return tuple(sorted(set(self.lhs_entities) - set(self.rhs_entities)))

    @property
    def sink_entities(self) -> Tuple[str, ...]:
        """
        Return entities that appear only on the right-hand side.

        :return: Entities produced but never consumed.

        **Example**

        .. code-block:: pycon

            >>> rn = ReactionNetwork.from_str(["A>>B", "B>>C"])
            >>> rn.sink_entities
            ('C',)
        """
        return tuple(sorted(set(self.rhs_entities) - set(self.lhs_entities)))

    def text(self, join_by: str = "+") -> Tuple[str, ...]:
        """
        Render all reactions as text strings.

        :param join_by: Delimiter used to join terms on each reaction side.
        :return: Tuple of reaction strings.

        **Example**

        .. code-block:: pycon

            >>> rn = ReactionNetwork.from_str(["A.B>>C"], split_by=".")
            >>> rn.text(join_by="+")
            ('A+B>>C',)
        """
        return tuple(rxn.text(join_by=join_by) for rxn in self.reactions)

    def as_dict(self, join_by: str = "+") -> Dict[int, str]:
        """
        Return indexed reaction text.

        :param join_by: Delimiter used to join terms on each reaction side.
        :return: Mapping from reaction index to reaction text.

        **Example**

        .. code-block:: pycon

            >>> rn = ReactionNetwork.from_str(["A>>B", "B>>C"])
            >>> rn.as_dict()
            {0: 'A>>B', 1: 'B>>C'}
        """
        return {i: rxn.text(join_by=join_by) for i, rxn in enumerate(self.reactions)}

    def index_of(self, reaction: "Reaction") -> int:
        """
        Return the index of a reaction in the network.

        :param reaction: Reaction to locate.
        :return: Zero-based reaction index.
        :raises ValueError: If the reaction is not present.

        **Example**

        .. code-block:: pycon

            >>> r = Reaction.parse("A>>B")
            >>> rn = ReactionNetwork.from_rxn([r])
            >>> rn.index_of(r)
            0
        """
        return self.reactions.index(reaction)

    def reactions_involving(self, entity_label: str) -> Tuple["Reaction", ...]:
        """
        Return reactions involving a given entity.

        :param entity_label: Entity label to search for.
        :return: Reactions containing the entity on either side.

        **Example**

        .. code-block:: pycon

            >>> rn = ReactionNetwork.from_str(["A>>B", "C>>D"])
            >>> rn.reactions_involving("A")
            (Reaction(...),)
        """
        entity_label = entity_label.upper()
        return tuple(
            rxn
            for rxn in self.reactions
            if any(term.entity_label == entity_label for term in (*rxn.lhs, *rxn.rhs))
        )

    def sorted_by_pattern(
        self,
        order: str = "ascending",
    ) -> "ReactionNetwork":
        """
        Return a new network sorted by coarse reaction pattern.
        Ascending order is ``one_to_one``, then ``one_to_many``, then
        ``many_to_many``. Sorting is stable, so reactions within the same
        pattern retain their original relative order.

        :param order: ``"ascending"``, ``"descending"``, or ``"none"``.
        :return: New reaction network with the requested order.

        **Example**

        .. code-block:: python

            network = ReactionNetwork.from_str(["A+B>>C", "A>>B"])
            ordered = network.sorted_by_pattern("ascending")
        """
        normalized = str(order).strip().lower()

        if normalized in {"none", "original", "keep"}:
            return self
        if normalized not in {"ascending", "descending", "asc", "desc"}:
            raise ValueError("order must be 'ascending', 'descending', or 'none'")

        reverse = normalized in {"descending", "desc"}
        return ReactionNetwork(
            tuple(
                sorted(
                    self.reactions,
                    key=lambda reaction: reaction.pattern_rank,
                    reverse=reverse,
                )
            )
        )

    def add_rxns(
        self,
        rxns: Iterable["Reaction"] | Iterable[str],
        split_by: str = "+",
    ) -> "ReactionNetwork":
        """
        Return a new network with reactions appended.

        Reactions may be provided either as existing :class:`Reaction` objects or
        as reaction strings, which are parsed using ``split_by``.

        :param rxns: Reactions to append.
        :param split_by: Delimiter used to parse reaction strings.
        :return: New reaction network.

        :raises TypeError:
            If any item in ``rxns`` is neither a :class:`Reaction` nor a string.

        **Example**

        .. code-block:: pycon

            >>> rn = ReactionNetwork.from_str(["A>>B"])
            >>> rn2 = rn.add_rxns([
            ...     Reaction.parse("B>>C"),
            ...     "C>>D",
            ... ])
            >>> rn2.text()
            ('A>>B', 'B>>C', 'C>>D')
        """
        parsed_rxns = []

        for rxn in rxns:
            if isinstance(rxn, Reaction):
                parsed_rxns.append(rxn)
            elif isinstance(rxn, str):
                parsed_rxns.append(Reaction.parse(rxn, split_by=split_by))
            else:
                raise TypeError(
                    "rxns must contain only Reaction objects or reaction strings; "
                    f"got {type(rxn).__name__}"
                )

        return ReactionNetwork(self.reactions + tuple(parsed_rxns))

    def remove_rxns(
        self,
        rxns: Iterable[int] | Iterable[str] | Iterable["Reaction"],
        split_by: str = "+",
    ) -> "ReactionNetwork":
        """
        Return a new network with reactions removed.

        Reactions may be removed by:

        - zero-based index
        - reaction string
        - :class:`Reaction` object

        String reactions are parsed using ``split_by`` before comparison.

        :param rxns: Reactions to remove, specified by index, string, or object.
        :param split_by: Delimiter used to parse reaction strings.
        :return: New reaction network.

        :raises IndexError:
            If an index is out of range.
        :raises ValueError:
            If a requested reaction is not present.
        :raises TypeError:
            If any item in ``rxns`` is not an index, string, or
            :class:`Reaction`.

        **Example**

        .. code-block:: pycon

            >>> rn = ReactionNetwork.from_str(["A>>B", "B>>C", "C>>D"])
            >>> rn.remove_rxns([0]).text()
            ('B>>C', 'C>>D')

            >>> rn.remove_rxns(["B>>C"]).text()
            ('A>>B', 'C>>D')

            >>> rn.remove_rxns([Reaction.parse("C>>D")]).text()
            ('A>>B', 'B>>C')
        """
        remove_indices = set()

        for item in rxns:
            if isinstance(item, int):
                if item < 0 or item >= len(self.reactions):
                    raise IndexError(f"Reaction index out of range: {item}")
                remove_indices.add(item)

            elif isinstance(item, Reaction):
                try:
                    remove_indices.add(self.reactions.index(item))
                except ValueError as exc:
                    raise ValueError(f"Reaction not found: {item}") from exc

            elif isinstance(item, str):
                parsed = Reaction.parse(item, split_by=split_by)
                try:
                    remove_indices.add(self.reactions.index(parsed))
                except ValueError as exc:
                    raise ValueError(f"Reaction not found: {item!r}") from exc

            else:
                raise TypeError(
                    "rxns must contain only indices, Reaction objects, or "
                    f"reaction strings; got {type(item).__name__}"
                )

        return ReactionNetwork(
            tuple(
                rxn for i, rxn in enumerate(self.reactions) if i not in remove_indices
            )
        )

    def is_conservative(self) -> bool:
        """
        Check whether the network has a strictly positive conservation law.

        :return: Whether strictly positive masses balance every reaction.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.chem.reaction import ReactionNetwork
            >>> network = ReactionNetwork.from_str(["A >> B + C", "A >> C"])
            >>> network.is_conservative()
            False
        """
        from .conservation_law import ConservationLawFinder

        return ConservationLawFinder.has_positive_law(self)

    def stoichiometric_matrix(
        self, entity_order: Sequence[str] | None = None
    ) -> NDArray[np.int_]:
        """
        Compute the stoichiometric matrix as a two-dimensional integer array.

        Rows follow ``entity_order`` or the sorted entity labels. Columns follow
        the stored reaction order. Each entry is the product coefficient minus
        the reactant coefficient.

        :param entity_order: Entity labels in row order. Defaults to ``self.entities``.
        :return: Integer array with one row per entity and one column per reaction.

        **Example**

        .. code-block:: pycon

            >>> network = ReactionNetwork.from_str(["2A>>B"])
            >>> network.stoichiometric_matrix(entity_order=("B", "A")).tolist()
            [[1], [-2]]
        """
        if entity_order is None:
            entity_order = self.entities
        else:
            entity_order = tuple(str(s).upper() for s in entity_order)
            missing = set(self.entities) - set(entity_order)
            if missing:
                raise ValueError(
                    "entity_order is missing entities referenced by the reactions: "
                    f"{sorted(missing)}"
                )

        # map entities -> row index
        idx = {s: i for i, s in enumerate(entity_order)}
        # initialize matrix rows x cols
        rows = len(entity_order)
        cols = len(self.reactions)
        S = np.zeros((rows, cols), dtype=int)

        for j, rxn in enumerate(self.reactions):
            for term in rxn.rhs:
                i = idx[term.entity_label]
                S[i, j] += int(term.coeff)
            for term in rxn.lhs:
                i = idx[term.entity_label]
                S[i, j] -= int(term.coeff)

        return S

    def __len__(self) -> int:
        """
        Return the number of reactions in the network.

        :return: Number of reactions.
        """
        return len(self.reactions)

    def __iter__(self) -> Iterator["Reaction"]:
        """
        Iterate over reactions in stored order.

        :return: Iterator over reactions.
        """
        return iter(self.reactions)

    def __getitem__(self, index: int) -> "Reaction":
        """
        Return a reaction by index.

        :param index: Zero-based reaction index.
        :return: Reaction at the requested index.

        **Example**

        .. code-block:: pycon

            >>> rn = ReactionNetwork.from_str(["A>>B"])
            >>> rn[0].text()
            'A>>B'
        """
        return self.reactions[index]
