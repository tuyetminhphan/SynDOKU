from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Tuple, List, Sequence, Set, Iterator

import numpy as np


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
class Reaction:
    """
    A reaction: sum(lhs) >> sum(rhs).

    :param lhs: Left-hand side terms.
    :type lhs: Tuple[ReactionTerm, ...]
    :param rhs: Right-hand side terms.
    :type rhs: Tuple[ReactionTerm, ...]

    **Example**

    .. code-block:: python

        >>> from syndoku.Chem.reaction import Reaction

        >>> rxn = Reaction.parse("2A+H >> B")
        >>> rxn
        Reaction(
            lhs=(
                ReactionTerm(coeff=2, letter='A'),
                ReactionTerm(coeff=1, letter='H')
                ),
            rhs=(ReactionTerm(coeff=1, letter='B'),)
        )

        >>> rxn.lhs
        (ReactionTerm(coeff=2, letter='A'), ReactionTerm(coeff=1, letter='H'))

        >>> rxn.rhs
        (ReactionTerm(coeff=1, letter='B'),)

    """

    rxn_str: str
    lhs: Tuple[ReactionTerm, ...]
    rhs: Tuple[ReactionTerm, ...]

    @staticmethod
    def parse(text: str, split_by: str = "+") -> "Reaction":
        """
        Parse a compact reaction string like '2A>>B', 'H+3C>>G'.

        :param text: Reaction text '...>>...'; terms separated by '+'; coeff optional (=1).
        :type text: str
        :return: Reaction object.
        :rtype: Reaction

        **Example**

        .. code-block:: python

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
    def species(self) -> Set[str]:
        """
        Return all species letters appearing in the reaction.

        :return: Set of species labels.
        :rtype: Set[str]

        **Example**

        .. code-block:: python

            >>> rxn = Reaction.parse("2A+H>>B")
            >>> rxn.species
            {'A', 'H', 'B'}
        """
        return {term.letter for term in self.lhs} | {term.letter for term in self.rhs}

    @property
    def distinct_arity(self) -> Tuple[int, int]:
        """Return the number of distinct species on each reaction side.

        Stoichiometric coefficients do not increase this count. Therefore
        ``2A>>B`` has distinct arity ``(1, 1)``.
        """
        return len({term.letter for term in self.lhs}), len(
            {term.letter for term in self.rhs}
        )

    @property
    def pattern(self) -> str:
        """Return the coarse reaction-pattern class.

        Classes are based on distinct species counts:

        - ``one_to_one``: one distinct species on both sides;
        - ``one_to_many``: one distinct species on one side and at least two
          on the other;
        - ``many_to_many``: at least two distinct species on both sides.
        """
        n_lhs, n_rhs = self.distinct_arity

        if n_lhs == 1 and n_rhs == 1:
            return "one_to_one"
        if min(n_lhs, n_rhs) == 1 and max(n_lhs, n_rhs) >= 2:
            return "one_to_many"
        return "many_to_many"

    @property
    def pattern_rank(self) -> int:
        """Return the ascending sort rank of :attr:`pattern`."""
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
        :rtype: Tuple[int, int]

        **Example**

        .. code-block:: python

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
        :type reaction: str
        :param include_coeff: Whether to count stoichiometric coefficients.
        :type include_coeff: bool
        :return: Tuple ``(n_lhs, n_rhs)``.
        :rtype: Tuple[int, int]

        :raises ValueError: If the reaction string does not contain ``">>"``.

        **Example**

        .. code-block:: python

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
        Expand a reaction side to a flat list of letters respecting stoichiometry.

        :param side: Reaction side.
        :type side: Sequence[ReactionTerm]
        :return: Expanded list of species labels.
        :rtype: List[str]

        **Example**

        .. code-block:: python

            >>> Reaction._expand_side((ReactionTerm(2, "A"), ReactionTerm(1, "B")))
            ['A', 'A', 'B']
        """

        out: List[str] = []
        for term in side:
            out.extend([term.letter] * term.coeff)
        return out

    @property
    def lhs_expanded(self) -> List[str]:
        """
        Left-hand side as a flat list of letters, respecting stoichiometry.

        :return: Expanded left-hand side.
        :rtype: List[str]

        **Example**

        .. code-block:: python

            >>> rxn = Reaction.parse("2A+B>>C")
            >>> rxn.lhs_expanded
            ['A', 'A', 'B']
        """

        return self._expand_side(self.lhs)

    @property
    def rhs_expanded(self) -> List[str]:
        """
        Right-hand side as a flat list of letters, respecting stoichiometry.

        :return: Expanded right-hand side.
        :rtype: List[str]

        **Example**

        .. code-block:: python

            >>> rxn = Reaction.parse("A>>2C")
            >>> rxn.rhs_expanded
            ['C', 'C']
        """
        return self._expand_side(self.rhs)

    def side(self, side: str) -> Tuple[ReactionTerm, ...]:
        """
        Return one side of the reaction.

        :param side: Side name, either ``"lhs"`` or ``"rhs"``.
        :type side: str
        :return: Requested reaction side.
        :rtype: Tuple[ReactionTerm, ...]

        :raises ValueError: If ``side`` is not ``"lhs"`` or ``"rhs"``.

        **Example**

        .. code-block:: python

            >>> rxn = Reaction.parse("A>>B")
            >>> rxn.side("lhs")
            (ReactionTerm(coeff=1, letter='A'),)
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
        :type side: str
        :return: Opposite side name.
        :rtype: str

        :raises ValueError: If ``side`` is not ``"lhs"`` or ``"rhs"``.

        **Example**

        .. code-block:: python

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

        :param join_by: Separator used when joining species.
        :type join_by: str
        :return: Rendered reaction string.
        :rtype: str

        **Example**

        .. code-block:: python

            >>> rxn = Reaction.parse("A.B>>C", split_by=".")
            >>> rxn.text(join_by="+")
            'A+B>>C'
        """

        def fmt(term: ReactionTerm) -> str:
            return f"{term.coeff}{term.letter}" if term.coeff != 1 else term.letter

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
        :type side: str
        :param split_by: Delimiter separating terms.
        :type split_by: str
        :return: Parsed reaction terms.
        :rtype: Iterable[ReactionTerm]

        :raises ValueError: If a term is malformed.

        **Example**

        .. code-block:: python

            >>> list(Reaction._parse_side("2A+H"))
            [ReactionTerm(coeff=2, letter='A'), ReactionTerm(coeff=1, letter='H')]
        """

        side = side.strip()
        if not side:
            return []

        # if split_by and split_by not in side and len(side) > 1:
        #     raise ValueError(
        #         f"Expected delimiter '{split_by}' in reaction side '{side}'"
        #     )

        for chunk in side.split(split_by):
            chunk = chunk.strip()
            if not chunk:
                continue

            k = 0
            while k < len(chunk) and chunk[k].isdigit():
                k += 1

            coeff = int(chunk[:k]) if k else 1

            if k >= len(chunk):
                raise ValueError(f"Missing letter in term '{chunk}'")

            letter = chunk[k:].upper()

            if not letter.isalpha():
                raise ValueError(f"Expected uppercase letters, got '{letter}'")

            yield ReactionTerm(coeff, letter)

    @staticmethod
    def _count_side(side: str, include_coeff: bool = False) -> int:
        """
        Count terms or stoichiometric molecules on one reaction side.

        :param side: One reaction side string.
        :type side: str
        :param include_coeff: Whether to count stoichiometric coefficients.
        :type include_coeff: bool
        :return: Side count.
        :rtype: int

        **Example**

        .. code-block:: python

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
    :type reactions: Tuple[Reaction, ...]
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
        :type reactions: Iterable[str]
        :return: ReactionNetwork
        :rtype: ReactionNetwork
        """
        return cls(tuple(Reaction.parse(s, split_by=split_by) for s in reactions))

    @classmethod
    def from_rxn(cls, reactions: Iterable["Reaction"]) -> "ReactionNetwork":
        """
        Build a ReactionNetwork from existing Reaction objects.

        :param reactions: Iterable of Reaction instances.
        :type reactions: Iterable[Reaction]
        :return: ReactionNetwork
        """
        return cls(tuple(reactions))

    @property
    def n_reactions(self) -> int:
        """
        Return the number of reactions in the network.

        :return: Number of reactions.
        :rtype: int

        **Example**

        .. code-block:: python

            >>> rn = ReactionNetwork.from_str(["A>>B", "B>>C"])
            >>> rn.n_reactions
            2
        """
        return len(self.reactions)

    @property
    def species(self) -> Tuple[str, ...]:
        """
        Return sorted tuple of unique species (single-letter labels) appearing
        in the network (lhs or rhs).

        :return: tuple of species letters (e.g., ('A', 'B', 'C'))
        :rtype: Tuple[str, ...]
        """
        s = set()
        for rxn in self.reactions:
            for term in rxn.lhs:
                s.add(term.letter)
            for term in rxn.rhs:
                s.add(term.letter)
        return tuple(sorted(s))

    @property
    def n_species(self) -> int:
        """
        Return the number of unique species in the network.

        :return: Number of species.
        :rtype: int

        **Example**

        .. code-block:: python

            >>> rn = ReactionNetwork.from_str(["A>>B", "B>>C"])
            >>> rn.n_species
            3
        """
        return len(self.species)

    @property
    def lhs_species(self) -> Tuple[str, ...]:
        """
        Return sorted unique species appearing on left-hand sides.

        :return: Left-hand-side species labels.
        :rtype: Tuple[str, ...]

        **Example**

        .. code-block:: python

            >>> rn = ReactionNetwork.from_str(["A+B>>C", "C>>D"])
            >>> rn.lhs_species
            ('A', 'B', 'C')
        """
        return tuple(
            sorted({term.letter for rxn in self.reactions for term in rxn.lhs})
        )

    @property
    def rhs_species(self) -> Tuple[str, ...]:
        """
        Return sorted unique species appearing on right-hand sides.

        :return: Right-hand-side species labels.
        :rtype: Tuple[str, ...]

        **Example**

        .. code-block:: python

            >>> rn = ReactionNetwork.from_str(["A+B>>C", "C>>D"])
            >>> rn.rhs_species
            ('C', 'D')
        """
        return tuple(
            sorted({term.letter for rxn in self.reactions for term in rxn.rhs})
        )

    @property
    def source_species(self) -> Tuple[str, ...]:
        """
        Return species that appear only on the left-hand side.

        :return: Species consumed but never produced.
        :rtype: Tuple[str, ...]

        **Example**

        .. code-block:: python

            >>> rn = ReactionNetwork.from_str(["A>>B", "B>>C"])
            >>> rn.source_species
            ('A',)
        """
        return tuple(sorted(set(self.lhs_species) - set(self.rhs_species)))

    @property
    def sink_species(self) -> Tuple[str, ...]:
        """
        Return species that appear only on the right-hand side.

        :return: Species produced but never consumed.
        :rtype: Tuple[str, ...]

        **Example**

        .. code-block:: python

            >>> rn = ReactionNetwork.from_str(["A>>B", "B>>C"])
            >>> rn.sink_species
            ('C',)
        """
        return tuple(sorted(set(self.rhs_species) - set(self.lhs_species)))

    def text(self, join_by: str = "+") -> Tuple[str, ...]:
        """
        Render all reactions as text strings.

        :param join_by: Delimiter used to join terms on each reaction side.
        :type join_by: str
        :return: Tuple of reaction strings.
        :rtype: Tuple[str, ...]

        **Example**

        .. code-block:: python

            >>> rn = ReactionNetwork.from_str(["A.B>>C"], split_by=".")
            >>> rn.text(join_by="+")
            ('A+B>>C',)
        """
        return tuple(rxn.text(join_by=join_by) for rxn in self.reactions)

    def as_dict(self, join_by: str = "+") -> Dict[int, str]:
        """
        Return indexed reaction text.

        :param join_by: Delimiter used to join terms on each reaction side.
        :type join_by: str
        :return: Mapping from reaction index to reaction text.
        :rtype: Dict[int, str]

        **Example**

        .. code-block:: python

            >>> rn = ReactionNetwork.from_str(["A>>B", "B>>C"])
            >>> rn.as_dict()
            {0: 'A>>B', 1: 'B>>C'}
        """
        return {i: rxn.text(join_by=join_by) for i, rxn in enumerate(self.reactions)}

    def index_of(self, reaction: "Reaction") -> int:
        """
        Return the index of a reaction in the network.

        :param reaction: Reaction to locate.
        :type reaction: Reaction
        :return: Zero-based reaction index.
        :rtype: int
        :raises ValueError: If the reaction is not present.

        **Example**

        .. code-block:: python

            >>> r = Reaction.parse("A>>B")
            >>> rn = ReactionNetwork.from_rxn([r])
            >>> rn.index_of(r)
            0
        """
        return self.reactions.index(reaction)

    def reactions_involving(self, species: str) -> Tuple["Reaction", ...]:
        """
        Return reactions involving a given species.

        :param species: Species label to search for.
        :type species: str
        :return: Reactions containing the species on either side.
        :rtype: Tuple[Reaction, ...]

        **Example**

        .. code-block:: python

            >>> rn = ReactionNetwork.from_str(["A>>B", "C>>D"])
            >>> rn.reactions_involving("A")
            (Reaction(lhs=(ReactionTerm(coeff=1, letter='A'),), rhs=(ReactionTerm(coeff=1, letter='B'),), rxn_str='A>>B'),)
        """
        species = species.upper()
        return tuple(
            rxn
            for rxn in self.reactions
            if any(term.letter == species for term in (*rxn.lhs, *rxn.rhs))
        )

    def sorted_by_pattern(
        self,
        order: str = "ascending",
    ) -> "ReactionNetwork":
        """Return a new network sorted by coarse reaction pattern.

        Ascending order is ``one_to_one``, then ``one_to_many``, then
        ``many_to_many``. Sorting is stable, so reactions within the same
        pattern retain their original relative order.

        :param order: ``"ascending"``, ``"descending"``, or ``"none"``.
        :return: New reaction network with the requested order.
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
        :type rxns: Iterable[Reaction] | Iterable[str]
        :param split_by: Delimiter used to parse reaction strings.
        :type split_by: str
        :return: New reaction network.
        :rtype: ReactionNetwork

        :raises TypeError:
            If any item in ``rxns`` is neither a :class:`Reaction` nor a string.

        **Example**

        .. code-block:: python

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
        :type rxns: Iterable[int] | Iterable[str] | Iterable[Reaction]
        :param split_by: Delimiter used to parse reaction strings.
        :type split_by: str
        :return: New reaction network.
        :rtype: ReactionNetwork

        :raises IndexError:
            If an index is out of range.
        :raises ValueError:
            If a requested reaction is not present.
        :raises TypeError:
            If any item in ``rxns`` is not an index, string, or
            :class:`Reaction`.

        **Example**

        .. code-block:: python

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

    def stoichiometric_matrix(
        self, species_order: Sequence[str] | None = None
    ) -> List[List[int]]:
        """
        Compute stoichiometric matrix as a list-of-lists.

        Rows correspond to species (in `species_order` or computed order),
        columns correspond to reactions in the stored order.

        Each matrix entry is: (coef_on_rhs) - (coef_on_lhs).

        :param species_order: Optional sequence specifying row order. If None,
                              uses `self.species`.
        :type species_order: Sequence[str] | None
        :return: stoichiometric matrix (rows=species, cols=reactions)
        :rtype: List[List[int]]
        """
        if species_order is None:
            species_order = self.species
        else:
            # ensure uppercase single-letter species (no validation beyond that)
            species_order = tuple(str(s).upper() for s in species_order)
            missing = set(self.species) - set(species_order)
            if missing:
                raise ValueError(
                    "species_order is missing species referenced by the reactions: "
                    f"{sorted(missing)}"
                )

        # map species -> row index
        idx = {s: i for i, s in enumerate(species_order)}
        # initialize matrix rows x cols
        rows = len(species_order)
        cols = len(self.reactions)
        S = np.zeros((rows, cols), dtype=int)

        for j, rxn in enumerate(self.reactions):
            for term in rxn.rhs:
                i = idx.get(term.letter)
                S[i, j] += int(term.coeff)
            for term in rxn.lhs:
                i = idx.get(term.letter)
                S[i, j] -= int(term.coeff)

        return S

    def __len__(self) -> int:
        """
        Return the number of reactions in the network.

        :return: Number of reactions.
        :rtype: int
        """
        return len(self.reactions)

    def __iter__(self) -> Iterator["Reaction"]:
        """
        Iterate over reactions in stored order.

        :return: Iterator over reactions.
        :rtype: Iterator[Reaction]
        """
        return iter(self.reactions)

    def __getitem__(self, index: int) -> "Reaction":
        """
        Return a reaction by index.

        :param index: Zero-based reaction index.
        :type index: int
        :return: Reaction at the requested index.
        :rtype: Reaction

        **Example**

        .. code-block:: python

            >>> rn = ReactionNetwork.from_str(["A>>B"])
            >>> rn[0].text()
            'A>>B'
        """
        return self.reactions[index]
