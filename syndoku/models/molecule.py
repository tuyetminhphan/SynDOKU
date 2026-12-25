"""Candidate records and input normalization for realizability problems."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TypeAlias

from ..chem.formula import HillFormula, parse_hill
from ..chem.utils import canonicalize_smiles


FormulaInput: TypeAlias = (
    Mapping[str, str | HillFormula]
    | Iterable[str | HillFormula | tuple[str, str | HillFormula] | list[str | HillFormula]]
)


@dataclass(frozen=True, slots=True)
class MoleculeCandidate:
    """One candidate molecule that may realize an abstract entity.

    :param id: Candidate identifier used in assignments.
    :param formula: Molecular composition used for balance and propagation.
    :param smiles: Optional molecular structure used for template validation.
    """

    id: str
    formula: HillFormula
    smiles: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", str(self.id))
        if self.smiles is not None:
            object.__setattr__(self, "smiles", str(self.smiles))


@dataclass(frozen=True, slots=True)
class MoleculeLibrary(Mapping[str, MoleculeCandidate]):
    """Immutable candidate collection used by a SynDOKU problem.

    Build the library from formulas or SMILES. Look up a full candidate by ID
    or use the read-only :attr:`formulas` and :attr:`structures` mappings.

    :param candidates: Candidate molecules in input order, with unique IDs.
    """

    candidates: tuple[MoleculeCandidate, ...]
    _by_id: Mapping[str, MoleculeCandidate] = field(
        init=False,
        repr=False,
        compare=False,
    )
    _formulas: Mapping[str, HillFormula] = field(
        init=False,
        repr=False,
        compare=False,
    )
    _structures: Mapping[str, str] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        normalized = tuple(self.candidates)
        by_id: dict[str, MoleculeCandidate] = {}
        for candidate in normalized:
            if candidate.id in by_id:
                raise ValueError(f"Duplicate molecule candidate ID: {candidate.id!r}")
            by_id[candidate.id] = candidate

        object.__setattr__(self, "candidates", normalized)
        object.__setattr__(self, "_by_id", MappingProxyType(by_id))
        object.__setattr__(
            self,
            "_formulas",
            MappingProxyType(
                {candidate.id: candidate.formula for candidate in normalized}
            ),
        )
        object.__setattr__(
            self,
            "_structures",
            MappingProxyType(
                {
                    candidate.id: candidate.smiles
                    for candidate in normalized
                    if candidate.smiles is not None
                }
            ),
        )

    @classmethod
    def empty(cls) -> "MoleculeLibrary":
        """
        Create an empty candidate library.

        :return: A library with no candidates.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models.molecule import MoleculeLibrary
            >>> library = MoleculeLibrary.empty()
            >>> len(library)
            0
        """
        return cls(tuple())

    @classmethod
    def from_formulas(
        cls,
        formulas: FormulaInput,
    ) -> "MoleculeLibrary":
        """
        Build a candidate library from molecular formulas.

        Formula strings use the input text as their ID. Bare
        :class:`HillFormula` objects use their Hill-format string.

        :param formulas: An iterable of formulas or ID–formula pairs, or a
            mapping from candidate IDs to formulas. Repeated IDs keep the last formula.
        :return: Library of formula-only candidates.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models.molecule import MoleculeLibrary
            >>> molecules = MoleculeLibrary.from_formulas({"light": "H2", "heavy": "H4"})
            >>> tuple(molecules)
            ('light', 'heavy')
        """
        entries = formulas.items() if isinstance(formulas, Mapping) else formulas
        by_id: dict[str, HillFormula] = {}
        for entry in entries:
            if isinstance(entry, str):
                candidate_id, formula = entry, entry
            elif isinstance(entry, HillFormula):
                candidate_id = entry.to_hill()
                if not candidate_id:
                    raise ValueError("Cannot derive a candidate ID from an empty formula.")
                formula = entry
            elif isinstance(entry, (tuple, list)) and len(entry) == 2:
                candidate_id, formula = entry
            else:
                raise TypeError(
                    "Each formula entry must be a formula string, a HillFormula, "
                    "or a (candidate ID, formula) pair."
                )
            by_id[str(candidate_id)] = (
                formula if isinstance(formula, HillFormula) else parse_hill(str(formula))
            )
        return cls(
            tuple(
                MoleculeCandidate(id=candidate_id, formula=formula)
                for candidate_id, formula in by_id.items()
            )
        )

    @classmethod
    def from_smiles(
        cls,
        structures: Iterable[str],
        *,
        strict: bool = True,
    ) -> "MoleculeLibrary":
        """
        Build a candidate library from molecular structures.

        :param structures: Candidate molecules represented as SMILES.
        :param strict: Raise if a structure cannot be parsed. Otherwise, skip it.
        :return: Library keyed by canonical SMILES, with one candidate per structure.
        :raises ValueError: If an input SMILES is empty or cannot be parsed in strict mode.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models.molecule import MoleculeLibrary
            >>> molecules = MoleculeLibrary.from_smiles(["CCO", "COC"])
            >>> molecules.structures['CCO']
            'CCO'
        """
        formulas: dict[str, HillFormula] = {}
        for structure in structures:
            smiles = canonicalize_smiles(str(structure))
            try:
                formula = HillFormula.from_smiles(smiles)
            except Exception:
                if strict:
                    raise
                continue
            if not formula.elements and formula.charge is None:
                raise ValueError("Empty formula string")
            formulas[smiles] = formula
        return cls(
            tuple(
                MoleculeCandidate(id=smiles, formula=formula, smiles=smiles)
                for smiles, formula in formulas.items()
            )
        )

    @property
    def formulas(self) -> Mapping[str, HillFormula]:
        """
        Candidate identifier to molecular formula.

        :return: Read-only mapping of IDs to formula objects.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models.molecule import MoleculeLibrary
            >>> molecules = MoleculeLibrary.from_formulas({"water": "H2O"})
            >>> molecules.formulas["water"].to_hill()
            'H2O'
        """
        return self._formulas

    @property
    def structures(self) -> Mapping[str, str]:
        """
        Candidate identifier to canonical SMILES for structured candidates.

        :return: Read-only mapping of structured candidate IDs to SMILES.

        **Example**

        .. code-block:: pycon

            >>> from syndoku.models.molecule import MoleculeLibrary
            >>> molecules = MoleculeLibrary.from_smiles(["CCO"])
            >>> molecules.structures["CCO"]
            'CCO'
        """
        return self._structures

    def __getitem__(self, candidate_id: str) -> MoleculeCandidate:
        return self._by_id[str(candidate_id)]

    def __iter__(self) -> Iterator[str]:
        return iter(self._by_id)

    def __len__(self) -> int:
        return len(self._by_id)


__all__ = ["MoleculeCandidate", "MoleculeLibrary"]
