"""Candidate-molecule models used by realizability problems."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Optional, Union

from ..chem.formula import HillFormula
from ..chem.pool import FormulaPool, StructurePool


@dataclass(frozen=True, slots=True)
class MoleculeCandidate:
    """One candidate molecule that may realize an abstract entity."""

    id: str
    formula: HillFormula
    smiles: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", str(self.id))
        if self.smiles is not None:
            object.__setattr__(self, "smiles", str(self.smiles))


@dataclass(frozen=True, slots=True)
class MoleculeLibrary(Mapping[str, MoleculeCandidate]):
    """Immutable, identifier-indexed library of candidate molecules."""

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
        return cls(tuple())

    @classmethod
    def from_formulas(
        cls,
        formulas: Union[
            Mapping[str, Union[str, HillFormula]],
            Iterable[Union[str, tuple[str, Union[str, HillFormula]]]],
        ],
    ) -> "MoleculeLibrary":
        pool = FormulaPool.parse(formulas)
        return cls(
            tuple(
                MoleculeCandidate(id=candidate_id, formula=formula)
                for candidate_id, formula in pool.items()
            )
        )

    @classmethod
    def from_smiles(
        cls,
        structures: Iterable[str],
        *,
        strict: bool = True,
    ) -> "MoleculeLibrary":
        structure_pool = StructurePool.s2h(structures, strict=strict)
        formula_pool = structure_pool.to_fpool(key="smiles")
        return cls(
            tuple(
                MoleculeCandidate(
                    id=smiles,
                    formula=formula_pool[smiles],
                    smiles=smiles,
                )
                for smiles in structure_pool
            )
        )

    @property
    def formulas(self) -> Mapping[str, HillFormula]:
        """Candidate identifier to molecular formula."""
        return self._formulas

    @property
    def structures(self) -> Mapping[str, str]:
        """Candidate identifier to canonical SMILES for structured candidates."""
        return self._structures

    def __getitem__(self, candidate_id: str) -> MoleculeCandidate:
        return self._by_id[str(candidate_id)]

    def __iter__(self) -> Iterator[str]:
        return iter(self._by_id)

    def __len__(self) -> int:
        return len(self._by_id)


__all__ = ["MoleculeCandidate", "MoleculeLibrary"]
