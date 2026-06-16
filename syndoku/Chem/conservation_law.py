from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from functools import reduce
from math import gcd
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import sympy as sp
except Exception:
    sp = None  


@dataclass(frozen=True)
class Isomer:
    """
    Network-implied isomer constraint.

    Meaning:
        F(a) = F(b)
    """

    a: str
    b: str


@dataclass(frozen=True)
class Oligomer:
    """
    Network-implied oligomer constraint.

    Meaning:
        F(product) = multiplicity * F(monomer)
    """

    monomer: str
    product: str
    multiplicity: int


@dataclass(frozen=True)
class ConservationLaw:
    """
    Conservation-law summary inferred from the left nullspace.

    basis stores the left-nullspace basis vectors. Each basis vector has one
    coordinate per species in `species`.
    """

    species: Tuple[str, ...]
    basis: Tuple[Tuple[Fraction, ...], ...]
    isomers: Tuple[Isomer, ...] = field(default_factory=tuple)
    oligomers: Tuple[Oligomer, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, object]:
        return {
            "species": list(self.species),
            "basis": [[x for x in row] for row in self.basis],
            "isomers": [iso.__dict__ for iso in self.isomers],
            "oligomers": [oligo.__dict__ for oligo in self.oligomers],
        }


class ConservationLawFinder:
    """
    Find obligatory isomers and oligomers from the left nullspace.

    Let S be the stoichiometric matrix with shape:

        n_species x n_reactions

    A conserved quantity z satisfies:

        z^T S = 0

    Equivalently:

        S.T z = 0

    Therefore we compute nullspace(S.T). If two species have identical
    coordinates in every nullspace basis vector, they are obligatory isomers.
    If one species has coordinates exactly n times another species, it is an
    obligatory n-oligomer.
    """

    @staticmethod
    def _reaction_sequence(reactions: Any) -> Tuple[Any, ...]:
        if hasattr(reactions, "reactions"):
            return tuple(reactions.reactions)

        return tuple(reactions)

    @staticmethod
    def _to_fraction(value: Any) -> Fraction:
        if hasattr(value, "p") and hasattr(value, "q"):
            return Fraction(int(value.p), int(value.q))

        return Fraction(value)

    @classmethod
    def _normalize_vector(cls, vec: Sequence[Any]) -> Tuple[Fraction, ...]:
        vals = [cls._to_fraction(x) for x in vec]

        den_lcm = 1
        for value in vals:
            den_lcm = den_lcm * value.denominator // gcd(
                den_lcm,
                value.denominator,
            )

        ints = [int(value * den_lcm) for value in vals]

        g = reduce(gcd, (abs(x) for x in ints if x != 0), 0) or 1
        ints = [x // g for x in ints]

        # deterministic sign
        for x in ints:
            if x != 0:
                if x < 0:
                    ints = [-y for y in ints]
                break

        return tuple(Fraction(x, 1) for x in ints)

    @staticmethod
    def _column_ratio(
        x: Tuple[Fraction, ...],
        y: Tuple[Fraction, ...],
    ) -> Optional[Fraction]:
        """
        Return r if y = r * x component-wise.
        Return None otherwise.
        """

        ratio: Optional[Fraction] = None

        for a, b in zip(x, y):
            if a == 0 and b == 0:
                continue

            if a == 0 and b != 0:
                return None

            r = b / a

            if ratio is None:
                ratio = r
            elif ratio != r:
                return None

        return ratio

    @classmethod
    def left_nullspace_basis(
        cls,
        reactions: Any,
        species: Sequence[str],
    ) -> Tuple[Tuple[Fraction, ...], ...]:
        if sp is None:
            raise ImportError(
                "ConservationLawFinder requires sympy. "
                "Install it with: pip install sympy"
            )

        if hasattr(reactions, "stoichiometric_matrix"):
            S = reactions.stoichiometric_matrix(species_order=species)
        else:
            from .reaction import ReactionNetwork

            network = ReactionNetwork.from_rxn(cls._reaction_sequence(reactions))
            S = network.stoichiometric_matrix(species_order=species)

        raw_basis = sp.Matrix(S).T.nullspace()

        basis = tuple(
            cls._normalize_vector(vec)
            for vec in raw_basis
        )

        return tuple(sorted(basis))

    @classmethod
    def from_problem(
        cls,
        problem: Any,
        *,
        max_multiplicity: int = 12,
    ) -> ConservationLaw:
        return cls.find(
            reactions=problem.reactions,
            species=tuple(problem.letters),
            max_multiplicity=max_multiplicity,
        )

    @classmethod
    def find(
        cls,
        reactions: Any,
        *,
        species: Sequence[str],
        max_multiplicity: int = 12,
    ) -> ConservationLaw:
        species = tuple(str(x) for x in species)
        basis = cls.left_nullspace_basis(reactions, species)

        if not basis:
            return ConservationLaw(
                species=species,
                basis=tuple(),
            )

        coords: Dict[str, Tuple[Fraction, ...]] = {
            letter: tuple(row[i] for row in basis)
            for i, letter in enumerate(species)
        }

        isomers: List[Isomer] = []
        oligomers: Dict[Tuple[str, str, int], Oligomer] = {}

        for i, a in enumerate(species):
            ca = coords[a]

            if all(v == 0 for v in ca):
                continue

            for b in species[i + 1:]:
                cb = coords[b]

                if all(v == 0 for v in cb):
                    continue

                # cb = r * ca
                r = cls._column_ratio(ca, cb)

                if r is None or r <= 0:
                    continue

                if r == 1:
                    isomers.append(Isomer(a=a, b=b))
                    continue

                # b = n * a
                if (
                    r.denominator == 1
                    and 1 < r.numerator <= max_multiplicity
                ):
                    n = int(r.numerator)
                    oligomers[(a, b, n)] = Oligomer(
                        monomer=a,
                        product=b,
                        multiplicity=n,
                    )
                    continue

                # a = n * b
                inv = Fraction(1, 1) / r

                if (
                    inv.denominator == 1
                    and 1 < inv.numerator <= max_multiplicity
                ):
                    n = int(inv.numerator)
                    oligomers[(b, a, n)] = Oligomer(
                        monomer=b,
                        product=a,
                        multiplicity=n,
                    )

        return ConservationLaw(
            species=species,
            basis=basis,
            isomers=tuple(sorted(isomers, key=lambda x: (x.a, x.b))),
            oligomers=tuple(oligomers[key] for key in sorted(oligomers)),
        )