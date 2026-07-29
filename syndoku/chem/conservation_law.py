"""Implementation helpers for :mod:`syndoku.chem.conservation_law`."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from functools import reduce
from math import gcd
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import sympy as sp
except Exception:
    sp = None


@dataclass(frozen=True)
class IOGroup:
    """
    Compressed formula-scale group inferred from a conservation-law ray.

    Every member letter in this group has a molecular formula equal to an
    integer multiple of a shared base formula:

    .. math::

        F(L) = k_L F_0

    where ``k_L`` is the integer level of the letter.

    Same-level members are obligatory isomers. Different-level members are
    related by formula scaling through the same base formula.

    **Example**

    .. code-block:: python

        IOGroup(
            ray=(Fraction(1, 1), Fraction(0, 1)),
            levels=(
                (1, ("A", "B")),
                (2, ("C", "D")),
                (3, ("E", "F")),
            ),
        )

    This means:

    - ``F(A) = F(B)``
    - ``F(C) = F(D)``
    - ``F(E) = F(F)``
    - ``F(C) = 2F(A)``
    - ``F(E) = 3F(A)``

    :param ray: Primitive conservation-coordinate direction.
    :type ray: Tuple[Fraction, ...]
    :param levels: Tuple of ``(level, members)`` pairs.
    :type levels: Tuple[Tuple[int, Tuple[str, ...]], ...]
    """

    ray: Tuple[Fraction, ...]
    levels: Tuple[Tuple[int, Tuple[str, ...]], ...]

    @property
    def members(self) -> Tuple[str, ...]:
        """
        Return all member letters.

        :return: All letters contained in the group.
        :rtype: Tuple[str, ...]
        """
        return tuple(letter for _, letters in self.levels for letter in letters)

    @property
    def is_pure_isomer_group(self) -> bool:
        """
        Return whether the group has only one scale level.

        If true, all members are obligatory isomers.

        :return: Whether the group has exactly one level.
        :rtype: bool
        """
        return len(self.levels) == 1

    @property
    def has_scale_relations(self) -> bool:
        """
        Return whether the group has multiple scale levels.

        If true, the group contains nontrivial formula-scaling relations.

        :return: Whether the group has more than one level.
        :rtype: bool
        """
        return len(self.levels) > 1

    def to_dict(self) -> Dict[str, object]:
        """
        Convert the group into a serializable dictionary.

        Fractions are represented as strings to avoid JSON serialization
        problems.

        :return: Dictionary representation.
        :rtype: Dict[str, object]
        """
        return {
            "ray": [str(x) for x in self.ray],
            "levels": [
                {
                    "level": int(level),
                    "members": list(members),
                }
                for level, members in self.levels
            ],
        }


@dataclass(frozen=True)
class ConservationLaw:
    """
    Conservation-law summary inferred from the left nullspace.

    The ``basis`` field stores left-nullspace basis vectors. Each vector has one
    coordinate per species in ``species``.

    The ``io_groups`` field stores compressed formula-scaling relations.
    Same-level members are isomers; cross-level members are formula multiples.

    :param species: Species order used by the nullspace basis.
    :type species: Tuple[str, ...]
    :param basis: Left-nullspace basis vectors.
    :type basis: Tuple[Tuple[Fraction, ...], ...]
    :param io_groups: Compressed formula-scale groups.
    :type io_groups: Tuple[IOGroup, ...]
    """

    species: Tuple[str, ...]
    basis: Tuple[Tuple[Fraction, ...], ...]
    io_groups: Tuple[IOGroup, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, object]:
        """
        Convert the conservation-law result into a serializable dictionary.

        Fractions are represented as strings to avoid JSON serialization
        problems.

        :return: Dictionary representation.
        :rtype: Dict[str, object]
        """
        return {
            "species": list(self.species),
            "basis": [[str(x) for x in row] for row in self.basis],
            "io_groups": [group.to_dict() for group in self.io_groups],
        }


class ConservationLawFinder:
    """
    Find compressed formula-scale groups from the left nullspace.

    Let ``S`` be the stoichiometric matrix with shape:

    .. code-block:: text

        n_species x n_reactions

    A conserved quantity ``z`` satisfies:

    .. math::

        z^T S = 0

    Equivalently:

    .. math::

        S^T z = 0

    Therefore this finder computes ``nullspace(S.T)``.

    For each species, we read its coordinate vector across all nullspace basis
    vectors. Species whose coordinate vectors lie on the same positive
    primitive ray are grouped together.

    If a species coordinate is:

    .. code-block:: python

        coord(A) = 1 * ray
        coord(C) = 2 * ray
        coord(E) = 3 * ray

    then the group means:

    .. code-block:: python

        F(A) = 1 * base_formula
        F(C) = 2 * base_formula
        F(E) = 3 * base_formula
    """

    @staticmethod
    def _reaction_sequence(reactions: Any) -> Tuple[Any, ...]:
        """
        Normalize a reaction container into a tuple of reactions.

        :param reactions: ReactionNetwork-like object or iterable of reactions.
        :type reactions: Any
        :return: Tuple of reaction objects.
        :rtype: Tuple[Any, ...]
        """
        if hasattr(reactions, "reactions"):
            return tuple(reactions.reactions)

        return tuple(reactions)

    @staticmethod
    def _to_fraction(value: Any) -> Fraction:
        """
        Convert a SymPy number or Python number into :class:`Fraction`.

        :param value: Numeric value.
        :type value: Any
        :return: Exact fraction.
        :rtype: Fraction
        """
        if hasattr(value, "p") and hasattr(value, "q"):
            return Fraction(int(value.p), int(value.q))

        return Fraction(value)

    @classmethod
    def _normalize_vector(cls, vec: Sequence[Any]) -> Tuple[Fraction, ...]:
        """
        Normalize a nullspace vector into a deterministic integer vector.

        The normalization performs:

        1. conversion to exact fractions
        2. denominator clearing
        3. gcd reduction
        4. deterministic sign choice

        :param vec: SymPy vector or sequence of numeric values.
        :type vec: Sequence[Any]
        :return: Normalized vector as fractions with denominator 1.
        :rtype: Tuple[Fraction, ...]
        """
        vals = [cls._to_fraction(x) for x in vec]

        den_lcm = 1
        for value in vals:
            den_lcm = (
                den_lcm
                * value.denominator
                // gcd(
                    den_lcm,
                    value.denominator,
                )
            )

        ints = [int(value * den_lcm) for value in vals]

        g = reduce(gcd, (abs(x) for x in ints if x != 0), 0) or 1
        ints = [x // g for x in ints]

        for x in ints:
            if x != 0:
                if x < 0:
                    ints = [-y for y in ints]
                break

        return tuple(Fraction(x, 1) for x in ints)

    @classmethod
    def _oriented_primitive_ray(
        cls,
        coord: Tuple[Fraction, ...],
    ) -> Optional[Tuple[Tuple[Fraction, ...], Fraction]]:
        """
        Convert a coordinate vector into ``(ray, scale)``.

        The ray retains its orientation, so coordinate vectors on opposite rays
        remain distinct.  The positive scale is normalized only after all
        members of a ray have been collected; this makes IO-group levels
        independent of the arbitrary nullspace basis and species ordering.

        **Example**

        .. code-block:: python

            coord = (Fraction(-2, 3), Fraction(-4, 3))
            returns ((Fraction(-1, 1), Fraction(-2, 1)), Fraction(2, 3))

        :param coord: Species coordinate vector across the nullspace basis.
        :type coord: Tuple[Fraction, ...]
        :return: ``(oriented_primitive_ray, scale)`` or ``None``.
        :rtype: Optional[Tuple[Tuple[Fraction, ...], Fraction]]
        """
        if all(x == 0 for x in coord):
            return None

        den_lcm = 1
        for value in coord:
            den_lcm = (
                den_lcm
                * value.denominator
                // gcd(
                    den_lcm,
                    value.denominator,
                )
            )

        ints = [int(value * den_lcm) for value in coord]

        g = reduce(gcd, (abs(x) for x in ints if x != 0), 0) or 1

        ray_ints = [x // g for x in ints]
        ray = tuple(Fraction(x, 1) for x in ray_ints)
        scale = Fraction(g, den_lcm)

        return ray, scale

    @classmethod
    def left_nullspace_basis(
        cls,
        reactions: Any,
        species: Sequence[str],
    ) -> Tuple[Tuple[Fraction, ...], ...]:
        """
        Compute the normalized left-nullspace basis of a reaction network.

        :param reactions: ReactionNetwork-like object or iterable of reactions.
        :type reactions: Any
        :param species: Species order.
        :type species: Sequence[str]
        :return: Tuple of normalized nullspace basis vectors.
        :rtype: Tuple[Tuple[Fraction, ...], ...]
        :raises ImportError: If SymPy is unavailable.
        """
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

        basis = tuple(cls._normalize_vector(vec) for vec in raw_basis)

        return tuple(sorted(basis))

    @classmethod
    def from_problem(
        cls,
        problem: Any,
        *,
        max_level: int = 12,
    ) -> ConservationLaw:
        """
        Build a conservation-law summary from a problem object.

        :param problem: Problem-like object exposing ``reactions`` and
            ``letters``.
        :type problem: Any
        :param max_level: Maximum accepted formula-scale level.
        :type max_level: int
        :return: Conservation-law summary.
        :rtype: ConservationLaw
        """
        return cls.find(
            reactions=problem.reactions,
            species=tuple(problem.letters),
            max_level=max_level,
        )

    @classmethod
    def find(
        cls,
        reactions: Any,
        *,
        species: Sequence[str],
        max_level: int = 12,
    ) -> ConservationLaw:
        """
        Find compressed formula-scale groups.

        Species are grouped by oriented primitive nullspace ray. Positive
        proportional coordinates share a group; coordinates on opposite rays
        remain separate. Member scales are reduced together to relatively
        prime integer levels, making the result invariant to species ordering
        and the particular nullspace basis returned by SymPy.

        Groups with at least two total members are returned. This includes:

        - pure isomer groups, such as ``level 1: A, B``
        - mixed scale groups, such as ``level 1: A`` and ``level 2: C``

        :param reactions: ReactionNetwork-like object or iterable of reactions.
        :type reactions: Any
        :param species: Species order.
        :type species: Sequence[str]
        :param max_level: Maximum accepted formula-scale level.
        :type max_level: int
        :return: Conservation-law summary.
        :rtype: ConservationLaw
        """
        species = tuple(str(x) for x in species)
        basis = cls.left_nullspace_basis(reactions, species)

        if not basis:
            return ConservationLaw(
                species=species,
                basis=tuple(),
                io_groups=tuple(),
            )

        coords: Dict[str, Tuple[Fraction, ...]] = {
            letter: tuple(row[i] for row in basis) for i, letter in enumerate(species)
        }

        grouped: Dict[Tuple[Fraction, ...], List[Tuple[str, Fraction]]] = {}

        for letter in species:
            coord = coords[letter]
            ray_scale = cls._oriented_primitive_ray(coord)

            if ray_scale is None:
                continue

            ray, scale = ray_scale
            grouped.setdefault(ray, []).append((letter, scale))

        io_groups: List[IOGroup] = []

        for ray, scaled_members in grouped.items():
            # A nullspace basis change can multiply every coordinate on one ray
            # by a common rational factor. Convert the collected scales to the
            # smallest relatively-prime integer levels before applying
            # ``max_level``.
            scale_den_lcm = 1
            for _, scale in scaled_members:
                scale_den_lcm = (
                    scale_den_lcm
                    * scale.denominator
                    // gcd(
                        scale_den_lcm,
                        scale.denominator,
                    )
                )

            integer_scales = [int(scale * scale_den_lcm) for _, scale in scaled_members]
            scale_gcd = reduce(gcd, integer_scales, 0) or 1

            by_level: Dict[int, List[str]] = {}
            for (letter, _), integer_scale in zip(
                scaled_members,
                integer_scales,
            ):
                level = integer_scale // scale_gcd
                if 1 <= level <= int(max_level):
                    by_level.setdefault(level, []).append(letter)

            total_members = sum(len(members) for members in by_level.values())

            if total_members < 2:
                continue

            levels = tuple(
                (
                    int(level),
                    tuple(sorted(members)),
                )
                for level, members in sorted(by_level.items())
                if members
            )

            io_groups.append(
                IOGroup(
                    ray=ray,
                    levels=levels,
                )
            )

        return ConservationLaw(
            species=species,
            basis=basis,
            io_groups=tuple(
                sorted(
                    io_groups,
                    key=lambda group: (
                        group.ray,
                        group.levels,
                    ),
                )
            ),
        )
