"""Implementation helpers for :mod:`syndoku.chem.pool`."""

from __future__ import annotations
from typing import Mapping, Optional, Union, Iterable, Tuple
from .formula import HillFormula, parse_hill
from .utils import canonicalize_smiles


class FormulaPool(dict):
    """
    Pool of named candidate formulas.

    Behaves like a `dict[str, HillFormula]`. The constructor accepts an optional
    mapping whose values may be either `HillFormula` instances **or** formula
    strings parseable by `parse_hill()`.

    :param mapping: Optional mapping from pool name -> HillFormula.
    :type mapping: Optional[Mapping[str, HillFormula]]
    """

    def __init__(self, mapping: Optional[Mapping[str, HillFormula]] = None) -> None:
        """Initialize the instance.

        :param mapping: Value for ``mapping``.
        :type mapping: Optional[Mapping[str, HillFormula]]
        :return: Result of the operation.
        :rtype: None
        """
        super().__init__()
        if mapping:
            for k, v in mapping.items():
                key = str(k)
                if not isinstance(v, HillFormula):
                    raise TypeError(
                        "Pool.__init__ expects mapping values to be HillFormula instances. "
                        "If you have formula strings, use Pool.parse(...) instead."
                    )
                self[key] = v

    @classmethod
    def parse(
        cls,
        items: Union[
            Mapping[str, Union[str, HillFormula]],
            Iterable[Union[str, Tuple[str, Union[str, HillFormula]]]],
        ],
    ) -> "FormulaPool":
        """
        Build a FormulaPool from either:
          - a mapping: formula strings -> HillFormula
          - an iterable of formula strings (e.g., ["C2H2", "C2H4", "H2"])
          - an iterable of (name, formula) pairs, where formula is a string or HillFormula

        Behavior:
        - If `items` is a mapping, keys are used as pool keys and values are parsed
          if they are strings.
        - If `items` is an iterable of strings, each string is used both as the key
          and parsed value (so key == formula string).
        - If `items` is an iterable of (name, formula) pairs, the provided name is used
          as the key and the formula (string or HillFormula) is parsed as necessary.


        **Example**

        .. code-block:: python

            >>> FormulaPool.parse(["C2H2", "C2H4", "H2"])
            FormulaPool({
                'C2H2'=HillFormula(...),
                'C2H4'=HillFormula(...),
                'H2'=HillFormula(...),
            })

            >>> FormulaPool.parse({
            ...     "C2H2": "C2H2",
            ...     "B": HillFormula(elements={'H': 2}, charge=None),
            ... })
            FormulaPool({C2H2=HillFormula(...), B=HillFormula(...)})

            >>> FormulaPool.parse([("A", "C6H6"), ("B", HillFormula(...))])
            FormulaPool({A=HillFormula(...), B=HillFormula(...)})

        :param items: Mapping/iterable to create the pool from.
        :type items: Union[Mapping[str, Union[str, HillFormula]],
            Iterable[Union[str, Tuple[str, Union[str, HillFormula]]]]]
        :return: New FormulaPool instance.
        :rtype: FormulaPool
        """
        pool = cls()

        # If it's a mapping, iterate items and parse any string values
        if isinstance(items, Mapping):
            for k, v in items.items():
                key = str(k)
                if isinstance(v, HillFormula):
                    pool[key] = v
                else:
                    pool[key] = parse_hill(str(v))
            return pool

        # Otherwise treat as an iterable
        for entry in items:
            # entry can be a plain string "C2H2"
            if isinstance(entry, str):
                key = str(entry)
                pool[key] = parse_hill(entry)
                continue

            # bare HillFormula object
            if isinstance(entry, HillFormula):
                # use HillFormula.to_hill() to compute key
                try:
                    key = entry.to_hill()
                except Exception as exc:
                    raise TypeError(
                        "Failed to call HillFormula.to_hill() on provided object."
                    ) from exc

                if not key:
                    raise ValueError(
                        "Cannot derive key string from HillFormula.to_hill() (empty)."
                    )
                pool[key] = entry
                continue

            # or a (name, formula) pair
            if isinstance(entry, (tuple, list)) and len(entry) == 2:
                name, formula = entry
                key = str(name)
                if isinstance(formula, HillFormula):
                    pool[key] = formula
                else:
                    pool[key] = parse_hill(str(formula))
                continue

            raise TypeError(
                "When calling Pool.parse with an iterable, each item must be either "
                "a formula string (e.g. 'C2H2') or a (name, formula) pair."
            )

        return pool


class StructurePool(dict):
    """
    Pool of named candidate structures.

    Behaves like a ``dict[str, str]`` mapping **canonical SMILES -> hill-string**.

    :param mapping: Optional mapping from SMILES -> hill-string.
    :type mapping: Optional[Mapping[str, str]]
    """

    def __init__(
        self,
        mapping: Optional[Mapping[str, str]] = None,
    ) -> None:
        """Initialize the instance.

        :param mapping: Value for ``mapping``.
        :type mapping: Optional[Mapping[str, str]]
        :return: Result of the operation.
        :rtype: None
        """
        super().__init__()
        if mapping:
            for k, v in mapping.items():
                if isinstance(v, str):
                    self[str(k)] = v
                else:
                    raise TypeError(
                        "StructurePool.__init__ expects values to be hill-strings."
                    )

    def __setitem__(self, smiles: str, hill: str) -> None:
        """
        Store structures using canonical SMILES as keys.
        """
        canonical_smiles = canonicalize_smiles(str(smiles))
        super().__setitem__(canonical_smiles, hill)

    @classmethod
    def s2h(cls, items: Iterable[str], strict: bool = False) -> "StructurePool":
        """
        Convert an iterable of SMILES to a :class:`StructurePool` mapping
        ``canonical SMILES -> hill-string`` using :meth:`HillFormula.s2h`
        with components summed.

        :param items: Iterable of SMILES strings.
        :type items: Iterable[str]
        :param strict: If True, raise on invalid SMILES; otherwise skip and continue.
        :type strict: bool
        :return: New StructurePool instance.
        :rtype: StructurePool
        """
        pool = cls()

        for entry in items:
            smiles = str(entry)
            canonical_smiles = canonicalize_smiles(smiles)

            try:
                pool[canonical_smiles] = HillFormula.s2h(
                    canonical_smiles,
                    sum_comp=True,
                )
            except Exception:
                if strict:
                    raise
                continue

        return pool

    def to_fpool(self, key: str = "hill") -> FormulaPool:
        """
        Convert this :class:`StructurePool` into a :class:`FormulaPool`.

        Keys of the resulting :class:`FormulaPool` can be either the canonical
        SMILES or the canonical Hill string.

        :param key: Which key to use in the resulting FormulaPool. One of:
                    ``'smiles'`` or ``'hill'``.
        :type key: str
        :raises ValueError: If ``key`` is invalid or if duplicate keys would be
                            produced when ``key='hill'``.
        :return: New FormulaPool instance.
        :rtype: FormulaPool
        """
        if key not in {"smiles", "hill"}:
            raise ValueError("key must be one of {'smiles', 'hill'}")

        mapping: dict[str, HillFormula] = {}

        for smiles, hill_str in self.items():
            hf = (
                hill_str
                if isinstance(hill_str, HillFormula)
                else parse_hill(str(hill_str))
            )

            out_key = smiles if key == "smiles" else hf.to_hill()

            if out_key in mapping:
                raise ValueError(
                    f"Duplicate key '{out_key}' encountered while building FormulaPool "
                    f"with key='{key}'. Ensure uniqueness or choose key='smiles'."
                )

            mapping[out_key] = hf

        return FormulaPool(mapping)
