from __future__ import annotations
from typing import Mapping, Optional, Union, Iterable, Tuple
from .formula import HillFormula, parse_hill


class Pool(dict):
    """
    Pool of named candidate formulas.

    Behaves like a `dict[str, HillFormula]`. The constructor accepts an optional
    mapping whose values may be either `HillFormula` instances **or** formula
    strings parseable by `parse_hill()`.

    :param mapping: Optional mapping from pool name -> formula (string or HillFormula).
    :type mapping: Optional[Mapping[str, Union[str, HillFormula]]]
    """

    def __init__(
        self, mapping: Optional[Mapping[str, Union[str, HillFormula]]] = None
    ) -> None:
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
    ) -> "Pool":
        """
        Build a Pool from either:
          - a mapping: name -> (HillFormula or formula string)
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

            >>> Pool.parse(["C2H2", "C2H4", "H2"])
            Pool({C2H2=HillFormula(...), C2H4=HillFormula(...), H2=HillFormula(...)})

            >>> Pool.parse({"C2H2": "C2H2", "B": HillFormula(elements={'H': 2}, charge=None)})
            Pool({C2H2=HillFormula(...), B=HillFormula(...)})

            >>> Pool.parse([("A", "C6H6"), ("B", HillFormula(...))])
            Pool({A=HillFormula(...), B=HillFormula(...)})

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
