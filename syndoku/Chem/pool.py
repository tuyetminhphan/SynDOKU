from __future__ import annotations
from typing import Mapping, Optional, Union

from .formula import HillFormula, parse_hill


class Pool(dict):
    """
    Pool of named candidate formulas.

    Behaves like a `dict[str, HillFormula]`. The constructor accepts an optional
    mapping whose values may be either `HillFormula` instances **or** formula
    strings parseable by `parse_hill()`.

    :param mapping: Optional mapping from pool name -> formula (string or HillFormula).
    :type mapping: Optional[Mapping[str, Union[str, HillFormula]]]

    **Example**

    .. code-block:: python

        >>> from syndoku.Chem.pool import Pool
        >>> mapping = {"A": "C6H6", "B": "C2H2"}
        >>> p = Pool(mapping)
        >>> p
        Pool({A=C6H6, B=C2H2})

    """

    def __init__(
        self, mapping: Optional[Mapping[str, Union[str, HillFormula]]] = None
    ) -> None:
        super().__init__()
        if mapping:
            for k, v in mapping.items():
                # Accept either a pre-built HillFormula or a formula string
                if isinstance(v, HillFormula):
                    self[k] = v
                else:
                    # allow bytes/other str-like via str()
                    self[k] = parse_hill(str(v))

    def __repr__(self) -> str:
        items = ", ".join(f"{k}={v.to_hill()}" for k, v in self.items())
        return f"Pool({{{items}}})"
