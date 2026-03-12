from __future__ import annotations

from typing import Dict, Mapping, Optional, Any, List, Tuple

from .formula import HillFormula


def element_counts(obj: Any) -> Dict[str, int]:
    """
    Convert a formula-like object into a normalized element-count dictionary.

    This helper accepts either a :class:`HillFormula`-like object or a plain
    mapping from element symbols to integer counts, and returns a canonical
    ``dict[str, int]`` with all zero-valued entries removed.

    Supported inputs include:

    - objects exposing a ``to_dict()`` method
    - objects exposing an ``elements`` attribute
    - plain mappings such as ``{"C": 6, "H": 6}``

    :param obj: Formula-like object or mapping of element counts.
    :type obj: Any
    :return: Normalized element-count dictionary.
    :rtype: Dict[str, int]
    :raises TypeError: If ``obj`` is not ``None``, not a mapping, and does not
        expose either ``to_dict()`` or ``elements``.

    **Example**

    .. code-block:: python

        >>> element_counts({"C": 2, "H": 4, "O": 0})
        {'C': 2, 'H': 4}
    """
    if obj is None:
        return {}

    if hasattr(obj, "to_dict"):
        raw = obj.to_dict()
        return {str(k): int(v) for k, v in raw.items() if int(v) != 0}

    if hasattr(obj, "elements"):
        raw = obj.elements
        return {str(k): int(v) for k, v in raw.items() if int(v) != 0}

    if isinstance(obj, Mapping):
        return {str(k): int(v) for k, v in obj.items() if int(v) != 0}

    raise TypeError(
        "Unsupported formula object: expected HillFormula-like object or mapping"
    )


def counts_to_key(
    counts: Mapping[str, int], element_order: List[str]
) -> Tuple[int, ...]:
    """
    Convert an element-count mapping into a fixed-order tuple key.

    This is useful for hashing, indexing, or comparing formulas under a shared
    element ordering.

    :param counts: Element-count mapping.
    :type counts: Mapping[str, int]
    :param element_order: Ordered list of element symbols that defines the tuple
        layout.
    :type element_order: List[str]
    :return: Tuple of counts in the given element order.
    :rtype: Tuple[int, ...]

    **Example**

    .. code-block:: python

        >>> counts_to_key({"C": 2, "H": 4}, ["C", "H", "O"])
        (2, 4, 0)
    """
    return tuple(int(counts.get(el, 0)) for el in element_order)


def scale_counts(counts: Mapping[str, int], n: int) -> Dict[str, int]:
    """
    Multiply an element-count mapping by an integer factor.

    Zero-valued entries in the result are removed.

    :param counts: Element-count mapping.
    :type counts: Mapping[str, int]
    :param n: Integer scale factor.
    :type n: int
    :return: Scaled element-count dictionary.
    :rtype: Dict[str, int]

    **Example**

    .. code-block:: python

        >>> scale_counts({"C": 2, "H": 4}, 3)
        {'C': 6, 'H': 12}
    """
    return {
        str(el): int(cnt) * int(n)
        for el, cnt in counts.items()
        if int(cnt) * int(n) != 0
    }


def scale_formula(
    a: HillFormula | Mapping[str, int],
    k: int,
) -> Dict[str, int]:
    """
    Multiply a formula-like object by an integer coefficient.

    This is a convenience wrapper around :func:`element_counts` and
    :func:`scale_counts`.

    :param a: Formula-like object or element-count mapping.
    :type a: HillFormula | Mapping[str, int]
    :param k: Integer scale factor.
    :type k: int
    :return: Scaled element-count dictionary.
    :rtype: Dict[str, int]

    **Example**

    .. code-block:: python

        >>> scale_formula({"C": 2, "H": 4}, 2)
        {'C': 4, 'H': 8}
    """
    return scale_counts(element_counts(a), k)


def dominates(
    a: HillFormula | Mapping[str, int],
    b: HillFormula | Mapping[str, int],
) -> bool:
    """
    Test element-wise dominance of one formula over another.

    Formula ``a`` dominates formula ``b`` if, for every element present in
    ``b``, the count in ``a`` is greater than or equal to the count in ``b``.

    :param a: Candidate dominating formula.
    :type a: HillFormula | Mapping[str, int]
    :param b: Candidate dominated formula.
    :type b: HillFormula | Mapping[str, int]
    :return: ``True`` if ``a`` dominates ``b`` element-wise, otherwise
        ``False``.
    :rtype: bool

    **Example**

    .. code-block:: python

        >>> dominates({"C": 6, "H": 6}, {"C": 2, "H": 2})
        True
    """
    da = element_counts(a)
    db = element_counts(b)
    return all(da.get(el, 0) >= n for el, n in db.items())


def equal(
    a: HillFormula | Mapping[str, int],
    b: HillFormula | Mapping[str, int],
) -> bool:
    """
    Compare two formula-like objects for exact element-wise equality.

    Both inputs may be either :class:`HillFormula`-like objects or plain
    element-count mappings. Missing elements are treated as zero after
    normalization.

    :param a: First formula-like object or element-count mapping.
    :type a: HillFormula | Mapping[str, int]
    :param b: Second formula-like object or element-count mapping.
    :type b: HillFormula | Mapping[str, int]
    :return: ``True`` if ``a`` and ``b`` represent the same element counts,
        otherwise ``False``.
    :rtype: bool

    **Example**

    .. code-block:: python

        >>> equal({"C": 2, "H": 4}, {"H": 4, "C": 2})
        True
    """
    da = element_counts(a)
    db = element_counts(b)
    keys = set(da) | set(db)
    return all(int(da.get(k, 0)) == int(db.get(k, 0)) for k in keys)


def add_formula(
    a: HillFormula | Mapping[str, int],
    b: HillFormula | Mapping[str, int],
) -> Dict[str, int]:
    """
    Add two formula-like objects element-wise.

    :param a: First formula-like object or element-count mapping.
    :type a: HillFormula | Mapping[str, int]
    :param b: Second formula-like object or element-count mapping.
    :type b: HillFormula | Mapping[str, int]
    :return: Element-wise sum as a normalized dictionary.
    :rtype: Dict[str, int]

    **Example**

    .. code-block:: python

        >>> add_formula({"C": 2, "H": 4}, {"O": 1})
        {'C': 2, 'H': 4, 'O': 1}
    """
    da = element_counts(a)
    db = element_counts(b)
    out: Dict[str, int] = dict(da)
    for el, n in db.items():
        out[el] = out.get(el, 0) + n
    return {k: v for k, v in out.items() if v != 0}


def subtract_formula(
    a: HillFormula | Mapping[str, int],
    b: HillFormula | Mapping[str, int],
) -> Optional[Dict[str, int]]:
    """
    Subtract one formula-like object from another element-wise.

    The subtraction is valid only if no element count becomes negative. If any
    count would become negative, ``None`` is returned.

    :param a: Minuend formula-like object or element-count mapping.
    :type a: HillFormula | Mapping[str, int]
    :param b: Subtrahend formula-like object or element-count mapping.
    :type b: HillFormula | Mapping[str, int]
    :return: Resulting element-count dictionary if subtraction is valid;
        otherwise ``None``.
    :rtype: Optional[Dict[str, int]]

    **Example**

    .. code-block:: python

        >>> subtract_formula({"C": 6, "H": 6}, {"C": 2, "H": 2})
        {'C': 4, 'H': 4}
    """
    da = element_counts(a)
    db = element_counts(b)
    out: Dict[str, int] = dict(da)

    for el, n in db.items():
        rem = out.get(el, 0) - n
        if rem < 0:
            return None
        if rem == 0:
            out.pop(el, None)
        else:
            out[el] = rem

    return out
