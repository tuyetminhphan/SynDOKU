from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, Mapping, Optional

from ..Chem.formula import HillFormula
from ..Domain.domain import Domain
from ..Opt.problem import Problem

logger = logging.getLogger("syndoku.partial_unknown.formula_cache")


class CandidateFormulaCache:
    """
    Formula cache for original and generated candidates.

    Original candidates are read from ``problem.fpool``. Generated candidates are
    interpreted as SMILES and converted once with :meth:`HillFormula.from_smiles`.
    The merged mapping is exposed to formula, mass, and poset pruners through a
    lightweight problem view.

    :param base_fpool: Original candidate formula mapping.
    :type base_fpool: Mapping[str, Any]
    :param unknown_token: Token used for unknown assignments.
    :type unknown_token: str

    **Example**

    .. code-block:: python

        >>> cache = CandidateFormulaCache({"H2": HillFormula.parse("H2")})
        >>> cache.get("H2") is not None
        True
    """

    def __init__(
        self,
        base_fpool: Mapping[str, Any],
        *,
        unknown_token: str = "__UNKNOWN__",
    ) -> None:
        self.base_fpool: Dict[str, Any] = {str(k): v for k, v in base_fpool.items()}
        self.generated_fpool: Dict[str, Any] = {}
        self.unknown_token = str(unknown_token)
        self.hits = 0
        self.misses = 0
        self.failures = 0

    def mapping(self) -> Dict[str, Any]:
        """
        Return a merged formula mapping.

        :return: Mapping containing original and generated formulas.
        :rtype: Dict[str, Any]
        """
        out = dict(self.base_fpool)
        out.update(self.generated_fpool)
        return out

    def get(self, value: str) -> Optional[Any]:
        """
        Look up a formula without trying to create one.

        :param value: Candidate ID.
        :type value: str
        :return: Formula-like object or ``None``.
        :rtype: Optional[Any]
        """
        key = str(value)
        if key in self.base_fpool:
            self.hits += 1
            return self.base_fpool[key]
        if key in self.generated_fpool:
            self.hits += 1
            return self.generated_fpool[key]
        self.misses += 1
        return None

    def ensure(self, value: str) -> Optional[Any]:
        """
        Ensure that a candidate has a cached formula if possible.

        :param value: Candidate ID or generated SMILES.
        :type value: str
        :return: Formula-like object or ``None`` if formula creation failed.
        :rtype: Optional[Any]
        """
        key = str(value)
        if key == self.unknown_token:
            return None
        existing = self.get(key)
        if existing is not None:
            return existing
        try:
            formula = HillFormula.from_smiles(key)
        except Exception:
            self.failures += 1
            logger.debug("could not compute formula for generated candidate %s", key, exc_info=True)
            return None
        self.generated_fpool[key] = formula
        return formula


class ProblemFPoolView:
    """
    Lightweight problem view with an extended ``fpool``.

    :param problem: Original SynDOKU problem.
    :type problem: Problem
    :param fpool: Candidate formula mapping to expose to pruners.
    :type fpool: Mapping[str, Any]
    :param allow_unknown: Whether to append the unknown token in domains.
    :type allow_unknown: bool
    :param unknown_token: Token used for unknown assignments.
    :type unknown_token: str
    """

    def __init__(
        self,
        problem: Problem,
        fpool: Mapping[str, Any],
        *,
        allow_unknown: bool,
        unknown_token: str,
    ) -> None:
        self._problem = problem
        self.fpool: Dict[str, Any] = {str(k): v for k, v in fpool.items()}
        self.allow_unknown = bool(allow_unknown)
        self.unknown_token = str(unknown_token)

    def __getattr__(self, name: str) -> Any:
        """
        Forward missing attributes to the wrapped problem.

        :param name: Attribute name.
        :type name: str
        :return: Attribute value from the wrapped problem.
        :rtype: Any
        """
        return getattr(self._problem, name)

    def domain(self) -> Domain:
        """
        Build a full domain over the extended ``fpool``.

        :return: Domain containing all current candidate IDs for every letter.
        :rtype: Domain
        """
        values = list(self.fpool.keys())
        if self.allow_unknown and self.unknown_token not in values:
            values.append(self.unknown_token)
        return Domain.from_mapping({str(L): values for L in self._problem.letters})

    def domain_from_mapping(self, mapping: Mapping[str, Iterable[str]]) -> Domain:
        """
        Build a :class:`Domain` from an explicit mapping.

        :param mapping: Letter-to-candidates mapping.
        :type mapping: Mapping[str, Iterable[str]]
        :return: Domain instance.
        :rtype: Domain
        """
        return Domain.from_mapping(mapping)
