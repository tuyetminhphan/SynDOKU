from __future__ import annotations
from abc import ABC, abstractmethod
from collections import Counter
import logging
from typing import Any, Iterable, List, Optional, Sequence, Set, Tuple

from synkit.Synthesis.Reactor.syn_reactor import SynReactor

from ..Chem.utils import (
    canonicalize_smiles, 
    canonicalize_many, 
    clean_smiles, 
    standardize_rsmi,
    extract_rule_smirks
)


class ReactionBackend(ABC):
    """
    Backend interface for SynReactor-like rule execution.
    """

    @abstractmethod
    def apply(
        self,
        rule: Any,
        reactants: Sequence[str],
        direction: str = "forward",
    ) -> Set[Tuple[str, ...]]:
        """
        Apply one concrete rule/template to concrete input molecules.

        :param rule: Template-like object or raw SMIRKS string.
        :type rule: Any
        :param reactants: Input molecule SMILES strings.
        :type reactants: Sequence[str]
        :param direction: Reaction direction, either ``"forward"`` or
            ``"reverse"``. Aliases ``"backward"`` and ``"inverse"`` are also
            accepted.
        :type direction: str
        :return: Candidate generated molecule tuples.
        :rtype: Set[Tuple[str, ...]]
        """


class SynReactorBackend:
    """
    Production backend using ``synkit.Synthesis.Reactor.syn_reactor.SynReactor``.

    :param explicit_h: Value passed to SynReactor's ``explicit_h`` argument.
    :type explicit_h: bool
    :param implicit_temp: Value passed to SynReactor's ``implicit_temp``
        argument.
    :type implicit_temp: bool
    :param strategy: Value passed to SynReactor's ``strategy`` argument.
    :type strategy: str
    :param strict: Whether canonicalization should run in strict mode.
    :type strict: bool
    :param suppress_info: Whether to suppress SynReactor INFO logs during
        execution.
    :type suppress_info: bool
    """

    _DIRECTION_ALIASES = {
        "forward": "forward",
        "fwd": "forward",
        "reverse": "reverse",
        "backward": "reverse",
        "backwards": "reverse",
        "inverse": "reverse",
        "invert": "reverse",
    }

    def __init__(
        self,
        *,
        explicit_h: bool = True,
        implicit_temp: bool = False,
        strategy: str = "bt",
        strict: bool = True,
        suppress_info: bool = True,
    ) -> None:
        self.explicit_h = explicit_h
        self.implicit_temp = implicit_temp
        self.strategy = strategy
        self.strict = strict
        self.suppress_info = suppress_info

    def apply(
        self,
        rule: Any,
        reactants: Sequence[str],
        direction: str = "forward",
    ) -> Set[Tuple[str, ...]]:
        """
        Apply a concrete template/rule to concrete input molecules.

        :param rule: SynDOKU Template-like object or raw SMIRKS string.
        :type rule: Any
        :param reactants: Input molecules.
        :type reactants: Sequence[str]
        :param direction: Reaction direction. Accepted values are
            ``"forward"``, ``"reverse"``, ``"backward"``, and ``"invert"``.
        :type direction: str
        :return: Candidate generated output tuples.
        :rtype: Set[Tuple[str, ...]]
        """
        direction = self._normalize_direction(direction)
        rule_smirks = extract_rule_smirks(rule)
        input_tuple = tuple(canonicalize_many(values=reactants, remove_hs=True, clear_atom_maps=True, strict=self.strict))
        substrate = ".".join(input_tuple)
        invert = direction == "reverse"

        if self.suppress_info:
            previous_disable = logging.root.manager.disable
            try:
                logging.disable(logging.INFO)
                reactor = SynReactor(
                    substrate=substrate,
                    template=rule_smirks,
                    invert=invert,
                    explicit_h=self.explicit_h,
                    implicit_temp=self.implicit_temp,
                    strategy=self.strategy,
                )
            finally:
                logging.disable(previous_disable)
        else:
            reactor = SynReactor(
                substrate=substrate,
                template=rule_smirks,
                invert=invert,
                explicit_h=self.explicit_h,
                implicit_temp=self.implicit_temp,
                strategy=self.strategy,
            )

        raw = getattr(reactor, "smarts_list")
        return self._normalize_output(
            raw,
            input_tuple=input_tuple,
            direction=direction,
        )

    @classmethod
    def _normalize_direction(cls, direction: str) -> str:
        """
        Normalize a direction string.

        :param direction: Direction string.
        :type direction: str
        :return: ``"forward"`` or ``"reverse"``.
        :rtype: str
        :raises ValueError: If the direction is unsupported.
        """
        key = str(direction).strip().lower()

        try:
            return cls._DIRECTION_ALIASES[key]
        except KeyError as exc:
            raise ValueError(
                "direction must be one of: 'forward', 'reverse', "
                "'backward', or 'inverse'"
            ) from exc


    # def _canonicalize_molecule(self, value: Any) -> str:
    #     """
    #     Clean and canonicalize one molecule string.

    #     :param value: SMILES-like value.
    #     :type value: Any
    #     :return: Canonical SMILES string.
    #     :rtype: str
    #     """
    #     return canonicalize_smiles(
    #         clean_smiles(value),
    #         remove_aam=True,
    #         ignore_stereo=True,
    #         strict=self.strict,
    #     )

    def _side_to_tuple(self, side: str) -> Optional[Tuple[str, ...]]:
            """
            Convert one reaction side into a tuple of canonical molecules.

            :param side: Dot-separated reaction side.
            :type side: str
            :return: Molecule tuple, or ``None`` if canonicalization fails.
            :rtype: Optional[Tuple[str, ...]]
            """
            # Pre-process to extract and clean individual valid chemical strings
            parts = [part.strip() for part in str(side).split(".") if part.strip()]

            if not parts:
                return None

            try:
                return canonicalize_many(
                    parts,
                    remove_hs=True,
                    clear_atom_maps=True,
                    strict=self.strict
                )
            except Exception:
                return None

    @staticmethod
    def _same_multiset(a: Sequence[str], b: Sequence[str]) -> bool:
        """
        Compare two molecule sequences as multisets.

        :param a: First molecule sequence.
        :type a: Sequence[str]
        :param b: Second molecule sequence.
        :type b: Sequence[str]
        :return: Whether both contain the same molecules with the same counts.
        :rtype: bool
        """
        return Counter(a) == Counter(b)

    def _add_tuple(self, out: Set[Tuple[str, ...]], values: Iterable[Any]) -> None:
        """
        Canonicalize and add one product tuple to an output set.

        :param out: Output set to modify.
        :type out: Set[Tuple[str, ...]]
        :param values: Product-like values.
        :type values: Iterable[Any]
        :return: None.
        :rtype: None
        """
        vals: List[str] = []

        for value in values:
            text = clean_smiles(self._extract_smiles(value))

            if not text:
                continue

            try:
                vals.append(self._canonicalize_molecule(text))
            except Exception:
                return

        if vals:
            out.add(tuple(vals))

    @staticmethod
    def _extract_smiles(obj: Any) -> str:
        """
        Extract a SMILES string from a string or molecule-like object.

        :param obj: SMILES string or molecule-like object.
        :type obj: Any
        :return: SMILES string.
        :rtype: str
        """
        if isinstance(obj, str):
            return obj

        for attr in ("smiles", "canonical_smiles", "smi"):
            if hasattr(obj, attr):
                value = getattr(obj, attr)
                return str(value() if callable(value) else value)

        return str(obj)

    def _extract_output(
        self,
        text: str,
        out: Set[Tuple[str, ...]],
        *,
        input_tuple: Tuple[str, ...],
        direction: str,
    ) -> None:
        """
        Visit one SynReactor reaction/product string and collect outputs.

        :param text: Reaction string or product-side string.
        :type text: str
        :param out: Output set to modify.
        :type out: Set[Tuple[str, ...]]
        :param input_tuple: Normalized input molecules.
        :type input_tuple: Tuple[str, ...]
        :param direction: Normalized direction.
        :type direction: str
        :return: None.
        :rtype: None
        """
        text = str(text).strip()

        if not text:
            return

        if ">>" in text:
            text = standardize_rsmi(
                text,
                remove_aam=True,
                ignore_stereo=True,
            )
            lhs, rhs = text.split(">>", 1)

        elif text.count(">") == 2:
            lhs, _agents, rhs = text.split(">", 2)
            text = standardize_rsmi(
                f"{lhs}>>{rhs}",
                remove_aam=True,
                ignore_stereo=True,
            )
            lhs, rhs = text.split(">>", 1)

        else:
            tup = self._side_to_tuple(text)

            if tup:
                out.add(tup)

            return

        lhs_tuple = self._side_to_tuple(lhs)
        rhs_tuple = self._side_to_tuple(rhs)

        if lhs_tuple is not None and self._same_multiset(lhs_tuple, input_tuple):
            if rhs_tuple:
                out.add(rhs_tuple)
            return

        if rhs_tuple is not None and self._same_multiset(rhs_tuple, input_tuple):
            if lhs_tuple:
                out.add(lhs_tuple)
            return

        if direction == "forward":
            if rhs_tuple:
                out.add(rhs_tuple)
        else:
            if lhs_tuple:
                out.add(lhs_tuple)

    def _normalize_output(
        self,
        raw: Any,
        *,
        input_tuple: Tuple[str, ...],
        direction: str,
    ) -> Set[Tuple[str, ...]]:
        """
        Normalize SynReactor-like returns to candidate output tuples.

        Handles:

        - ``reactor.smarts_list`` list of reaction strings;
        - a single reaction string;
        - a product-side string such as ``"A.B"``;
        - tuples/lists of product strings;
        - dict/object containers with product/output/smiles fields.

        :param raw: Raw SynReactor-like output.
        :type raw: Any
        :param input_tuple: Normalized input molecules.
        :type input_tuple: Tuple[str, ...]
        :param direction: Normalized direction.
        :type direction: str
        :return: Candidate output tuples.
        :rtype: Set[Tuple[str, ...]]
        """
        out: Set[Tuple[str, ...]] = set()

        def visit(obj: Any) -> None:
            if obj is None:
                return

            if isinstance(obj, str):
                self._extract_output(
                    obj,
                    out,
                    input_tuple=input_tuple,
                    direction=direction,
                )
                return

            if isinstance(obj, dict):
                for key in (
                    "products",
                    "product",
                    "rhs",
                    "outputs",
                    "out",
                    "product_smiles",
                    "smiles",
                    "smarts_list",
                ):
                    if key in obj:
                        visit(obj[key])
                        return

                for value in obj.values():
                    visit(value)

                return

            for attr in (
                "products",
                "product",
                "rhs",
                "outputs",
                "out",
                "product_smiles",
                "smiles",
                "smarts_list",
            ):
                if hasattr(obj, attr):
                    visit(getattr(obj, attr))
                    return

            if isinstance(obj, (list, tuple, set)):
                if not obj:
                    return

                if all(isinstance(x, str) for x in obj):
                    if any((">>" in x) or (x.count(">") == 2) for x in obj):
                        for item in obj:
                            visit(item)
                    else:
                        self._add_tuple(out, obj)

                    return

                if isinstance(obj, tuple) and not any(
                    isinstance(x, (list, tuple, set, dict)) for x in obj
                ):
                    self._add_tuple(out, obj)
                    return

                for item in obj:
                    visit(item)

                return

            self._add_tuple(out, [obj])

        visit(raw)
        return out