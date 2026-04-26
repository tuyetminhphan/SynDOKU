from __future__ import annotations

"""SynReactor-only execution backend.

PartialUnk does not implement reaction chemistry itself.  The solver only
decides *when* an abstract reaction side is complete and *which* rule/input
tuple should be tested.  The molecular transformation is delegated to
``synkit.Synthesis.Reactor.syn_reactor.SynReactor``.

Expected SynKit usage
---------------------

Forward::

    SynReactor(
        substrate="A.B",
        template=rule_smirks,
        invert=False,
        explicit_h=True,
        strategy="bt",
    ).smarts_list

Backward/inverse::

    SynReactor(
        substrate="P.Q",
        template=rule_smirks,
        invert=True,
        explicit_h=False,
        strategy="comp",
    ).smarts_list

SynReactor returns reaction SMILES/SMARTS strings, often with atom maps.  This
backend standardizes them with ``synkit.Chem.Reaction.standardize.Standardize``
when available, removes atom maps, then extracts the side that is not the input
substrate as the generated output tuple.

There is intentionally no hard-coded demo chemistry and no RDKit reaction
execution fallback in this file.  RDKit may be used for canonicalization and
atom-map cleanup, but never to apply rules.
"""

from abc import ABC, abstractmethod
from collections import Counter
import logging
import importlib
from typing import Any, Callable, Iterable, List, Optional, Sequence, Set, Tuple

from rdkit import Chem

from .chem import canonical_smiles, clean_smiles
from .model import RuleSpec


class ReactionBackend(ABC):
    """Backend interface for SynReactor-like rule execution."""

    @abstractmethod
    def apply(self, rule: RuleSpec, reactants: Sequence[str], direction: str = "forward") -> Set[Tuple[str, ...]]:
        """Apply one concrete rule to concrete input molecules."""


class SynReactorBackend(ReactionBackend):
    """Production backend using ``synkit.Synthesis.Reactor.syn_reactor.SynReactor``.

    Parameters
    ----------
    executor:
        Optional callable for tests or custom wrappers.  If supplied, every
        reaction call is delegated to ``executor(rule_smirks, reactants,
        direction)``.  The executor should return SynReactor-like results:
        reaction SMILES strings, product strings, or tuples/lists of product
        strings.
    synreactor_cls:
        Optional SynReactor class.  If omitted, the backend imports
        ``synkit.Synthesis.Reactor.syn_reactor.SynReactor`` lazily.
    standardizer:
        Optional Standardize instance.  If omitted, the backend imports
        ``synkit.Chem.Reaction.standardize.Standardize`` lazily when possible.
    canonicalize_output:
        Canonicalize generated molecules before returning them.
    canonicalize_input:
        Canonicalize input molecules before constructing the SynReactor
        substrate.  For most SynKit workflows this is fine; set to False if
        your SynReactor templates are sensitive to the exact input spelling.
    explicit_h_forward, explicit_h_reverse:
        Values passed to SynReactor for forward and inverse calls.
    strategy_forward, strategy_reverse:
        Values passed to SynReactor for forward and inverse calls.
    remove_aam:
        Remove atom mapping from SynReactor outputs.
    strict:
        If True, invalid generated molecules are dropped.  If False, invalid
        strings are returned as-is.
    suppress_synreactor_info:
        SynReactor can emit many INFO messages such as "0 mapping(s)
        discovered" during search.  When True, temporarily suppress INFO-level
        and lower logging only while the SynReactor call runs.
    """

    SYNREACTOR_IMPORT = "synkit.Synthesis.Reactor.syn_reactor"
    STANDARDIZE_IMPORT = "synkit.Chem.Reaction.standardize"

    def __init__(
        self,
        *,
        executor: Optional[Callable[[str, Tuple[str, ...], str], Any]] = None,
        synreactor_cls: Any = None,
        standardizer: Any = None,
        canonicalize_output: bool = True,
        canonicalize_input: bool = True,
        explicit_h_forward: bool = True,
        explicit_h_reverse: bool = False,
        strategy_forward: str = "bt",
        strategy_reverse: str = "comp",
        remove_aam: bool = True,
        use_standardize: bool = True,
        strict: bool = True,
        suppress_synreactor_info: bool = True,
    ) -> None:
        self.executor = executor
        self._synreactor_cls = synreactor_cls
        self._standardizer = standardizer
        self.canonicalize_output = canonicalize_output
        self.canonicalize_input = canonicalize_input
        self.explicit_h_forward = explicit_h_forward
        self.explicit_h_reverse = explicit_h_reverse
        self.strategy_forward = strategy_forward
        self.strategy_reverse = strategy_reverse
        self.remove_aam = remove_aam
        self.use_standardize = use_standardize
        self.strict = strict
        self.suppress_synreactor_info = suppress_synreactor_info

    @property
    def synreactor_cls(self) -> Any:
        if self._synreactor_cls is None:
            module = importlib.import_module(self.SYNREACTOR_IMPORT)
            self._synreactor_cls = getattr(module, "SynReactor")
        return self._synreactor_cls

    @property
    def standardizer(self) -> Any:
        if self._standardizer is None and self.use_standardize:
            try:
                module = importlib.import_module(self.STANDARDIZE_IMPORT)
                self._standardizer = getattr(module, "Standardize")()
            except Exception:
                self._standardizer = False
        return None if self._standardizer is False else self._standardizer

    def apply(self, rule: RuleSpec, reactants: Sequence[str], direction: str = "forward") -> Set[Tuple[str, ...]]:
        if direction not in {"forward", "reverse"}:
            raise ValueError("direction must be 'forward' or 'reverse'")

        input_tuple = tuple(self._normalize_input(x) for x in reactants)

        if self.executor is not None:
            raw = self.executor(rule.smirks, input_tuple, direction)
            return self._normalize_output(raw, input_tuple=input_tuple, direction=direction)

        substrate = ".".join(input_tuple)
        invert = direction == "reverse"
        explicit_h = self.explicit_h_reverse if invert else self.explicit_h_forward
        strategy = self.strategy_reverse if invert else self.strategy_forward

        if self.suppress_synreactor_info:
            previous_disable = logging.root.manager.disable
            try:
                # Suppress INFO/DEBUG messages from SynReactor internals only
                # during rule execution.  PartialUnk decision logs before/after
                # the call are unaffected.
                logging.disable(logging.INFO)
                reactor = self.synreactor_cls(
                    substrate=substrate,
                    template=rule.smirks,
                    invert=invert,
                    explicit_h=explicit_h,
                    strategy=strategy,
                )
            finally:
                logging.disable(previous_disable)
        else:
            reactor = self.synreactor_cls(
                substrate=substrate,
                template=rule.smirks,
                invert=invert,
                explicit_h=explicit_h,
                strategy=strategy,
            )
        raw = getattr(reactor, "smarts_list")
        return self._normalize_output(raw, input_tuple=input_tuple, direction=direction)

    def _normalize_input(self, value: str) -> str:
        value = clean_smiles(value)
        if not self.canonicalize_input:
            return value
        try:
            return canonical_smiles(value)
        except Exception:
            return value

    def _normalize_smiles(self, value: str) -> Optional[str]:
        value = clean_smiles(value)
        if not value:
            return None

        if self.remove_aam:
            value = self._remove_atom_maps_from_smiles(value)

        if not self.canonicalize_output:
            return value

        try:
            return canonical_smiles(value)
        except Exception:
            if self.strict:
                return None
            return value

    def _standardize_reaction_string(self, value: str) -> str:
        value = str(value).strip()
        if not value:
            return value

        std = self.standardizer
        if std is not None:
            try:
                return std.fit(value, remove_aam=self.remove_aam)
            except TypeError:
                # Older versions may not expose remove_aam.
                try:
                    value = std.fit(value)
                except Exception:
                    pass
            except Exception:
                pass

        if self.remove_aam:
            return self._remove_atom_maps_from_reaction(value)
        return value

    @staticmethod
    def _remove_atom_maps_from_smiles(smiles: str) -> str:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            pass
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

    @classmethod
    def _remove_atom_maps_from_reaction(cls, rsmi: str) -> str:
        if ">>" not in rsmi:
            return ".".join(cls._remove_atom_maps_from_smiles(x) for x in rsmi.split(".") if x.strip())
        lhs, rhs = rsmi.split(">>", 1)
        lhs2 = ".".join(cls._remove_atom_maps_from_smiles(x) for x in lhs.split(".") if x.strip())
        rhs2 = ".".join(cls._remove_atom_maps_from_smiles(x) for x in rhs.split(".") if x.strip())
        return f"{lhs2}>>{rhs2}"

    def _side_to_tuple(self, side: str) -> Optional[Tuple[str, ...]]:
        vals: List[str] = []
        for part in side.split("."):
            part = part.strip()
            if not part:
                continue
            smi = self._normalize_smiles(part)
            if smi is None:
                return None
            vals.append(smi)
        return tuple(vals) if vals else None

    @staticmethod
    def _same_multiset(a: Sequence[str], b: Sequence[str]) -> bool:
        return Counter(a) == Counter(b)

    def _add_tuple(self, out: Set[Tuple[str, ...]], values: Iterable[Any]) -> None:
        vals: List[str] = []
        for value in values:
            text = self._extract_smiles(value)
            smi = self._normalize_smiles(text)
            if smi is None:
                return
            vals.append(smi)
        if vals:
            out.add(tuple(vals))

    @staticmethod
    def _extract_smiles(obj: Any) -> str:
        if isinstance(obj, str):
            return obj
        for attr in ("smiles", "canonical_smiles", "smi"):
            if hasattr(obj, attr):
                value = getattr(obj, attr)
                return value() if callable(value) else value
        return str(obj)

    def _visit_reaction_string(
        self,
        text: str,
        out: Set[Tuple[str, ...]],
        *,
        input_tuple: Tuple[str, ...],
        direction: str,
    ) -> None:
        text = self._standardize_reaction_string(text)
        if ">>" not in text:
            # Some reaction writers use full reaction SMILES with agent field:
            # reactants>agents>products.  Treat the first and third fields as
            # the chemically relevant sides.
            if text.count(">") == 2:
                lhs, _agents, rhs = text.split(">", 2)
            else:
                tup = self._side_to_tuple(text)
                if tup:
                    out.add(tup)
                return
        else:
            lhs, rhs = text.split(">>", 1)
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

        # Fallback when SynReactor/Standardize changes the substrate spelling
        # enough that exact multiset matching is impossible.  Direction only
        # determines the default side; this is still SynReactor output, not
        # chemistry inferred in this package.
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
        """Normalize SynReactor returns to candidate output tuples.

        Handles:
        - ``reactor.smarts_list`` list of reaction SMILES strings;
        - a single reaction SMILES string;
        - a product-side string such as ``"A.B"``;
        - tuples/lists of product strings;
        - dict/object containers with product/output/smiles fields.
        """

        out: Set[Tuple[str, ...]] = set()

        def visit(obj: Any) -> None:
            if obj is None:
                return

            if isinstance(obj, str):
                self._visit_reaction_string(obj, out, input_tuple=input_tuple, direction=direction)
                return

            if isinstance(obj, dict):
                for key in ("products", "product", "rhs", "outputs", "out", "product_smiles", "smiles", "smarts_list"):
                    if key in obj:
                        visit(obj[key])
                        return
                for value in obj.values():
                    visit(value)
                return

            for attr in ("products", "product", "rhs", "outputs", "out", "product_smiles", "smiles", "smarts_list"):
                if hasattr(obj, attr):
                    visit(getattr(obj, attr))
                    return

            if isinstance(obj, (list, tuple, set)):
                if not obj:
                    return

                # A tuple/list of strings can either be one product tuple or a
                # list of reaction strings.  Reaction strings contain ">>" and
                # are visited independently.
                if all(isinstance(x, str) for x in obj):
                    if any(">>" in x for x in obj):
                        for item in obj:
                            visit(item)
                    else:
                        self._add_tuple(out, obj)
                    return

                if isinstance(obj, tuple) and not any(isinstance(x, (list, tuple, set, dict)) for x in obj):
                    self._add_tuple(out, obj)
                    return

                for item in obj:
                    visit(item)
                return

            self._add_tuple(out, [obj])

        visit(raw)
        return out


# Backward-compatible name used by earlier notebooks.
SynKitSynReactorBackend = SynReactorBackend
