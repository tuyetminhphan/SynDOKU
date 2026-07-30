"""Tests for :mod:`syndoku.templates.backend`."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from syndoku.templates.backend import (
    CompositeReactionBackend,
    ReactionBackend,
    SynReactorBackend,
)


class _Backend(ReactionBackend):
    """Return a fixed result or fail."""

    def __init__(self, output=None, error: bool = False) -> None:
        self.output = set(output or ())
        self.error = error

    def apply(self, rule, reactants, direction="forward"):
        if self.error:
            raise RuntimeError
        return set(self.output)


class _Reactor:
    """Expose a deterministic lazy reaction list."""

    calls = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.calls.append(kwargs)
        self.smarts_list = ["C>>N"]


class TestReactionBackends(unittest.TestCase):
    """Test composite execution and SynReactor output normalization."""

    def test_composite(self) -> None:
        """Union successful backends, ignore failures, and reject empties."""
        backend = CompositeReactionBackend(
            [_Backend({("C",)}), _Backend(error=True), _Backend({("N",)})]
        )
        self.assertEqual(backend.apply("r", ["C"]), {("C",), ("N",)})
        with self.assertRaises(ValueError):
            CompositeReactionBackend([])

    def test_direction_and_small_helpers(self) -> None:
        """Normalize aliases and molecule-like values."""
        backend = SynReactorBackend()
        self.assertEqual(backend._normalize_direction("backward"), "reverse")
        self.assertEqual(backend._normalize_direction("FWD"), "forward")
        with self.assertRaises(ValueError):
            backend._normalize_direction("sideways")
        self.assertTrue(backend._same_multiset(["a", "b"], ["b", "a"]))
        self.assertEqual(backend._extract_smiles(SimpleNamespace(smiles="C")), "C")
        self.assertEqual(
            backend._extract_smiles(SimpleNamespace(canonical_smiles=lambda: "N")),
            "N",
        )
        self.assertEqual(backend._extract_smiles(3), "3")

    def test_output_normalization(self) -> None:
        """Visit strings, reactions, dictionaries, objects, and nested lists."""
        backend = SynReactorBackend(strict=False)
        with (
            patch(
                "syndoku.templates.backend.canonicalize_many",
                side_effect=lambda values, **kwargs: tuple(values),
            ),
            patch(
                "syndoku.templates.backend.standardize_rsmi",
                side_effect=lambda value, **kwargs: (
                    value.replace(">", ">>", 1)
                    if value.count(">") == 2 and ">>" not in value
                    else value
                ),
            ),
            patch.object(
                backend,
                "_canonicalize_molecule",
                side_effect=lambda value: value,
            ),
        ):
            self.assertEqual(
                backend._normalize_output(
                    ["C>>N", "C>agent>O"],
                    input_tuple=("C",),
                    direction="forward",
                ),
                {("N",), ("O",)},
            )
            self.assertEqual(
                backend._normalize_output(
                    {"products": ["N", "O"]},
                    input_tuple=("C",),
                    direction="forward",
                ),
                {("N", "O")},
            )
            self.assertEqual(
                backend._normalize_output(
                    SimpleNamespace(outputs="N"),
                    input_tuple=("C",),
                    direction="forward",
                ),
                {("N",)},
            )
            self.assertEqual(
                backend._normalize_output(
                    "N>>C",
                    input_tuple=("C",),
                    direction="reverse",
                ),
                {("N",)},
            )
            self.assertEqual(
                backend._normalize_output(
                    {"unknown": [["N"], None]},
                    input_tuple=("C",),
                    direction="forward",
                ),
                {("N",)},
            )
            self.assertEqual(
                backend._normalize_output(
                    "",
                    input_tuple=("C",),
                    direction="forward",
                ),
                set(),
            )

    def test_apply(self) -> None:
        """Configure SynReactor in normal and suppressed-log modes."""
        _Reactor.calls.clear()
        for suppress in (False, True):
            backend = SynReactorBackend(suppress_info=suppress, strict=False)
            with (
                patch("syndoku.templates.backend.SynReactor", _Reactor),
                patch(
                    "syndoku.templates.backend.extract_rule_smirks",
                    return_value="rule",
                ),
                patch(
                    "syndoku.templates.backend.canonicalize_many",
                    side_effect=lambda values, **kwargs: tuple(values),
                ),
                patch.object(
                    backend,
                    "_normalize_output",
                    return_value={("N",)},
                ) as normalize,
            ):
                self.assertEqual(backend.apply("rule", ["C"], "inverse"), {("N",)})
                self.assertEqual(normalize.call_args.kwargs["direction"], "reverse")
        self.assertTrue(
            all(call["serialization_errors"] == "skip" for call in _Reactor.calls)
        )


if __name__ == "__main__":
    unittest.main()
