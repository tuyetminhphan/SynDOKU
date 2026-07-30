"""Tests for :mod:`syndoku.validation.template_validation`."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx

from syndoku.chem.reaction import Reaction
from syndoku.validation.template_validation import (
    TemplateValidation,
    clear_template_validation_caches,
)


class _Reactor:
    """Return configured generated reaction strings."""

    generated = ["C>>N"]
    calls = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.calls.append(kwargs)

    @property
    def smarts_list(self) -> list[str]:
        """Expose generated reactions."""
        return list(self.generated)


class TestTemplateValidation(unittest.TestCase):
    """Test validation branches and helper caches with a fake reactor."""

    def setUp(self) -> None:
        """Create one simple reaction and assignment."""
        _Reactor.calls.clear()
        self.reaction = Reaction.parse("A>>B")
        self.assignment = {"A": "C", "B": "N"}
        self.template = SimpleNamespace(tid="t", rule="rule", rc=None)

    def test_partial_missing_and_invalid_configuration(self) -> None:
        """Skip partial assignments, reject absent templates, and validate H flags."""
        validator = TemplateValidation()
        self.assertTrue(
            validator.check(self.reaction, {"A": "C"}, {}, traces=True, depth=1)
        )
        self.assertEqual(validator.last_traces[0].event, "template_validation_skipped")
        self.assertFalse(
            validator.check(self.reaction, self.assignment, {}, traces=True)
        )
        self.assertEqual(
            validator.last_traces[0].reason, "no candidate templates for reaction"
        )
        with self.assertRaises(ValueError):
            validator.check(
                self.reaction,
                self.assignment,
                {"A>>B": [self.template]},
                explicit_h=True,
                implicit_temp=True,
            )

    def test_success_failure_and_execution_cache(self) -> None:
        """Match generated reactions and reuse reactor/signature caches."""
        validator = TemplateValidation(suppress_synkit_info=False)
        mapping = {"A>>B": [self.template, None]}
        with (
            patch(
                "syndoku.validation.template_validation.TemplateValidation._template_payload",
                side_effect=lambda value: None if value is None else "payload",
            ),
            patch("syndoku.validation.template_validation.SynReactor", _Reactor),
        ):
            self.assertTrue(
                validator.check(self.reaction, self.assignment, mapping, traces=True)
            )
            self.assertEqual(_Reactor.calls[0]["serialization_errors"], "skip")
            self.assertEqual(validator.cache_misses[0], 1)
            self.assertTrue(validator.check(self.reaction, self.assignment, mapping))
            self.assertEqual(validator.cache_hits[0], 1)
            _Reactor.generated = ["C>>O"]
            validator.execution_cache.clear()
            self.assertFalse(
                validator.check(self.reaction, self.assignment, mapping, traces=True)
            )
            self.assertEqual(
                validator.last_traces[0].event, "template_validation_failed"
            )
        _Reactor.generated = ["C>>N"]

    def test_helpers_and_payload_priority(self) -> None:
        """Expand reactions, select payload sources, and compare signatures."""
        validator = TemplateValidation()
        self.assertEqual(
            validator._exp_rsmi(self.reaction, self.assignment),
            "C>>N",
        )
        self.assertEqual(validator._side_counter("C.C"), {"C": 2})
        first = validator._rxn_counter("C>>N")
        self.assertIs(first, validator._rxn_counter("C>>N"))
        self.assertTrue(validator._equiv("C>>N", "C>>N"))
        self.assertFalse(validator._equiv("C>>N", "C>>O"))

        graph = nx.Graph()
        self.assertIs(
            validator._template_payload(SimpleNamespace(rc=graph)),
            graph,
        )
        self.assertEqual(
            validator._template_payload(SimpleNamespace(rc=None, template="opaque")),
            "opaque",
        )
        self.assertEqual(
            validator._template_payload(
                SimpleNamespace(rc=None, rule=lambda: "opaque")
            ),
            "opaque",
        )
        self.assertIsNone(validator._template_payload(None))
        self.assertIsNone(validator._template_payload(object()))
        key = validator._execution_cache_key("C", self.template, graph, {"x": 1})
        self.assertEqual(key[0], "C")
        clear_template_validation_caches()


if __name__ == "__main__":
    unittest.main()
