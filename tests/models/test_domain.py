"""Tests for :mod:`syndoku.models.domain`."""

import unittest

from syndoku.models.domain import Domain
from syndoku.models.problem import Problem


class TestDomain(unittest.TestCase):
    """Exercise construction, mapping behavior, and mutations."""

    def test_mapping_api_and_mutations(self) -> None:
        """Preserve stable uniqueness and support every mutation."""
        domain = Domain.from_mapping({"A": ["x", "x", "y"], "B": ["z"]})
        self.assertEqual(domain.entity_labels(), ("A", "B"))
        self.assertEqual(domain.letters(), domain.entity_labels())
        self.assertEqual(domain["A"], ("x", "y"))
        self.assertEqual(domain["missing"], ())
        self.assertIn("A", domain)
        self.assertEqual(list(domain), ["A", "B"])
        self.assertEqual(len(domain), 2)
        domain.set_candidates("A", ["y", "y", "z"])
        domain.add_candidates("A", ["z", "x"])
        self.assertEqual(domain["A"], ("y", "z", "x"))
        domain.remove_candidates("A", ["z"])
        self.assertEqual(set(domain["A"]), {"x", "y"})
        domain.restrict_entity_label("A", ["y", "missing"])
        self.assertEqual(domain["A"], ("y",))
        domain.restrict_entity_label("missing", ["x"])
        domain.remove_candidates("missing", ["x"])
        self.assertEqual(domain.unit_entity_labels(), ["A", "B"])
        self.assertEqual(domain.entity_label_size("A"), 1)
        self.assertEqual(domain.unit_letters(), domain.unit_entity_labels())
        self.assertEqual(domain.letter_size(letter="A"), domain.entity_label_size("A"))
        self.assertEqual(domain.total_size(), 2)
        self.assertTrue(domain.has_candidate("A", "y"))
        self.assertFalse(domain.has_candidate("A", "x"))
        self.assertEqual(domain.as_dict(), {"A": ["y"], "B": ["z"]})
        copied = domain.copy()
        copied.restrict_letter(letter="A", ids=["y"])
        self.assertEqual(copied["A"], ("y",))
        copied.set_candidates("A", ["other"])
        self.assertEqual(domain["A"], ("y",))

    def test_unknown_and_problem_construction(self) -> None:
        """Initialize from a Problem and classify known singleton values."""
        problem = Problem.parse(
            reactions=["A>>A"],
            molecular_formulas=["H2"],
        )
        unknown_token = "__UNKNOWN__"
        domain = Domain.initial(
            problem,
            include_unknown=True,
            unknown_token=unknown_token,
        )
        self.assertIn(unknown_token, domain["A"])
        self.assertEqual(domain.non_unknown_candidates("A"), ("H2",))
        self.assertFalse(domain.is_unit_known("A"))
        domain.set_candidates("A", ["H2"])
        self.assertTrue(domain.is_unit_known("A"))
        domain.set_candidates("A", [unknown_token])
        self.assertFalse(domain.is_unit_known("A"))


if __name__ == "__main__":
    unittest.main()
