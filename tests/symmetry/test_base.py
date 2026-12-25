"""Tests for :mod:`syndoku.symmetry.base`."""

import unittest

from syndoku.symmetry.base import Orbit, _default_value_key


class TestOrbit(unittest.TestCase):
    """Test orbit normalization and representations."""

    def test_orbit(self) -> None:
        """Sort, deduplicate, and validate orbit entity labels."""
        orbit = Orbit.from_any(["B", "A", "A"])
        self.assertEqual(orbit.entity_labels, ("A", "B"))
        self.assertEqual(orbit.as_frozenset(), frozenset({"A", "B"}))
        self.assertEqual(_default_value_key("x"), ("x",))
        with self.assertRaises(ValueError):
            Orbit.from_any(["A"])


if __name__ == "__main__":
    unittest.main()
