"""Tests for :mod:`syndoku.symmetry.orbits`."""

import unittest

from syndoku.symmetry.base import Orbit
from syndoku.symmetry.orbits import OrbitBucketModel


class TestOrbitBuckets(unittest.TestCase):
    """Test orbit-invariant bucket mappings and keys."""

    def test_buckets(self) -> None:
        """Omit empty orbits and sort values deterministically."""
        model = OrbitBucketModel(
            (Orbit.from_any("AB"), Orbit.from_any("CD")),
        )
        buckets = model.bucket_assignment({"B": "z", "A": "a"})
        self.assertEqual(buckets[frozenset("AB")], ("a", "z"))
        self.assertNotIn(frozenset("CD"), buckets)
        self.assertEqual(
            model.bucket_key({"B": "z", "A": "a"}),
            ((("A", "B"), ("a", "z")),),
        )


if __name__ == "__main__":
    unittest.main()
