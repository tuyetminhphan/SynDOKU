"""Tests for :mod:`syndoku.benchmarks.kegg.analyze_m00001`."""

import unittest
from importlib import import_module

from syndoku.benchmarks.kegg import analyze_m00001 as subject


class TestModuleImport(unittest.TestCase):
    """Verify that the module imports through its public package path."""

    def test_import(self) -> None:
        """Import the module without side effects."""
        self.assertIsNotNone(import_module("syndoku.benchmarks.kegg.analyze_m00001"))

    def test_analysis_defaults(self) -> None:
        """Parse the expected M00001 analysis defaults."""
        options = subject.build_parser().parse_args([])
        self.assertEqual(options.input, subject.DEFAULT_INPUT)
        self.assertEqual(options.max_io_level, 12)
        self.assertEqual(options.decimal_places, 3)


if __name__ == "__main__":
    unittest.main()
