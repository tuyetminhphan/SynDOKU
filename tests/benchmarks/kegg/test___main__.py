"""Tests for :mod:`syndoku.benchmarks.kegg.__main__`."""

import unittest
from importlib import import_module


class TestModuleImport(unittest.TestCase):
    """Verify that the module imports through its public package path."""

    def test_import(self) -> None:
        """Import the module without side effects."""
        self.assertIsNotNone(import_module("syndoku.benchmarks.kegg.__main__"))


if __name__ == "__main__":
    unittest.main()
