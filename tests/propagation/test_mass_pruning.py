"""Tests for :mod:`syndoku.propagation.mass_pruning`."""

import unittest
from importlib import import_module


class TestModuleImport(unittest.TestCase):
    """Verify that the module imports through its public package path."""

    def test_import(self) -> None:
        """Import the module without side effects."""
        self.assertIsNotNone(import_module("syndoku.propagation.mass_pruning"))


if __name__ == "__main__":
    unittest.main()
