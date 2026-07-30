"""Tests for :mod:`syndoku.benchmarks.kegg.query.kegg_api`."""

import unittest
from unittest.mock import Mock, patch

import requests

from syndoku.benchmarks.kegg.query.kegg_api import KEGGClient


class TestKEGGClient(unittest.TestCase):
    """Test successful and optional KEGG REST requests."""

    @patch("syndoku.benchmarks.kegg.query.kegg_api.requests.get")
    def test_get_text(self, get: Mock) -> None:
        """Build the endpoint URL and validate the response."""
        response = get.return_value
        response.text = "ENTRY"
        client = KEGGClient(base_url="https://example.test", timeout=2)
        self.assertEqual(client.get_text("get/M00001"), "ENTRY")
        get.assert_called_once_with("https://example.test/get/M00001", timeout=2)
        response.raise_for_status.assert_called_once_with()

    def test_optional_text_suppresses_only_http_errors(self) -> None:
        """Return ``None`` for HTTP status failures."""
        client = KEGGClient()
        with patch.object(
            KEGGClient,
            "get_text",
            side_effect=requests.HTTPError("missing"),
        ):
            self.assertIsNone(client.get_optional_text("missing"))
        with patch.object(
            KEGGClient,
            "get_text",
            side_effect=requests.Timeout("slow"),
        ):
            with self.assertRaises(requests.Timeout):
                client.get_optional_text("slow")


if __name__ == "__main__":
    unittest.main()
