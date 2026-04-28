"""Compatibility logging imports for older notebooks using `from src.logging_config import ...`."""

from .partialunk.logging_config import setup_logging

__all__ = ["setup_logging"]
