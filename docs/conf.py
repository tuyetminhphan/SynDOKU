"""Sphinx configuration for the SynDOKU documentation."""

import sys
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

try:
    release = package_version("syndoku")
except PackageNotFoundError:
    from syndoku import __version__

    release = __version__


project = "SynDOKU"
copyright = "2026, SynDOKU contributors"
author = "SynDOKU contributors"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
html_theme = "sphinx_rtd_theme"
autodoc_typehints = "description"
