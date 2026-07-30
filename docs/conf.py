"""Sphinx configuration for the SynDOKU documentation."""

from importlib.metadata import version as package_version


project = "SynDOKU"
copyright = "2026, SynDOKU contributors"
author = "SynDOKU contributors"
release = package_version("syndoku")

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
html_theme = "sphinx_rtd_theme"
autodoc_typehints = "description"
