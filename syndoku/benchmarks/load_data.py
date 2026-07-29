"""Implementation helpers for :mod:`syndoku.benchmarks.load_data`."""

from __future__ import annotations
from typing import Dict, Tuple, Optional
from syndoku.models.problem import Problem
from syndoku.models.problem_builder import ProblemBuilder
from syndoku.models.problem_io import ProblemJSON
from syndoku.benchmarks.make_abs import AbstractedNetwork
from syndoku.benchmarks.rc_utils import decode_tpool_from_json


def from_json(
    path: str,
    example_id: Optional[str] = None,
    detect_symmetry: bool = True,
    reaction_pattern_order: str = "ascending",
) -> Tuple[Problem, Optional[Dict[str, str]]]:
    """
    Load a SynDOKU Problem from a JSON file that may contain one or many examples.

    This loader supports template pools with JSON-encoded reaction-center graphs:

    .. code-block:: python

        {
            "class:0": {
                "id": "class:0",
                "rule": "...",
                "rc": {
                    "__format__": "networkx.node_link",
                    "data": {...}
                }
            }
        }

    The ``rc`` field is decoded back into a NetworkX graph before constructing
    the :class:`Problem`.

    :param path: Path to the JSON file.
    :type path: str
    :param example_id: If the file has multiple examples, choose the one with this
        ``id``. If ``None`` and only one example exists, that one is used.
    :type example_id: Optional[str]
    :param detect_symmetry: Whether to detect symmetry orbits.
    :type detect_symmetry: bool
    :return: ``(problem, ground_truth)`` where ``ground_truth`` maps
        letter -> SMILES/formula, or ``None``.
    :rtype: Tuple[Problem, Optional[Dict[str, str]]]
    """
    # ``detect_symmetry`` remains in this compatibility function's signature;
    # derived analysis now belongs to ProblemAnalyzer rather than file loading.
    _ = detect_symmetry
    return ProblemJSON.load(
        path,
        example_id=example_id,
        reaction_pattern_order=reaction_pattern_order,
    )


def from_abstract(
    net: AbstractedNetwork,
    *,
    detect_symmetry: bool = False,
    reaction_pattern_order: str = "ascending",
) -> Tuple[Problem, Optional[Dict[str, str]]]:
    """
    Convert an AbstractedNetwork into a Problem instance.

    ``net.tpool`` may already contain live ``nx.Graph`` objects or JSON-encoded
    rc records. ``decode_tpool_from_json`` safely supports both.

    :param net: AbstractedNetwork instance.
    :type net: AbstractedNetwork
    :param detect_symmetry: Whether to detect symmetry orbits.
    :type detect_symmetry: bool
    :return: ``(problem, ground_truth)``.
    :rtype: Tuple[Problem, Optional[Dict[str, str]]]
    """
    tpool = decode_tpool_from_json(net.tpool or {})

    problem = ProblemBuilder.from_strings(
        reactions=net.reactions,
        molecular_structures=net.spool,
        rules=tpool,
        reaction_pattern_order=reaction_pattern_order,
    )

    gt = net.ground_truth

    return problem, gt
