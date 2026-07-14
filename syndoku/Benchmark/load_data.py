from __future__ import annotations
import json
from typing import Dict, Tuple, Optional, Any
from syndoku.Opt.problem import Problem
from syndoku.Benchmark.make_abs import AbstractedNetwork
from syndoku.Benchmark.rc_utils import decode_tpool_from_json


def from_json(
    path: str,
    example_id: Optional[str] = None,
    detect_symmetry: bool = True,
    build_mass_poset: bool = True,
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
    :param build_mass_poset: Whether to build the mass poset.
    :type build_mass_poset: bool
    :return: ``(problem, ground_truth)`` where ``ground_truth`` maps
        letter -> SMILES/formula, or ``None``.
    :rtype: Tuple[Problem, Optional[Dict[str, str]]]
    """
    with open(path, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    # Select example
    examples = data.get("examples")

    if examples is None:
        # single-example file fallback
        example = data
    else:
        if example_id is None:
            if len(examples) != 1:
                raise ValueError("JSON contains multiple examples; provide example_id.")
            example = examples[0]
        else:
            hits = [
                ex
                for ex in examples
                if ex.get("id") == example_id
            ]
            if not hits:
                raise KeyError(f"example_id {example_id!r} not found.")
            example = hits[0]

    # Letters
    letters = example.get("letters")

    # FormulaPool: list of formula strings, e.g. ["C2H2", "C2H4"]
    fpool = example.get("fpool")

    # StructurePool: list of SMILES strings
    spool = example.get("spool")

    # Reactions
    reactions = example.get("reactions")
    if reactions is None:
        raise ValueError("JSON example is missing required field 'reactions'.")

    # Template pool with rc restored to nx.Graph when present
    tpool = decode_tpool_from_json(example.get("tpool") or {})

    # Build Problem
    problem = Problem.parse(
        letters=letters,
        reactions=reactions,
        fpool=fpool,
        spool=spool,
        tpool=tpool,
        detect_symmetry=detect_symmetry,
        build_mass_poset=build_mass_poset,
        reaction_pattern_order=reaction_pattern_order
    )

    # Ground truth
    gt = example.get("ground_truth")

    return problem, gt


def from_abstract(
    net: AbstractedNetwork,
    *,
    detect_symmetry: bool = False,
    build_mass_poset: bool = False,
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
    :param build_mass_poset: Whether to build mass poset.
    :type build_mass_poset: bool
    :return: ``(problem, ground_truth)``.
    :rtype: Tuple[Problem, Optional[Dict[str, str]]]
    """
    tpool = decode_tpool_from_json(net.tpool or {})

    problem = Problem.parse(
        reactions=net.reactions,
        spool=net.spool,
        tpool=tpool,
        detect_symmetry=detect_symmetry,
        build_mass_poset=build_mass_poset,
        reaction_pattern_order=reaction_pattern_order
    )

    gt = net.ground_truth

    return problem, gt
