from __future__ import annotations
import json
from typing import Dict, Tuple, Optional
from syndoku.Opt.problem import Problem
from syndoku.Benchmark.make_abs import AbstractedNetwork


def from_json(
    path: str, example_id: Optional[str] = None, detect_symmetry: bool = True
) -> Tuple[Problem, Optional[Dict[str, str]]]:
    """
    Load a SynDOKU Problem from a JSON file that may contain one or many examples.

    :param path: Path to the JSON file.
    :param example_id: If the file has multiple examples, choose the one with this 'id'.
                       If None and only one example exists, that one is used.
    :return: (problem, ground_truth) where ground_truth maps letter -> formula (or None).
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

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
            hits = [ex for ex in examples if ex.get("id") == example_id]
            if not hits:
                raise KeyError(f"example_id '{example_id}' not found.")
            example = hits[0]

    # Letters
    letters = example.get("letters")

    # FormulaPool: list of formula strings (e.g., ["C2H2", "C2H4", ...])
    fpool = example.get("fpool")

    # StructurePool
    spool = example.get("spool")

    # Reactions
    reactions = example.get("reactions")

    # Rules, aka templates
    tpool = example.get("tpool")

    # Problem
    problem = Problem.parse(
        letters=letters,
        reactions=reactions,
        fpool=fpool,
        spool=spool,
        tpool=tpool,
        detect_symmetry=detect_symmetry,
    )

    # Ground truth
    gt = example.get("ground_truth")

    return problem, gt


def from_abstract(
    net: "AbstractedNetwork",
    *,
    detect_symmetry: bool = False,
    build_mass_poset: bool = False,
) -> "Problem":
    """
    Convert your AbstractedNetwork (spool: List[SMILES], reactions: List[str], tpool: Dict)
    into a Problem instance.

    - Uses Problem.parse(..., spool=net.spool, reactions=net.reactions, tpool=net.tpool)
    - This automatically builds fpool from spool (StructurePool.s2h -> to_fpool(key="smiles"))
    """
    problem = Problem.parse(
        reactions=net.reactions,
        spool=net.spool,
        tpool=net.tpool,
        detect_symmetry=detect_symmetry,
        build_mass_poset=build_mass_poset,
    )
    gt = net.ground_truth

    return problem, gt
