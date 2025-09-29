from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple

from ..Chem.formula import parse_hill, HillFormula
from ..Chem.reaction import Reaction


@dataclass
class Problem:
    """
    Problem instance with letters, pool and reactions.
    """

    letters: Tuple[str, ...]
    pool: Dict[str, HillFormula]
    reactions: Tuple[Reaction, ...]

    @staticmethod
    def ground_truth_problem() -> "Problem":
        """
        Construct the ground-truth instance used in examples/tests.
        """
        letters = tuple("ABCDEFGH")
        pool = {
            "C2H2": parse_hill("C2H2"),
            "C2H4": parse_hill("C2H4"),
            "H2": parse_hill("H2"),
            "C4H4": parse_hill("C4H4"),
            "C4H6": parse_hill("C4H6"),
            "C6H6": parse_hill("C6H6"),
            "C6H10": parse_hill("C6H10"),
            "C6H12": parse_hill("C6H12"),
        }
        reactions = tuple(
            Reaction.parse(s)
            for s in (
                "2A>>B",
                "B+C>>D",
                "A+C>>E",
                "D+E>>F",
                "F+C>>G",
                "3A>>H",
                "H+3C>>G",
            )
        )
        return Problem(letters=letters, pool=pool, reactions=reactions)
