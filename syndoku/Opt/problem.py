from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple

from ..Chem.formula import HillFormula
from ..Chem.reaction import Reaction
from ..Chem.pool import Pool


@dataclass
class Problem:
    """
    A complete assignment instance: letters, pool, reactions.

    :param letters: Tuple of species labels (e.g., ('A','B',...)).
    :type letters: Tuple[str, ...]
    :param pool: Mapping from pool-name to HillFormula.
    :type pool: Dict[str, HillFormula]
    :param reactions: Tuple of Reaction objects (each must be satisfied).
    :type reactions: Tuple[Reaction, ...]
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
        pool = Pool.parse([
            "C2H2",
            "C2H4",
            "H2",
            "C4H4",
            "C4H6",
            "C6H6",
            "C6H10",
            "C6H12",
        ])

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
