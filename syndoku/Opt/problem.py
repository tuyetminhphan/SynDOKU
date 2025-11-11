from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple, Iterable, Optional

from ..Chem.formula import HillFormula
from ..Chem.reaction import Reaction
from ..Chem.pool import FormulaPool


@dataclass
class Problem:
    """
    A complete assignment instance: letters, pool, reactions.

    :param letters: Tuple of species labels (e.g., ('A','B',...)).
    :type letters: Tuple[str, ...]
    :param fpool: Mapping from pool-name to HillFormula.
    :type fpool: Dict[str, HillFormula]
    :param reactions: Tuple of Reaction objects (each must be satisfied).
    :type reactions: Tuple[Reaction, ...]
    """

    letters: Tuple[str, ...]
    fpool: Dict[str, HillFormula]
    reactions: Tuple[Reaction, ...]

    @staticmethod
    def parse(
        fpool: Iterable[str],
        reactions: Iterable[str],
        letters: Optional[str] = None,
    ) -> "Problem":
        """
        Construct a Problem from pool (formula strings) and reactions (strings).
        Infers the set of letters from the reactions and returns them sorted
        alphabetically. If `letters` is provided, only letters present in both
        `letters` and the reactions will be kept (and sorted).

        :param fpool: Iterable of formula strings parseable by FormulaPool.parse().
        :param reactions: Iterable of reaction strings parseable by Reaction.parse().
        :param letters: Optional explicit letters string (for validation/filtering).
        :return: Problem instance with alphabetically sorted `letters`.
        :raises ValueError: if parsing yields no letters or if reactions reference
                            letters not present in the provided `letters`.
        """
        # parse reactions first
        parsed_reactions = tuple(Reaction.parse(s) for s in reactions)

        # gather all referenced letters (set)
        referenced: set[str] = set()
        for r in parsed_reactions:
            for term in (*r.lhs, *r.rhs):
                referenced.add(term.letter)

        if not referenced:
            raise ValueError("No letters could be inferred from reactions.")

        if letters is None:
            # infer from referenced set and sort alphabetically
            inferred_letters = tuple(sorted(referenced))
        else:
            # validate provided letters (no duplicates)
            provided_seq = tuple(letters)
            if len(set(provided_seq)) != len(provided_seq):
                raise ValueError("`letters` contains duplicate characters.")

            # check that all referenced letters appear in provided letters
            missing = referenced - set(provided_seq)
            if missing:
                raise ValueError(
                    "Reactions reference unknown letters not present in `letters`: "
                    + ", ".join(sorted(missing))
                )

            # keep only those provided letters that are actually referenced,
            # then sort alphabetically
            keep = set(referenced) & set(provided_seq)
            inferred_letters = tuple(sorted(keep))

            if not inferred_letters:
                raise ValueError("No provided letters are referenced by the reactions.")

        # parse pool into Pool (expects Pool.parse to accept an iterable of strings)
        fpool_map = FormulaPool.parse(list(fpool))

        return Problem(
            letters=inferred_letters, fpool=fpool_map, reactions=parsed_reactions
        )
