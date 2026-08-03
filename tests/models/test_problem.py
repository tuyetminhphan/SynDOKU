"""Tests for the immutable problem model."""

import inspect
import unittest
from dataclasses import FrozenInstanceError

from syndoku.chem.reaction import Reaction
from syndoku.models.domain import Domain
from syndoku.models.problem import Problem
from syndoku.models.problem_analysis import ProblemAnalyzer
from syndoku.models.problem_builder import ProblemBuilder
from syndoku.symmetry.detection import (
    independent_symmetry_blocks,
    reaction_multiset_signature,
)


class TestProblem(unittest.TestCase):
    def test_core_and_derived_analysis(self) -> None:
        problem = ProblemBuilder.from_strings(
            reactions=["2A>>B"],
            entities=["A", "B"],
            molecular_formulas=["H2", "H4"],
            rules={"hydrogenation": "[H:1][H:2]>>[H:1][H:2]"},
        )

        self.assertEqual(problem.entities, ("A", "B"))
        self.assertEqual(problem.network.text(), ("2A>>B",))
        self.assertEqual(tuple(problem.molecules), ("H2", "H4"))
        self.assertEqual(tuple(problem.rules), ("hydrogenation",))
        self.assertEqual(set(Domain.initial(problem)), {"A", "B"})

        analysis = ProblemAnalyzer().analyze(
            problem,
            detect_symmetry=False,
            find_conservation_law=False,
        )
        self.assertEqual(
            dict(analysis.stoichiometric_frequency),
            {"A": 2, "B": 1},
        )
        self.assertEqual(
            dict(analysis.reaction_incidence_frequency),
            {"A": 1, "B": 1},
        )

        with self.assertRaises(FrozenInstanceError):
            problem.network = problem.network

    def test_formula_and_structure_libraries(self) -> None:
        formula_problem = Problem.parse(
            reactions=["2A>>B"],
            molecular_formulas=["H2", "H4"],
        )
        self.assertEqual(tuple(formula_problem.molecules), ("H2", "H4"))

        structure_problem = Problem.parse(
            reactions=["A>>B"],
            molecular_structures=["C", "O"],
        )
        self.assertEqual(len(structure_problem.molecules), 2)
        self.assertTrue(
            all(
                candidate.smiles is not None
                for candidate in structure_problem.molecules.values()
            )
        )

    def test_builder_validation(self) -> None:
        kwargs = {"molecular_formulas": ["H2"]}
        with self.assertRaises(ValueError):
            ProblemBuilder.from_strings(reactions=[], **kwargs)
        with self.assertRaises(ValueError):
            ProblemBuilder.from_strings(
                reactions=["A>>B"],
                entities=["A", "A"],
                **kwargs,
            )
        with self.assertRaises(ValueError):
            ProblemBuilder.from_strings(
                reactions=["A>>B"],
                entities=["A"],
                **kwargs,
            )

    def test_symmetry_detection_is_not_a_problem_responsibility(self) -> None:
        reactions = ("A>>C", "B>>C")
        blocks = independent_symmetry_blocks(
            reactions,
            (("A", "B"), ("C",)),
        )
        self.assertEqual(blocks, (frozenset({"A", "B"}),))

        parsed = tuple(Reaction.parse(reaction) for reaction in reactions)
        signature = reaction_multiset_signature(parsed)
        swapped = reaction_multiset_signature(parsed, swap=("A", "B"))
        self.assertEqual(signature, swapped)

    def test_parse_does_not_expose_legacy_parameters(self) -> None:
        parameters = inspect.signature(Problem.parse).parameters
        for name in (
            "abstract_entities",
            "letters",
            "spool",
            "fpool",
            "tpool",
            "reaction_templates",
        ):
            self.assertNotIn(name, parameters)

        for name in ("letters", "reactions", "spool", "fpool", "tpool"):
            self.assertFalse(hasattr(Problem, name))


if __name__ == "__main__":
    unittest.main()
