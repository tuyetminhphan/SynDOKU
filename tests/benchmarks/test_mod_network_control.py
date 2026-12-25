import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from syndoku.benchmarks.mod_network_control import (
    ConcreteReaction,
    NetworkTargetError,
    SelectedNetwork,
    _connected_components,
    _extract_analysis_reactions,
    _parse_abstract_side,
    _resolve_abstract_reaction,
    analyse_reaction_patterns,
    analyse_symmetry_orbits,
    classify_concrete_reaction_pattern,
    clean_concrete_reactions,
    coerce_network,
    concrete_reaction_to_reaction,
    network_from_syndoku_example,
    normalize_reaction_pattern_ratios,
    parse_concrete_reaction,
    reaction_pattern_target_counts,
    select_connected_subnetwork,
    validate_concrete_network,
)
from syndoku.symmetry.detection import detect_symmetry_orbits


class TestSymmetryOrbitControl(unittest.TestCase):
    @staticmethod
    def _symmetric_candidates():
        # After abstraction this is A>>B and A>>C, so B and C form one orbit.
        return (
            ConcreteReaction(("C",), ("N",)),
            ConcreteReaction(("C",), ("O",)),
        )

    @staticmethod
    def _asymmetric_candidates():
        # A directed path A>>B>>C has no nontrivial entities orbit.
        return (
            ConcreteReaction(("C",), ("N",)),
            ConcreteReaction(("N",), ("O",)),
        )

    @staticmethod
    def _coupled_orbit_candidates():
        # Abstract topology: A>>B, C>>D, B>>E, D>>E. The only non-identity
        # automorphism swaps A/C and B/D simultaneously. Neither pair is an
        # independently valid swap and must not be exposed to the solver.
        return (
            ConcreteReaction(("C",), ("N",)),
            ConcreteReaction(("O",), ("S",)),
            ConcreteReaction(("N",), ("P",)),
            ConcreteReaction(("S",), ("P",)),
        )

    @staticmethod
    def _independent_orbit_candidates():
        # The two input pairs can be swapped separately while the rest of the
        # network remains fixed.
        return (
            ConcreteReaction(("C",), ("P",)),
            ConcreteReaction(("N",), ("P",)),
            ConcreteReaction(("O",), ("S",)),
            ConcreteReaction(("F",), ("S",)),
            ConcreteReaction(("P",), ("Cl",)),
            ConcreteReaction(("S",), ("Cl",)),
        )

    def test_symmetry_analysis_reports_orbit_profile(self):
        symmetric = SelectedNetwork(self._symmetric_candidates())
        asymmetric = SelectedNetwork(self._asymmetric_candidates())

        symmetric_analysis = analyse_symmetry_orbits(symmetric)
        asymmetric_analysis = analyse_symmetry_orbits(asymmetric)

        self.assertEqual(symmetric_analysis["n_orbits"], 1)
        self.assertEqual(symmetric_analysis["orbit_sizes"], [2])
        self.assertEqual(symmetric_analysis["n_symmetric_entities"], 2)
        self.assertEqual(symmetric_analysis["factorial_redundancy_proxy"], 2)
        self.assertEqual(asymmetric_analysis["n_orbits"], 0)
        self.assertEqual(asymmetric_analysis["orbit_sizes"], [])

    def test_coupled_group_orbits_are_not_solver_symmetry_blocks(self):
        analysis = analyse_symmetry_orbits(
            SelectedNetwork(self._coupled_orbit_candidates())
        )

        self.assertEqual(analysis["semantics"], "independently_permutable_blocks")
        self.assertEqual(analysis["n_orbits"], 0)
        self.assertEqual(analysis["orbit_sizes"], [])
        self.assertEqual(analysis["independent_permutation_count"], 1)
        self.assertTrue(analysis["has_coupled_symmetry"])
        self.assertEqual(
            analysis["coupled_orbits"],
            [["A", "C"], ["B", "D"]],
        )

    def test_problem_keeps_coupled_group_orbits(self):
        reactions = ("A>>B", "C>>D", "B>>E", "D>>E")

        orbits = detect_symmetry_orbits(
            reactions,
            entities=("A", "B", "C", "D", "E"),
        )

        self.assertEqual(
            orbits,
            (frozenset({"A", "C"}), frozenset({"B", "D"})),
        )

    def test_two_independent_pairs_are_reported_as_two_blocks(self):
        analysis = analyse_symmetry_orbits(
            SelectedNetwork(self._independent_orbit_candidates())
        )

        self.assertEqual(analysis["orbit_sizes"], [2, 2])
        self.assertEqual(analysis["independent_permutation_count"], 4)

    def test_symmetry_control_rejects_coupled_pair_profile(self):
        with self.assertRaisesRegex(
            NetworkTargetError,
            "rejected_symmetry_profiles",
        ):
            select_connected_subnetwork(
                self._coupled_orbit_candidates(),
                target_molecules=5,
                target_reactions=4,
                growth_mode="connected",
                attempts=2,
                canonicalize=False,
                target_symmetry_orbit_sizes=(2, 2),
            )

    def test_exact_orbit_size_profile_is_accepted_and_recorded(self):
        selected = select_connected_subnetwork(
            self._symmetric_candidates(),
            target_molecules=3,
            target_reactions=2,
            growth_mode="connected",
            attempts=2,
            random_seed=7,
            canonicalize=False,
            target_symmetry_orbit_sizes=(2,),
        )

        self.assertEqual(selected.metadata["target_symmetry_orbits"], 1)
        self.assertEqual(selected.metadata["target_symmetry_orbit_sizes"], [2])
        self.assertEqual(
            selected.metadata["symmetry_analysis"]["orbit_sizes"],
            [2],
        )

    def test_zero_orbits_selects_an_asymmetric_network(self):
        selected = select_connected_subnetwork(
            self._asymmetric_candidates(),
            target_molecules=3,
            target_reactions=2,
            growth_mode="connected",
            attempts=2,
            canonicalize=False,
            target_symmetry_orbits=0,
        )

        self.assertEqual(selected.metadata["symmetry_analysis"]["n_orbits"], 0)

    def test_zero_pure_orbits_rejects_coupled_symmetry(self):
        with self.assertRaisesRegex(
            NetworkTargetError,
            "rejected_coupled_symmetry_profiles",
        ):
            select_connected_subnetwork(
                self._coupled_orbit_candidates(),
                target_molecules=5,
                target_reactions=4,
                growth_mode="connected",
                attempts=1,
                canonicalize=False,
                target_symmetry_orbits=0,
            )

    def test_coupled_symmetry_rejection_can_be_disabled(self):
        selected = select_connected_subnetwork(
            self._coupled_orbit_candidates(),
            target_molecules=5,
            target_reactions=4,
            growth_mode="connected",
            attempts=1,
            canonicalize=False,
            target_symmetry_orbits=0,
            exclude_coupled_symmetry=False,
        )

        analysis = selected.metadata["symmetry_analysis"]
        self.assertTrue(analysis["has_coupled_symmetry"])
        self.assertFalse(selected.metadata["exclude_coupled_symmetry"])

    def test_obligatory_relation_ranges_are_open_and_recorded(self):
        with patch(
            "syndoku.benchmarks.mod_network_control.analyse_obligatory_relations",
            return_value={
                "n_io_groups": 4,
                "isomer_relations": 60,
                "oligomer_relations": 70,
            },
        ):
            selected = select_connected_subnetwork(
                self._symmetric_candidates(),
                target_molecules=3,
                target_reactions=2,
                growth_mode="connected",
                attempts=1,
                canonicalize=False,
                target_isomer_relations=(50, 80),
                target_oligomer_relations=(60, 80),
            )

        self.assertEqual(selected.metadata["target_isomer_relations"], [50, 80])
        self.assertEqual(selected.metadata["target_oligomer_relations"], [60, 80])
        self.assertEqual(
            selected.metadata["obligatory_relation_analysis"]["isomer_relations"],
            60,
        )

    def test_obligatory_relation_range_excludes_its_bounds(self):
        with patch(
            "syndoku.benchmarks.mod_network_control.analyse_obligatory_relations",
            return_value={
                "n_io_groups": 4,
                "isomer_relations": 50,
                "oligomer_relations": 70,
            },
        ):
            with self.assertRaisesRegex(
                NetworkTargetError,
                "rejected_obligatory_relation_profiles",
            ):
                select_connected_subnetwork(
                    self._symmetric_candidates(),
                    target_molecules=3,
                    target_reactions=2,
                    growth_mode="connected",
                    attempts=1,
                    canonicalize=False,
                    target_isomer_relations=(50, 80),
                )

    def test_obligatory_relation_densities_are_controlled_and_recorded(self):
        with patch(
            "syndoku.benchmarks.mod_network_control.analyse_obligatory_relations",
            return_value={
                "n_io_groups": 2,
                "isomer_relations": 1,
                "oligomer_relations": 2,
            },
        ):
            selected = select_connected_subnetwork(
                self._symmetric_candidates(),
                target_molecules=3,
                target_reactions=2,
                growth_mode="connected",
                attempts=1,
                canonicalize=False,
                target_isomer_density_percent=(30, 40),
                target_oligomer_density_percent=(60, 70),
            )

        self.assertEqual(
            selected.metadata["target_isomer_density_percent"],
            [30.0, 40.0],
        )
        self.assertEqual(
            selected.metadata["target_oligomer_density_percent"],
            [60.0, 70.0],
        )
        analysis = selected.metadata["obligatory_relation_analysis"]
        self.assertEqual(analysis["possible_entity_pairs"], 3)
        self.assertAlmostEqual(analysis["isomer_density_percent"], 100.0 / 3.0)
        self.assertAlmostEqual(analysis["oligomer_density_percent"], 200.0 / 3.0)

    def test_obligatory_relation_density_mismatch_is_rejected(self):
        with patch(
            "syndoku.benchmarks.mod_network_control.analyse_obligatory_relations",
            return_value={
                "n_io_groups": 1,
                "isomer_relations": 1,
                "oligomer_relations": 0,
            },
        ):
            with self.assertRaisesRegex(
                NetworkTargetError,
                "rejected_obligatory_density_profiles",
            ):
                select_connected_subnetwork(
                    self._symmetric_candidates(),
                    target_molecules=3,
                    target_reactions=2,
                    growth_mode="connected",
                    attempts=1,
                    canonicalize=False,
                    target_isomer_density_percent=(40, 50),
                )

    def test_obligatory_relation_density_range_is_validated(self):
        for invalid_range in ((-1, 10), (10, 101), (20, 10), (10, 10)):
            with self.subTest(invalid_range=invalid_range):
                with self.assertRaises(ValueError):
                    select_connected_subnetwork(
                        self._symmetric_candidates(),
                        target_molecules=3,
                        target_reactions=2,
                        target_isomer_density_percent=invalid_range,
                    )

    def test_mismatched_profile_retries_then_raises(self):
        with self.assertRaisesRegex(
            NetworkTargetError,
            "rejected_symmetry_profiles",
        ):
            select_connected_subnetwork(
                self._symmetric_candidates(),
                target_molecules=3,
                target_reactions=2,
                growth_mode="connected",
                attempts=2,
                canonicalize=False,
                target_symmetry_orbit_sizes=(3,),
            )

    def test_molecule_only_target_can_add_internal_reaction_for_symmetry(self):
        symmetric_base = self._symmetric_candidates()
        selected = select_connected_subnetwork(
            (ConcreteReaction(("N",), ("O",)),),
            base_reactions=symmetric_base,
            target_molecules=3,
            growth_mode="connected",
            attempts=1,
            canonicalize=False,
            target_symmetry_orbits=0,
        )

        self.assertEqual(selected.n_molecules, 3)
        self.assertEqual(selected.n_reactions, 3)
        self.assertEqual(selected.metadata["symmetry_analysis"]["n_orbits"], 0)

    def test_conflicting_orbit_targets_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "conflicts"):
            select_connected_subnetwork(
                self._symmetric_candidates(),
                target_molecules=3,
                target_reactions=2,
                target_symmetry_orbits=2,
                target_symmetry_orbit_sizes=(2,),
            )

    def test_default_selection_does_not_run_or_record_symmetry(self):
        selected = select_connected_subnetwork(
            self._symmetric_candidates(),
            target_molecules=3,
            target_reactions=2,
            growth_mode="connected",
            attempts=1,
            canonicalize=False,
        )

        self.assertNotIn("symmetry_analysis", selected.metadata)


class TestConcreteNetworkHelpers(unittest.TestCase):
    """Test concrete network representation and conversion utilities."""

    def test_reaction_and_network_serialization(self):
        """Round-trip reactions and selected networks through mappings and JSON."""
        reaction = ConcreteReaction(
            ("B", "A"),
            ("C",),
            rule_ids=("r1",),
            dg_edge_id=3,
        )
        self.assertEqual(reaction.entities, {"A", "B", "C"})
        self.assertEqual(reaction.key, (("A", "B"), ("C",)))
        self.assertEqual(reaction.text(), "B.A>>C")
        self.assertEqual(ConcreteReaction.from_dict(reaction.to_dict()), reaction)
        self.assertEqual(
            ConcreteReaction.from_dict({"reaction_smiles": "A.B>>C"}).key,
            reaction.key,
        )
        with self.assertRaises(ValueError):
            ConcreteReaction.from_dict({})
        with self.assertRaises(ValueError):
            ConcreteReaction((), ("A",))

        network = SelectedNetwork((reaction,), ("A",), {"source": "test"})
        self.assertEqual(network.n_molecules, 3)
        self.assertEqual(network.n_reactions, 1)
        restored = SelectedNetwork.from_dict(network.to_dict())
        self.assertEqual(restored.reactions, network.reactions)
        with self.assertRaises(TypeError):
            SelectedNetwork.from_dict({"reactions": [1]})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "network.json"
            network.to_json(path)
            self.assertEqual(
                SelectedNetwork.from_json(path).reactions,
                network.reactions,
            )

    def test_parsing_coercion_and_resolution(self):
        """Parse concrete and abstract reactions and reject malformed inputs."""
        parsed = parse_concrete_reaction(
            "B.A>>C",
            canonicalizer=lambda value: value.lower(),
        )
        self.assertEqual(parsed.lhs, ("a", "b"))
        with self.assertRaises(ValueError):
            parse_concrete_reaction("A-B")
        with self.assertRaises(ValueError):
            parse_concrete_reaction("A>>")
        original = SelectedNetwork((parsed,))
        self.assertIs(coerce_network(original), original)
        self.assertEqual(coerce_network([parsed]).reactions, (parsed,))
        with self.assertRaises(TypeError):
            coerce_network([1])
        self.assertEqual(_parse_abstract_side("2A+B"), [(2, "A"), (1, "B")])
        with self.assertRaises(ValueError):
            _parse_abstract_side("2")
        resolved = _resolve_abstract_reaction("2A>>B", {"A": "C", "B": "CC"})
        self.assertEqual(resolved.lhs, ("C", "C"))
        with self.assertRaises(KeyError):
            _resolve_abstract_reaction("A>>B", {"A": "C"})
        with self.assertRaises(ValueError):
            _resolve_abstract_reaction("A-B", {})

    def test_patterns_and_analysis_inputs(self):
        """Classify patterns and normalize supported analysis input shapes."""
        one = ConcreteReaction(("A",), ("B",))
        many = ConcreteReaction(("A",), ("B", "C"))
        self.assertEqual(classify_concrete_reaction_pattern(one), "one_to_one")
        self.assertEqual(concrete_reaction_to_reaction(one).rxn_str, "A>>B")
        ratios = normalize_reaction_pattern_ratios((1, 1, 2))
        self.assertEqual(sum(ratios.values()), 4)
        self.assertEqual(sum(reaction_pattern_target_counts(7, ratios).values()), 7)
        with self.assertRaises(ValueError):
            normalize_reaction_pattern_ratios((1, 2))
        with self.assertRaises(ValueError):
            normalize_reaction_pattern_ratios((0, 0, 0))
        with self.assertRaises(ValueError):
            normalize_reaction_pattern_ratios((1, -1, 1))
        with self.assertRaises(ValueError):
            reaction_pattern_target_counts(-1, ratios)
        analysis = analyse_reaction_patterns([one, many])
        self.assertEqual(analysis["n_reactions"], 2)
        self.assertEqual(len(_extract_analysis_reactions({"reactions": ["A>>B"]})), 1)
        with self.assertRaises(ValueError):
            _extract_analysis_reactions({})
        with self.assertRaises(TypeError):
            _extract_analysis_reactions("A>>B")
        with self.assertRaises(TypeError):
            _extract_analysis_reactions([1])

    def test_example_cleaning_and_validation(self):
        """Resolve benchmark examples, merge duplicates, and validate topology."""
        data = {
            "examples": [
                {
                    "ground_truth": {"A": "C", "B": "N"},
                    "network": {"reactions": ["A>>B"]},
                    "seed_molecules": ["C"],
                }
            ]
        }
        network = network_from_syndoku_example(data, canonicalize=False)
        self.assertEqual(network.reactions[0].text(), "C>>N")
        with self.assertRaises(ValueError):
            network_from_syndoku_example({})
        with self.assertRaises(TypeError):
            network_from_syndoku_example({"examples": [1]})
        with self.assertRaises(ValueError):
            network_from_syndoku_example({"examples": [{}]})

        first = ConcreteReaction(("A",), ("B",), ("r1",))
        duplicate = ConcreteReaction(("A",), ("B",), ("r2",))
        identity = ConcreteReaction(("A",), ("A",))
        cleaned = clean_concrete_reactions(
            [first, duplicate, identity],
            canonicalize=False,
        )
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0].rule_ids, ("r1", "r2"))
        validate_concrete_network(
            cleaned,
            target_molecules=2,
            target_reactions=1,
            required_molecules=["A"],
        )
        with self.assertRaises(ValueError):
            validate_concrete_network([])
        with self.assertRaises(ValueError):
            validate_concrete_network(cleaned, target_molecules=3)
        with self.assertRaises(ValueError):
            validate_concrete_network(cleaned, target_reactions=2)
        with self.assertRaises(ValueError):
            validate_concrete_network(cleaned, required_molecules=["Z"])
        disconnected = (
            ConcreteReaction(("A",), ("B",)),
            ConcreteReaction(("C",), ("D",)),
        )
        with self.assertRaises(ValueError):
            validate_concrete_network(disconnected)
        self.assertEqual(
            len(_connected_components({"A": {"B"}, "B": {"A"}, "C": set()})),
            2,
        )


if __name__ == "__main__":
    unittest.main()
