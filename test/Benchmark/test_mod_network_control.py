import unittest

from syndoku.Benchmark.mod_network_control import (
    ConcreteReaction,
    NetworkTargetError,
    SelectedNetwork,
    analyse_symmetry_orbits,
    select_connected_subnetwork,
)
from syndoku.Opt.problem import Problem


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
        # A directed path A>>B>>C has no nontrivial species orbit.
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
        self.assertEqual(symmetric_analysis["n_symmetric_species"], 2)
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

    def test_problem_keeps_coupled_group_orbits(self):
        reactions = ("A>>B", "C>>D", "B>>E", "D>>E")

        orbits = Problem._detect_symmetry_orbits(
            reactions,
            letters=("A", "B", "C", "D", "E"),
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


if __name__ == "__main__":
    unittest.main()
