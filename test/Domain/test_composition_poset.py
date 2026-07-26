from types import SimpleNamespace

from syndoku.Chem.formula import HillFormula
from syndoku.Chem.reaction import Reaction
from syndoku.Domain.composition_poset import CompositionPoset, CompositionPosetPruner
from syndoku.Domain.domain import Domain
from syndoku.Domain.domain_pruner import DomainPruner


def _formula(**elements):
    return HillFormula(elements=elements, charge=None)


def _problem(reaction, formulas):
    rx = Reaction.parse(reaction)
    letters = tuple(sorted(rx.species))
    return SimpleNamespace(
        letters=letters,
        reactions=(rx,),
        fpool=formulas,
        allow_unknown=False,
        unknown_token="__UNKNOWN__",
        conservation_law=SimpleNamespace(io_groups=()),
        domain=lambda: Domain.from_mapping({letter: formulas for letter in letters}),
        domain_from_mapping=Domain.from_mapping,
    )


def _prune(problem, *, enabled=True, assigned=None, composition_before_io=True):
    return DomainPruner(
        mass_pruning=False,
        composition_poset_pruning=enabled,
        composition_poset_before_io=composition_before_io,
        io_pruning=False,
        split_merge_pruning=False,
        exhaustive_formula_pruning=False,
    ).iterative_prune(
        problem,
        assigned=assigned,
        affected_only=False,
        max_iters=10,
    )


def test_poset_groups_isomers_and_stores_hasse_dag():
    counts = {
        "hydrogen": {"H": 2},
        "oxygen": {"O": 1},
        "water-a": {"H": 2, "O": 1},
        "water-b": {"H": 2, "O": 1},
    }
    poset = CompositionPoset.build(counts, ("H", "O"))

    assert poset.candidate_to_node["water-a"] == poset.candidate_to_node["water-b"]
    water = poset.candidate_to_node["water-a"]
    hydrogen = poset.candidate_to_node["hydrogen"]
    oxygen = poset.candidate_to_node["oxygen"]
    assert (hydrogen, water) in poset.dag_edges
    assert (oxygen, water) in poset.dag_edges


def test_single_side_dag_arc_consistency_reduces_initial_domains():
    formulas = {
        "hydrogen": _formula(H=2),
        "oxygen": _formula(O=1),
        "water": _formula(H=2, O=1),
    }
    problem = _problem("A+B>>C", formulas)

    baseline = _prune(problem, enabled=False)
    pruned = _prune(problem, enabled=True)

    assert {letter: len(values) for letter, values in baseline.items()} == {
        "A": 3,
        "B": 3,
        "C": 3,
    }
    assert set(pruned["A"]) == {"hydrogen", "oxygen"}
    assert set(pruned["B"]) == {"hydrogen", "oxygen"}
    assert pruned["C"] == ["water"]


def test_almost_assigned_rule_uses_exact_residual_and_keeps_isomers():
    formulas = {
        "hydrogen": _formula(H=2),
        "oxygen": _formula(O=1),
        "water-a": _formula(H=2, O=1),
        "water-b": _formula(H=2, O=1),
    }
    problem = _problem("A+B>>C", formulas)

    pruned = _prune(
        problem,
        enabled=True,
        assigned={"A": "hydrogen", "B": "oxygen"},
    )

    assert set(pruned["C"]) == {"water-a", "water-b"}


def test_semi_assigned_rule_queries_non_candidate_residual_vector():
    formulas = {
        "carbon": _formula(C=1),
        "oxygen": _formula(O=1),
        "carbon-dioxide": _formula(C=1, O=2),
        "source": _formula(C=2, O=3),
        "residual-too-large": _formula(C=2, O=2),
    }
    problem = _problem("A>>D+B+C", formulas)

    pruned = _prune(
        problem,
        enabled=True,
        assigned={"A": "source", "D": "carbon"},
    )

    assert "residual-too-large" not in pruned["B"]
    assert "residual-too-large" not in pruned["C"]
    # General bounds consistency additionally proves that bare carbon cannot
    # be paired with any remaining candidate to fill the C1O3 residual.
    expected = {"oxygen", "carbon-dioxide"}
    assert set(pruned["B"]) == expected
    assert set(pruned["C"]) == expected


def test_composition_and_io_orders_reach_same_fixed_point():
    formulas = {
        "hydrogen": _formula(H=2),
        "oxygen": _formula(O=1),
        "water": _formula(H=2, O=1),
    }
    problem = _problem("A+B>>C", formulas)

    composition_first = _prune(problem, composition_before_io=True)
    io_first = _prune(problem, composition_before_io=False)

    assert composition_first == io_first


def test_general_reaction_prunes_without_any_assigned_species():
    counts = {
        "c1": {"C": 1},
        "c2": {"C": 2},
        "c8": {"C": 8},
        "c9": {"C": 9},
        "c14": {"C": 14},
        "c15": {"C": 15},
    }
    poset = CompositionPoset.build(counts, ("C",))
    pruner = CompositionPosetPruner(poset)

    updates, contradiction = pruner.prune(
        Reaction.parse("A+B>>C+D"),
        working={
            "A": ["c8", "c9"],
            "B": ["c8", "c9"],
            "C": ["c8", "c14", "c15"],
            "D": ["c1", "c2"],
        },
        assigned={},
    )

    assert not contradiction
    assert updates["C"] == ["c14", "c15"]


def test_two_by_two_relation_transfer_infers_opposite_pair_order():
    counts = {
        "c1": {"C": 1},
        "c2": {"C": 2},
        "c3": {"C": 3},
        "c4": {"C": 4},
    }
    poset = CompositionPoset.build(counts, ("C",))
    pruner = CompositionPosetPruner(poset)

    updates, contradiction = pruner.prune(
        Reaction.parse("A+B>>C+D"),
        working={
            "A": ["c3"],
            "B": ["c1", "c3", "c4"],
            "C": ["c1"],
            "D": ["c2", "c3"],
        },
        assigned={"A": "c3", "C": "c1"},
    )

    assert not contradiction
    assert updates["B"] == ["c1"]
    assert updates["D"] == ["c3"]
