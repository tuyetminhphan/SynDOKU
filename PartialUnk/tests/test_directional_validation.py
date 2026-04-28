
from partialunk import Problem, RuleGuidedPartialSolver, SolveOptions, SynReactorBackend


def test_final_forward_validation_rejects_reverse_supported_assignment():
    """A reverse/inverse frontier should not count as directed final support."""
    def executor(rule_smirks, reactants, direction):
        # Rule: C.O -> CO.N. The implicit reverse can infer C,O from CO,N,
        # but directed final validation must still reject the swapped direction.
        if direction == "forward" and tuple(reactants) == ("C", "O"):
            return [("CO", "N")]
        if direction == "reverse" and tuple(reactants) == ("CO", "N"):
            return [("C", "O")]
        return []

    data = {
        "reactions": ["A+B>>C+D"],
        "rules": {"r": "C.O>>CO.N"},
        "pool": ["C", "O", "CO", "N"],
    }
    problem = Problem.from_dict(data)

    result = RuleGuidedPartialSolver(
        problem,
        backend=SynReactorBackend(executor=executor, canonicalize_output=False, canonicalize_input=False),
        options=SolveOptions(
            max_solutions=10,
            allow_generated=False,
            require_all_pool_used=True,
            allow_reuse=False,
            allow_rule_reverse=True,       # reverse inference is allowed
            enforce_forward_validation=True,  # but final graph direction is strict
            allow_output_permutations=False,
            use_orbits=False,
            use_partial_order=False,
            use_formula_pruning=False,
            check_formula_balance=False,
            keep_traces=True,
        ),
    ).solve()

    assert result.certificate["status"] == "SOLVED"
    assert {"A": "C", "B": "O", "C": "CO", "D": "N"} in result.solutions
    assert {"A": "CO", "B": "N", "C": "C", "D": "O"} not in result.solutions


def test_directional_pool_with_explicit_rules_prefers_no_implicit_reverse():
    def executor(rule_smirks, reactants, direction):
        if direction == "forward" and tuple(reactants) == ("C",):
            return [("CO",)]
        if direction == "reverse" and tuple(reactants) == ("CO",):
            return [("C",)]
        return []

    data = {"reactions": ["A>>B"], "rules": {"r": "C>>CO"}, "pool": ["C", "CO"]}
    problem = Problem.from_dict(data)

    result = RuleGuidedPartialSolver(
        problem,
        backend=SynReactorBackend(executor=executor, canonicalize_output=False, canonicalize_input=False),
        options=SolveOptions(
            max_solutions=10,
            allow_generated=False,
            require_all_pool_used=True,
            allow_reuse=False,
            allow_rule_reverse=False,
            enforce_forward_validation=True,
            use_orbits=False,
            use_partial_order=False,
            use_formula_pruning=False,
            check_formula_balance=False,
        ),
    ).solve()

    assert result.solutions == [{"A": "C", "B": "CO"}]
