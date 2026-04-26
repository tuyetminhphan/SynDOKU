
from partialunk import Problem, RuleGuidedPartialSolver, SolveOptions, SynReactorBackend
from partialunk.chem import canonical_smiles


def test_generated_bridge_label_selected_before_unrelated_frontier():
    """Regression for the 5-pool toy case.

    The correct B=O and C=CCCCO are absent from the initial pool.  The solver
    must first assign F so F>>G+B can generate/narrow B, then assign B before
    forcing C from its original pool-only domain.  A pure immediate-frontier
    selector misses this path.
    """

    data = {
        "reactions": [
            "A+B>>C+D",
            "C>>E+B",
            "E+B>>F",
            "F>>G+B",
            "G+D>>H",
        ],
        "rules": {
            "r1": "[C:1][Cl:2].[H:3][OH:4]>>[C:1][OH:4].[H:3][Cl:2]",
            "r2": "[C:1]([H:3])[C:2][OH:4]>>[C:1]=[C:2].[H:3][OH:4]",
            "r3": "[C:1]=[C:2].[H:3][OH:4]>>[C:1]([H:3])[C:2][OH:4]",
            "r4": "[C:1]=[C:2].[H:3][Cl:4]>>[C:1]([H:3])[C:2][Cl:4]",
        },
        "pool": ["CCCCCl", "Cl", "CCC=C", "CCC(O)C", "CC=CC"],
    }
    problem = Problem.from_dict(data)

    rule_name = {v: k for k, v in data["rules"].items()}

    def executor(rule_smirks, reactants, direction):
        assert direction == "forward"
        rname = rule_name[rule_smirks]
        rt = tuple(reactants)

        if rname == "r1" and set(rt) == {canonical_smiles("CCCCCl"), canonical_smiles("O")}:
            return [(canonical_smiles("CCCCO"), canonical_smiles("Cl"))]
        if rname == "r2" and rt == (canonical_smiles("CCCCO"),):
            return [(canonical_smiles("CCC=C"), canonical_smiles("O"))]
        if rname == "r2" and rt == (canonical_smiles("CCC(O)C"),):
            return [(canonical_smiles("CC=CC"), canonical_smiles("O"))]
        if rname == "r3" and set(rt) == {canonical_smiles("CCC=C"), canonical_smiles("O")}:
            return [(canonical_smiles("CCC(O)C"),)]
        if rname == "r4" and set(rt) == {canonical_smiles("CC=CC"), canonical_smiles("Cl")}:
            return [(canonical_smiles("CCC(Cl)C"),)]
        return []

    result = RuleGuidedPartialSolver(
        problem,
        backend=SynReactorBackend(executor=executor),
        options=SolveOptions(
            max_solutions=5,
            max_states=100_000,
            allow_generated=True,
            require_all_pool_used=True,
            allow_reuse=False,
            allow_rule_reverse=False,
            enforce_forward_validation=True,
            allow_output_permutations=True,
            branch_variable_width=8,
            branch_only_frontier_letters=True,
            rule_aware_frontier=True,
            include_constrained_letters_in_frontier=True,
            use_orbits=False,
            use_formula_pruning=False,
            use_partial_order=False,
            check_formula_balance=False,
            keep_traces=True,
        ),
    ).solve()

    expected = {
        "A": canonical_smiles("CCCCCl"),
        "B": canonical_smiles("O"),
        "C": canonical_smiles("CCCCO"),
        "D": canonical_smiles("Cl"),
        "E": canonical_smiles("CCC=C"),
        "F": canonical_smiles("CCC(O)C"),
        "G": canonical_smiles("CC=CC"),
        "H": canonical_smiles("CCC(Cl)C"),
    }

    assert result.certificate["status"] == "SOLVED"
    assert expected in result.solutions
