from partialunk import Problem, RuleGuidedPartialSolver, SolveOptions, SynReactorBackend


def test_solver_uses_only_supplied_synreactor_executor():
    calls = []

    def executor(rule_smirks, reactants, direction):
        calls.append((rule_smirks, tuple(reactants), direction))
        # tiny executor for infrastructure test only; chemistry is not in package source
        if direction == "forward" and tuple(reactants) == ("C",):
            return [("CO",)]
        if direction == "reverse" and tuple(reactants) == ("CO",):
            return [("C",)]
        return []

    data = {
        "reactions": ["X>>Y"],
        "rules": {"rule": "C>>CO"},
        "pool": ["C", "CO"],
    }
    problem = Problem.from_dict(data)

    result = RuleGuidedPartialSolver(
        problem,
        backend=SynReactorBackend(executor=executor, canonicalize_output=False),
        options=SolveOptions(
            max_solutions=2,
            allow_generated=False,
            require_all_pool_used=True,
            use_orbits=False,
            use_partial_order=False,
            use_formula_pruning=False,
            check_formula_balance=False,
            allow_output_permutations=True,
        ),
    ).solve()

    assert result.certificate["status"] == "SOLVED"
    assert {"X": "C", "Y": "CO"} in result.solutions
    assert calls


def test_backend_constructs_synreactor_like_user_example():
    from partialunk import SynReactorBackend
    from partialunk.model import RuleSpec

    calls = []

    class FakeSynReactor:
        def __init__(self, substrate, template, invert, explicit_h, strategy):
            calls.append({
                "substrate": substrate,
                "template": template,
                "invert": invert,
                "explicit_h": explicit_h,
                "strategy": strategy,
            })
            if invert:
                # input is product/target; return precursor side as opposite side
                self.smarts_list = ["CC=O.CC=O>>CC=CC=O.O"]
            else:
                # input is precursor side; return product side as opposite side
                self.smarts_list = ["CC=O.CC=O>>CC=CC=O.O"]

    class FakeStandardize:
        def fit(self, value, remove_aam=True):
            return value

    backend = SynReactorBackend(
        synreactor_cls=FakeSynReactor,
        standardizer=FakeStandardize(),
        canonicalize_output=True,
        canonicalize_input=True,
    )
    rule = RuleSpec("aldol", "[C:2]=[O:3].[C:4]([H:7])[H:8]>>[C:2]=[C:4].[O:3]([H:7])[H:8]")

    fw = backend.apply(rule, ["CC=O", "CC=O"], direction="forward")
    assert ("CC=CC=O", "O") in fw
    assert calls[-1]["invert"] is False
    assert calls[-1]["explicit_h"] is True
    assert calls[-1]["strategy"] == "bt"

    bw = backend.apply(rule, ["CC=CC=O", "O"], direction="reverse")
    assert ("CC=O", "CC=O") in bw
    assert calls[-1]["invert"] is True
    assert calls[-1]["explicit_h"] is False
    assert calls[-1]["strategy"] == "comp"
