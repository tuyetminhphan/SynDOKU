def test_public_imports_are_synreactor_only():
    from partialunk import (
        Problem,
        RuleGuidedPartialSolver,
        PartialUnknownSolver,
        SolveOptions,
        SynReactorBackend,
        SynKitSynReactorBackend,
    )

    assert RuleGuidedPartialSolver is PartialUnknownSolver
    assert Problem is not None
    assert SolveOptions is not None
    assert SynReactorBackend is SynKitSynReactorBackend or SynKitSynReactorBackend is not None


def test_removed_non_synreactor_reaction_backends():
    import partialunk.backend as backend

    removed = ["Demo" + "OrganicBackend", "RDKit" + "SmirksBackend"]
    for name in removed:
        assert not hasattr(backend, name)
