# PartialUnk v0.10.0 notes

This release fixes the generated-frontier search issue seen in the 5-pool toy
case.  The previous selector kept only labels that immediately completed a
reaction side.  After `F>>G+B`, however, the useful bridge labels `B` and `G`
are only *constrained/generated*; assigning `B` is needed before `A+B>>C+D` can
fire.  v0.10.0 therefore uses a rule-aware and constraint-aware selector:

- RHS singleton sides are not treated as productive when reverse inference is disabled.
- Labels whose domains were narrowed by SynReactor tuples remain selectable.
- The solver can branch over these bridge labels even with `branch_only_frontier_letters=True`.

Recommended options for generated-molecule cases:

```python
SolveOptions(
    allow_generated=True,
    require_all_pool_used=True,
    allow_rule_reverse=False,
    enforce_forward_validation=True,
    allow_output_permutations=True,
    branch_variable_width=8,
    branch_only_frontier_letters=True,
    rule_aware_frontier=True,
    include_constrained_letters_in_frontier=True,
    formula_pruning_mode="safe",
    partial_order_mode="safe",
)
```


# PartialUnk

**PartialUnk** is a SynReactor-guided partial/complete assignment solver for
SynDOKU-style abstract reaction networks.

It solves problems of the form:

```text
abstract species/reaction bipartite graph
+ molecule pool
+ SynReactor rule/template pool
```

and searches for assignments

```text
abstract species label -> concrete molecule
abstract reaction node  -> supporting SynReactor template use
```

A reaction is propagated only when one whole side is complete.  The complete
side is passed to **SynKit SynReactor**, and the generated opposite side is used
to validate, constrain, or complete the abstract assignment.

## Important design choice

PartialUnk v0.9 contains **no hard-coded chemistry backend** and **no RDKit
reaction-SMIRKS execution backend**.

All molecular transformations go through:

```python
from synkit.Synthesis.Reactor.syn_reactor import SynReactor
```

exactly in the style:

```python
reactor = SynReactor(
    substrate="CC=O.CC=O",
    template="[C:2]=[O:3].[C:4]([H:7])[H:8]>>[C:2]=[C:4].[O:3]([H:7])[H:8]",
    invert=False,
    explicit_h=True,
    strategy="bt",
)
results = reactor.smarts_list
```

and reverse:

```python
reactor = SynReactor(
    substrate="CC=CC=O.O",
    template="[C:2]=[O:3].[C:4]([H:7])[H:8]>>[C:2]=[C:4].[O:3]([H:7])[H:8]",
    invert=True,
    explicit_h=False,
    strategy="comp",
)
precursors = reactor.smarts_list
```

SynReactor results are standardized with:

```python
from synkit.Chem.Reaction.standardize import Standardize
std.fit(rsmi, remove_aam=True)
```

when available.  RDKit is used only for canonical SMILES, formula, mass, and
atom-map cleanup; it is never used to apply reaction rules.


## Why v0.9 fixes generated-molecule cases

When `allow_generated=True`, the assignment problem is **not** a static
finite-domain CSP.  A species that is missing from the initial pool may become
available only after another complete-side reaction fires.

For example, in the chloride/alcohol benchmark:

```text
F >> G + B
```

assigning `F = CCC(O)C` lets SynReactor generate `G = CC=CC` and `B = O`.
Only after `B` is generated can the solver use:

```text
C >> E + B
```

in reverse to infer `C`.

Older versions selected a single deterministic next variable.  If they selected
`C` too early, the correct generated value was not yet in `C`'s domain.  v0.8
therefore branches over a small ordered set of **frontier variables** using:

```python
SolveOptions(
    branch_variable_width=8,
    branch_only_frontier_letters=True,
)
```

This is still efficient, but it avoids missing valid solutions simply because a
generated species was forced too early.

## Installation

```bash
pip install -e .
```

## Minimal notebook usage with your SynReactor

```python
from partialunk import Problem, RuleGuidedPartialSolver, SolveOptions, SynReactorBackend

data = {
    "reactions": ["A>>B", "C+B>>D"],
    "rules": {
        "r1": "[C:1]([C:2]=[O:3])[H:4]>>[C:1]=[C:2][O:3][H:4]",
        "r3": "[C:1]=[C:2][O:3][H:4].[O:5]=[C:6]>>[C:1]([C:2]=[O:3])[C:6][O:5][H:4]",
    },
    "pool": ["O=CCO", "OC=CO", "C=O", "O=CC(O)CO"],
}

problem = Problem.from_dict(data)

# This backend constructs SynReactor internally for every rule call.
backend = SynReactorBackend(
    explicit_h_forward=True,
    strategy_forward="bt",
    explicit_h_reverse=False,
    strategy_reverse="comp",
)

result = RuleGuidedPartialSolver(
    problem,
    backend=backend,
    options=SolveOptions(
        max_solutions=5,
        allow_generated=False,
        require_all_pool_used=True,
        allow_output_permutations=True,
        allow_rule_reverse=True,
        use_formula_pruning=True,
        formula_pruning_mode="domain",
        partial_order_mode="safe",
        keep_traces=True,
    ),
).solve()

print(result.certificate["status"])
print(result.certificate["reason"])
print(result.info)
result.solutions
```

## If you prefer an explicit wrapper

```python
from synkit.Synthesis.Reactor.syn_reactor import SynReactor
from synkit.Chem.Reaction.standardize import Standardize

std = Standardize()

def apply_synreactor(rule_smirks, reactants, direction):
    reactor = SynReactor(
        substrate=".".join(reactants),
        template=rule_smirks,
        invert=(direction == "reverse"),
        explicit_h=(direction == "forward"),
        strategy="bt" if direction == "forward" else "comp",
    )
    return [std.fit(x, remove_aam=True) for x in reactor.smarts_list]

backend = SynReactorBackend(executor=apply_synreactor)
```

## Ground-truth diagnostics

If a benchmark contains a `ground_truth` block, check whether your SynReactor
backend reproduces the labelled reactions **without using that information for
solving**:

```python
from partialunk import diagnose_ground_truth

diag = diagnose_ground_truth(problem, backend, options=SolveOptions(
    allow_output_permutations=True,
    allow_rule_reverse=True,
))
print(diag["all_supported"])
print(diag["unsupported_reactions"])
diag["unsupported"][:3]
```

This is the first thing to run when a large closed-pool case returns
`UNSOLVABLE`.  It distinguishes between:

- true search/pruning failure,
- missing/incompatible rules,
- SynReactor direction/order mismatch,
- output-order mismatch,
- over-aggressive domain pruning.

## Missing rule / partial mode

When the rule pool is incomplete, ask for partial solutions and rule-gap
certificates:

```python
result = RuleGuidedPartialSolver(
    bad_problem,
    backend=backend,
    options=SolveOptions(
        allow_generated=True,
        allow_partial_solutions=True,
        allow_rule_gaps=True,
        allow_rule_reverse=False,
        allow_output_permutations=True,
        partial_order_mode="safe",
        formula_pruning_mode="safe",
        keep_traces=True,
    ),
).solve()
```

Unexplained labels are filled with `__UNKNOWN__`, and the certificate contains
`rule_gap` events explaining which complete-side applications could not be
supported by the available rule pool.

## Efficiency features

- rule-use indexing by reaction-side arity,
- memoized SynReactor calls,
- MRV + rule-completion-gain variable selection,
- optional Hill-formula domain pruning,
- optional conservative mass partial order,
- optional species-orbit diagnostics and solution collapse,
- certificate output with rejection/failure reasons.

## Why not rely only on the Hasse diagram?

The Hasse/mass partial order is only a static feasibility filter.  It cannot
prove that a rule is chemically executable.  PartialUnk therefore uses the
partial order only as a cheap pruning layer and lets SynReactor decide actual
reaction applicability.


## Chloride/alcohol generated-molecule testcase

This is the case where the initial pool misses `O`, `CCCCO`, and `CCC(Cl)C`.
Use `allow_generated=True` and the v0.8 frontier-variable branching.

```python
from partialunk import Problem, RuleGuidedPartialSolver, SolveOptions, SynReactorBackend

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

backend = SynReactorBackend(
    explicit_h_forward=True,
    strategy_forward="bt",
    explicit_h_reverse=False,
    strategy_reverse="comp",
)

result = RuleGuidedPartialSolver(
    problem,
    backend=backend,
    options=SolveOptions(
        max_solutions=10,
        max_states=500_000,
        allow_generated=True,
        require_all_pool_used=True,
        allow_reuse=False,
        allow_rule_reverse=True,
        allow_output_permutations=True,
        branch_variable_width=8,
        branch_only_frontier_letters=True,
        formula_pruning_mode="safe",
        partial_order_mode="safe",
        keep_traces=True,
    ),
).solve()

print(result.certificate["status"])
print(result.certificate["reason"])
print(result.info)
result.solutions
```

Expected canonicalized assignment:

```python
{
    "A": "CCCCCl",
    "B": "O",
    "C": "CCCCO",
    "D": "Cl",
    "E": "C=CCC",
    "F": "CCC(C)O",
    "G": "CC=CC",
    "H": "CCC(C)Cl",
}
```


### Directional validation

PartialUnk distinguishes **frontier inference** from **final directed validation**.
A complete product side may be used to infer missing reactants when
`allow_rule_reverse=True`, but a final solution is accepted only if every
abstract reaction `lhs>>rhs` is supported by a **forward** SynReactor application
from the assigned lhs to the assigned rhs when `enforce_forward_validation=True`
(default). This prevents reverse-supported assignments such as swapping
water/HCl and alcohol/chloroalkane from being accepted as directed solutions.

For directional SynReactor rule pools, prefer:

```python
SolveOptions(
    allow_rule_reverse=False,
    enforce_forward_validation=True,
)
```

Use `allow_rule_reverse=True` only as an inference aid when you also want to
generate missing precursors from a complete product side.


## v0.11.0: fast closed-pool mode for large benchmarks

Large SynDOKU/Formose-style cases are slow if treated as a plain molecule CSP:
`302` species and `302` molecules would be impossible to search naively.  The
new closed-pool acceleration keeps reaction execution SynReactor-only but adds
two pruning layers before branching:

1. **Hill-formula domain pruning** over the abstract bipartite graph.
2. **SynReactor rule-support pruning** over small formula-filtered domains.

For complete-pool benchmarks, use:

```python
from partialunk import Problem, RuleGuidedPartialSolver, SolveOptions, SynReactorBackend

problem = Problem.from_dict(data["examples"][0])

backend = SynReactorBackend(
    explicit_h_forward=True,
    strategy_forward="bt",
    explicit_h_reverse=False,
    strategy_reverse="comp",
    suppress_synreactor_info=True,
)

options = SolveOptions(
    max_solutions=1,
    max_states=2_000_000,

    # The large benchmark pool is closed: one molecule per abstract species.
    # This lets PartialUnk safely use aggressive formula/rule-support pruning.
    closed_pool_mode="on",
    allow_generated=False,
    require_all_pool_used=True,

    allow_reuse=False,
    allow_rule_reverse=False,
    allow_separate_inverse_rules=False,
    enforce_forward_validation=True,
    allow_output_permutations=True,

    use_formula_pruning=True,
    formula_pruning_mode="domain",

    use_rule_support_pruning=True,
    rule_support_pruning_mode="domain",
    max_rule_support_domain_product=5_000,
    rule_support_formula_prefilter=True,

    partial_order_mode="safe",
    keep_traces=False,
)

result = RuleGuidedPartialSolver(problem, backend=backend, options=options).solve()
print(result.certificate["status"], result.certificate["reason"])
print(result.info)
```

If you intentionally remove a rule and want partial output with unresolved labels,
switch to partial mode:

```python
options = SolveOptions(
    allow_partial_solutions=True,
    allow_rule_gaps=True,
    allow_generated=True,
    closed_pool_mode="off",
    formula_pruning_mode="safe",
    rule_support_pruning_mode="off",
)
```

