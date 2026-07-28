# SynDOKU

SynDOKU reconstructs species assignments in reaction networks using
constraint propagation, backtracking, exhaustive enumeration, or MILP.

## Supported solvers

Use the solver factory as the stable public API:

```python
from syndoku.validation.atom_balance import AtomBalance
from syndoku.solvers import make_solver
from syndoku.validation.template_validation import TemplateValidation

atom = AtomBalance()
temp = TemplateValidation()

backtrack = make_solver("bt", atom=atom, temp=temp)
partial = make_solver("partial", atom=atom, temp=temp)
milp = make_solver("milp", atom=atom, temp=temp)
exhaustive = make_solver("enum", atom=atom, temp=temp)
```

The supported implementations are:

- `solvers.backtrack.BacktrackSolver`
- `solvers.partial.PartialSolver`
- `solvers.milp.MILPSolver`
- `solvers.exhaustive.ExhaustiveSolver`

Use `partial` when species information may be missing. Unknown-specific options
belong to this solver; template propagation remains available on the standard
backtracking solver.

```python
from syndoku.templates.backend import SynReactorBackend

partial = make_solver(
    "partial",
    atom=atom,
    temp=temp,
    rule_backend=SynReactorBackend(),
    unknown_token="__UNKNOWN__",
)
result = partial.solve(problem)
```

## Benchmarks

Run the KEGG M00001 benchmark with:

```bash
python -m syndoku.benchmarks.kegg --configs B15
```

Run all NOG backtracking ablations (`B0` through `B16`) on every seeded
network with:

```bash
python -m syndoku.benchmarks.nog.run_ablation
```

The runner checkpoints to `results/nog_ablation/ablation.csv` and resumes by
default. Use `--configs`, `--sizes`, or `--seeds` to run a subset.

Inspect NOG MILP options with:

```bash
python -m syndoku.benchmarks.milp.run_nog --help
```

## MILP baseline

The `milp` backend is the optimized PuLP/CBC baseline. It applies the same
domain pruning used by the backtracking solver, builds one strengthened
assignment model, and adds enumeration cuts incrementally.

```python
from syndoku.validation.atom_balance import AtomBalance
from syndoku.solvers.factory import make_solver

milp = make_solver(
    "milp",
    atom=AtomBalance(),
    objective="zero",
)
result = milp.solve(problem, stop_at_first=False)
print(result.elapsed_sec, result.solutions, result.info)
```

Use the same `stop_at_first` value for both solvers when timing them. Full
enumeration requires one MILP solve per returned assignment plus a final
infeasibility proof; first-solution timing is usually the cleaner comparison of
search performance. Set `mip_msg=True` to inspect CBC logs, or pass a custom
PuLP solver with `pulp_solver=...`.
