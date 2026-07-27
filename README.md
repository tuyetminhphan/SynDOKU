# SynDOKU

## MILP baseline

The `milp` backend is the optimized PuLP/CBC baseline. It applies the same
domain and mass-poset pruning used by the backtracking solver, builds one
strengthened assignment model, and adds enumeration cuts incrementally.

```python
from syndoku.Constraint.atom_balance import AtomBalance
from syndoku.Solver.solver import make_solver

milp = make_solver(
    "milp",
    constraints=[AtomBalance()],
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
