# SynDOKU

SynDOKU addresses the constrained realizability of abstract reaction
networks. Given an abstract network and a set of known molecules, it finds a
bijection from abstract entities to molecules such that every assigned
reaction is atom-balanced. The assignment may additionally be constrained by
a prescribed set of graph-transformation rules.

This balanced-bijection problem is NP-complete. SynDOKU solves practical
instances with a backtrack-and-prune algorithm inspired by the VF2 family of
subgraph-isomorphism algorithms. Constraint propagation reduces candidate
domains throughout the search, while chemical validation rejects assignments
that violate atom balance or the allowed reaction rules.


## Backtracking solver

Load one of the bundled problems and pass it to the backtracking solver:

```python
from syndoku.models import ProblemJSON
from syndoku.validation.atom_balance import AtomBalance
from syndoku.solvers import make_solver

problem, _ = ProblemJSON.load(
    "data/toy_instances.json",
    example_id="ex_1",
)

solver = make_solver("bt", atom=AtomBalance())
result = solver.solve(problem, stop_at_first=True)
print(result.solutions)
```

The implementation is available as
`syndoku.solvers.backtrack.BacktrackSolver`.

### Run your own problem

The included [`run_backtrack.py`](run_backtrack.py) script accepts a problem
in JSON format. For example, the `ex_9` network and molecules from
`data/toy_instances.json` can be written explicitly in the new schema:

```json
{
  "schema_version": 2,
  "network": {
    "reactions": [
      "A+B>>C",
      "C+D>>E",
      "E+F>>G"
    ]
  },
  "molecules": [
    {"id": "C#C", "formula": "C2H2", "smiles": "C#C"},
    {"id": "[H][H]", "formula": "H2", "smiles": "[H][H]"},
    {"id": "C=C", "formula": "C2H4", "smiles": "C=C"},
    {"id": "[H]C#N", "formula": "CHN", "smiles": "[H]C#N"},
    {"id": "CCC#N", "formula": "C3H5N", "smiles": "CCC#N"},
    {"id": "O", "formula": "H2O", "smiles": "O"},
    {"id": "CCC(=O)N", "formula": "C3H7NO", "smiles": "CCC(=O)N"}
  ],
  "rules": []
}
```

Save this as `ex_9.json`, then run it from the repository root:

```bash
python run_backtrack.py ex_9.json
```

The script stops after the first valid assignment. Use `--all-solutions` to
continue the search, or select an entry from a multi-example file with
`--example-id`:

```bash
python run_backtrack.py data/toy_instances.json --example-id ex_9
```

The scientific `Problem` contains an abstract reaction `network`, a unified
library of candidate `molecules`, and optional graph-transformation `rules`.
Its abstract `entities` are inferred from the network. When rules are
provided, the script automatically enables both atom-balance and rule
validation.

Problems can also be constructed directly:

```python
from syndoku.models import ProblemBuilder

problem = ProblemBuilder.from_strings(
    reactions=[
        "A+B>>C",
        "C+D>>E",
        "E+F>>G",
    ],
    molecular_structures=[
        "C#C",
        "[H][H]",
        "C=C",
        "[H]C#N",
        "CCC#N",
        "O",
        "CCC(=O)N",
    ],
    rules={},
)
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
