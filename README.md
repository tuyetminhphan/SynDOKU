# SynDOKU

[![PyPI version](https://img.shields.io/pypi/v/syndoku.svg)](https://pypi.org/project/syndoku/)
[![Conda version](https://img.shields.io/conda/vn/tuyetminhphan/syndoku.svg)](https://anaconda.org/tuyetminhphan/syndoku)
[![Docker Pulls](https://img.shields.io/docker/pulls/tuyetminhphan/syndoku.svg)](https://hub.docker.com/r/tuyetminhphan/syndoku)
[![Docker Image Version](https://img.shields.io/docker/v/tuyetminhphan/syndoku/latest?label=container)](https://hub.docker.com/r/tuyetminhphan/syndoku)
[![License](https://img.shields.io/github/license/tuyetminhphan/SynDOKU.svg)](https://github.com/tuyetminhphan/SynDOKU/blob/main/LICENSE)
[![Release](https://img.shields.io/github/v/release/tuyetminhphan/SynDOKU.svg)](https://github.com/tuyetminhphan/SynDOKU/releases)
[![Last Commit](https://img.shields.io/github/last-commit/tuyetminhphan/SynDOKU.svg)](https://github.com/tuyetminhphan/SynDOKU/commits)
[![CI](https://github.com/tuyetminhphan/SynDOKU/actions/workflows/test-and-lint.yml/badge.svg?branch=main)](https://github.com/tuyetminhphan/SynDOKU/actions/workflows/test-and-lint.yml)
[![Documentation Status](https://readthedocs.org/projects/syndoku/badge/?version=latest)](https://syndoku.readthedocs.io/en/latest/)
[![Dependency PRs](https://img.shields.io/github/issues-pr-raw/tuyetminhphan/SynDOKU?label=dependency%20PRs)](https://github.com/tuyetminhphan/SynDOKU/pulls?q=is%3Apr+label%3Adependencies)
[![Stars](https://img.shields.io/github/stars/tuyetminhphan/SynDOKU.svg?style=social&label=Star)](https://github.com/tuyetminhphan/SynDOKU/stargazers)

SynDOKU addresses the constrained realizability of abstract reaction
networks. Given an abstract network and a set of candidate molecules, it
assigns a distinct candidate to each entity so every reaction is
atom-balanced. When structures and reaction templates are available, it can
also check whether the assigned reactions match the supplied transformation
rules.

This balanced-bijection problem is NP-complete. SynDOKU solves practical
instances with a backtrack-and-prune algorithm inspired by the VF2 family of
subgraph-isomorphism algorithms. Constraint propagation reduces candidate
domains throughout the search, while chemical validation rejects assignments
that violate atom balance or the allowed reaction rules.

## Installation

### Requirements

- Python 3.11 or newer
- NetworkX 3.5, pandas 2.0 or newer, RDKit 2024.3 or newer, and SymPy 1.14.0
- SynKit 1.6.1b1

SynTemp 1.0.3 or newer is optional and is used to build the KEGG M00001
benchmark data.

From the repository root, create and activate a Conda environment,
then install SynDOKU and its dependencies.

```bash
conda create -n syndoku python=3.11
conda activate syndoku
python -m pip install .
```

## Solve a reaction network

Example reaction network

```text
A+B>>C
C+D>>E
E+F>>G
```

### Python with SMILES

Supply candidate structures as SMILES. SynDOKU infers the entity labels
from the reaction strings and searches for atom-balanced assignments.
The builder stores candidates in a `MoleculeLibrary`, available as
`problem.molecules`. Its `formulas` and `structures` mappings are keyed by
candidate ID.

```python
from syndoku.models import ProblemBuilder
from syndoku.solvers.backtrack import BacktrackSolver
from syndoku.validation import AtomBalance

problem = ProblemBuilder.from_strings(
    reactions=["A+B>>C", "C+D>>E", "E+F>>G"],
    molecular_structures=["C#C", "[H][H]", "C=C", "[H]C#N", "CCC#N", "O", "CCC(=O)N"],
)
solver = BacktrackSolver(atom=AtomBalance())
result = solver.solve(problem)

for solution in result.solutions:
    print(solution)
```

### Python with formulas and a fixed assignment

For formula-only input, each formula string serves as its candidate ID.
Use `fixed_assignment` to pin known candidate IDs while the solver
completes the remaining assignments.

```python
from syndoku.models import ProblemBuilder
from syndoku.solvers.backtrack import BacktrackSolver
from syndoku.validation import AtomBalance

problem = ProblemBuilder.from_strings(
    reactions=["A+B>>C", "C+D>>E", "E+F>>G"],
    molecular_formulas=["C2H2", "H2", "C2H4", "CHN", "C3H5N", "H2O", "C3H7NO"],
)
solver = BacktrackSolver(atom=AtomBalance())
result = solver.solve(problem, fixed_assignment={"A": "C2H2"})

print(result.solutions)
# [{'A': 'C2H2', 'B': 'H2', 'C': 'C2H4', 'D': 'CHN',
#   'E': 'C3H5N', 'F': 'H2O', 'G': 'C3H7NO'}]
```

With formula-only input, a solution establishes elemental balance.

## JSON and command line

Save the formula-based problem as `problem.json`.

```json
{
  "network": {"reactions": ["A+B>>C", "C+D>>E", "E+F>>G"]},
  "molecules": ["C2H2", "H2", "C2H4", "CHN", "C3H5N", "H2O", "C3H7NO"],
  "fixed_assignment": {"A": "C2H2"}
}
```

```bash
syndoku problem.json
```

After the problem path, use
`--fixed-assignments` with space-separated `ENTITY=CANDIDATE` entries.

```bash
syndoku problem.json --fixed-assignments B=H2 C=C2H4
```

Values supplied on the command line combine with the JSON
`fixed_assignment` object. Conflicting values for the same entity raise
an input error. The optional JSON field `ground_truth` stores a reference
assignment for comparison.

The molecule list also accepts SMILES strings or objects with a `formula`
or `smiles` field. SynDOKU derives the formula from SMILES when needed.
To give a candidate a custom ID, use an object such as
`{"id": "acetylene", "smiles": "C#C"}`.
Use `ProblemJSON.dump()` to write a Python problem to JSON.

## Search options and chemical checks

### Enumerating solutions or stopping early

The Python solver and the CLI enumerate all valid assignments by default,
subject to the symmetry settings below. Use `--first-solution` on the
command line or set the Python solver's `stop_at_first` argument to `True`
when you only need one valid assignment. The solver stops as soon as an
assignment passes all enabled checks. If no assignment passes, it returns
an empty solution list. First-solution mode can save time when valid
assignments are plentiful, and the assignment it returns depends on search
order.

### Network conservation

Backtracking checks whether the network admits strictly positive entities
masses that balance every reaction. If the check fails, the solver returns
zero solutions with `result.info["termination"]` set to
`"nonconservative_network"`. You can also check an abstract network before
building a candidate set.

```python
from syndoku.chem.reaction import ReactionNetwork

network = ReactionNetwork.from_str(["A+B>>C", "C+D>>E", "E+F>>G"])
print(network.is_conservative())  # True

network = ReactionNetwork.from_str(["A>>B+C", "C>>A"])
print(network.is_conservative())  # False
```

### Symmetry reduction

The solver prunes equivalent assignments using entity permutations that
preserve the reaction network. Some permutations require multiple entity
labels to change together. With default symmetry settings, the
[Python with SMILES example](#python-with-smiles) returns one representative
because `A` and `B` are equivalent under a network symmetry. To enumerate
both labelings, construct
`BacktrackSolver` with `sbds=False, sbdd=False, lex_leader=False`.

A fixed assignment restricts the initial candidate domains and skips
symmetry pruning for that solve so the specified labels are respected.

### Reaction templates

Supply SMILES and a mapping from template IDs to atom-mapped reaction rules
to check transformations alongside elemental balance. This example checks
the hydrogenation of acetylene to ethylene.

```python
from syndoku.models import ProblemBuilder
from syndoku.solvers.backtrack import BacktrackSolver
from syndoku.validation import AtomBalance, TemplateValidation

problem = ProblemBuilder.from_strings(
    reactions=["A+B>>C"],
    molecular_structures=["C#C", "[H][H]", "C=C"],
    rules={
        "hydrogenation": "[CH:1]#[CH:2].[H:3][H:4]>>[H:3][CH:1]=[CH:2][H:4]",
    },
)
solver = BacktrackSolver(atom=AtomBalance(), temp=TemplateValidation())
print(solver.solve(problem).solutions)
```

If you already have a NetworkX graph in SynKit's ITS format, pass it
directly as the rule value. In the example above, use
`rules={"hydrogenation": its_graph}`, where `its_graph` is your graph.
Use `ProblemJSON.dump()` to serialize the graph in the rule's `rc` field
for CLI use.

The `syndoku` command enables template validation when the JSON contains rules.

For a MØD GML rule, convert the file contents with SynKit and pass the
resulting mapping as `rules=rules` to `ProblemBuilder.from_strings()`.

```python
from pathlib import Path
from synkit.IO.chem_converter import gml_to_smart

gml = Path("rule.gml").read_text(encoding="utf-8")
rules = {"my_rule": gml_to_smart(gml)}
```

### Search traces

Pass `traces=True` to `solver.solve()` to record pruning and validation
events in `solver.last_traces`.

## Benchmarks

Install the `benchmark` extra to build the KEGG M00001 benchmark data.

```bash
python -m pip install '.[benchmark]'
```

Run the KEGG M00001 benchmark.

```bash
python -m syndoku.benchmarks.kegg --configs B15
```

Run all NOG backtracking ablations (`B0` through `B16`) on every seeded network.

```bash
python -m syndoku.benchmarks.nog.run_ablation
```

The runner checkpoints to `results/nog_ablation/ablation.csv` and resumes by
default. Use `--configs`, `--sizes`, or `--seeds` to run a subset.

## Contributing

- [Tuyet-Minh Phan](https://github.com/tuyetminhphan)
- [Tieu-Long Phan](https://tieulongphan.github.io/)

## Publication

Tuyet-Minh Phan, Daniel Merkle, Tieu-Long Phan, Christoph Flamm, and Peter F.
Stadler (2026). [*On the realizability of abstract reaction networks with real molecules and reactions*](https://arxiv.org/abs/2608.04635).
arXiv:2608.04635.

## License

This project is licensed under the Apache License 2.0. See
[LICENSE](LICENSE) for details.

## Acknowledgments

This project has received funding from the European Union's Horizon Europe
Doctoral Network programme under the Marie Skłodowska-Curie grant agreement
No. 101072930 ([TACsy](https://tacsy.eu/) -- Training Alliance for
Computational Systems Chemistry).
