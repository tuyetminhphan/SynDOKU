# SynDOKU Change Summary

This document summarizes the partial-order pruning, experiment configuration,
NOG generation-control, symmetry, uniqueness, and local-subnetwork changes made
during the current development session.

## 1. Composition partial-order pruning

### Added `CompositionPoset`

- Added `syndoku/Domain/composition_poset.py`.
- The implementation follows the composition order described in the paper
  rather than using the legacy `MassPoset`.
- Candidate molecular formulas are compared componentwise by elemental
  composition.
- The candidate partial order and its reduced DAG are precomputed and cached.
- Domain pruning uses the DAG to remove candidates that cannot satisfy the
  composition relations implied by reactions.

### Integration into domain pruning

- Added the `composition_poset_pruning` solver/domain-pruner option.
- Composition-poset pruning is applied inside the iterative domain-pruning
  procedure and contributes its own trace/statistics events.
- It is applied before IO-group and split/merge pruning so later procedures
  receive smaller domains.
- `MassPoset` remains separate and is not used to implement the paper's
  composition order.

### General-reaction propagation

- Extended composition pruning beyond almost-assigned, semi-assigned, and
  single-complex reactions.
- General reactions now use conservative element-wise bounds consistency:
  each candidate is fixed temporarily and removed when its possible
  composition interval cannot overlap the opposite reaction side.
- Added relation transfer for unit-coefficient `2 -> 2` reactions. For
  example, in `A + B -> C + D`, a guaranteed composition relation `A > C`
  implies `B < D`. All symmetric cross-side cases are handled.
- Inferred strict relations prune both affected domains using predecessor and
  successor masks from the composition DAG.
- Unknown and non-pool candidates remain conservative and disable any check
  that would otherwise risk unsupported pruning.

### Performance optimization

- Restricted each composition-pruning call to domains belonging to the
  current reaction instead of copying the complete network domain map.
- Cached collapsed/cancelled reaction terms across recursive calls.
- Reused the `CompositionPosetPruner` and its precomputed DAG throughout a
  solver run.
- Computed bounds over unique composition nodes so structural isomers do not
  repeat identical work.
- Replaced repeated side-bound reconstruction with incrementally maintained
  side totals.
- Profiling on `network_42_seed1` reduced cumulative composition-pruner time
  from approximately `1.717 s` to `1.109 s` (about 35%).
- Fresh cold-cache B2 measurements after optimization were `1.411 s` on the
  42-species case (median of three runs) and `4.562 s` on one 63-species
  validation run.

### Tests

- Added `test/Domain/test_composition_poset.py`.
- Tests cover DAG construction, componentwise relations, pruning behavior, and
  integration with the domain pruner.
- Added coverage for fully general unassigned `2 -> 2` reactions and
  cross-side relation transfer.
- Compared pruning against brute-force atom-balance support on 1,000 randomized
  `2 -> 2` cases without finding over-pruning.

## 2. Ablation experiment configuration

### Configuration names

The configurations use the common `Bx` naming scheme:

| Config | Enabled experimental component(s) |
|---|---|
| `B0` | Atom balance and template validation only |
| `B1` | Mass pruning |
| `B2` | Composition partial-order pruning (`C`) |
| `B3` | Mass + IO |
| `B4` | Mass + composition partial order |
| `B5` | IO + composition partial order |
| `B6` | Mass + IO + composition partial order |
| `B7` | Mass + frontier scheduling |
| `B8` | Mass + IO + frontier scheduling |
| `B9` | IO + composition partial order + frontier scheduling |
| `B10` | Mass + IO + frontier scheduling + symmetry breaking |
| `B11` | IO + composition partial order + frontier scheduling + symmetry breaking |

`C` now denotes the composition-subset partial-order method described in the
paper. The former `P` column and exhaustive formula-sum configurations were
removed.

Exhaustive formula pruning is always disabled:

- `DEFAULT_BASE_SOLVER_KWARGS` sets
  `exhaustive_formula_pruning=False`.
- No default configuration exposes an exhaustive-pruning option.
- The benchmark solver constructor reapplies
  `exhaustive_formula_pruning=False` after merging custom configuration
  options, so a custom JSON configuration cannot enable it.
- Resume matching checks the complete active configuration flags, preventing
  rows produced under the old B-number definitions from being reused as new
  results.

### Shared solver defaults

- Every configuration starts from the same `DEFAULT_BASE_SOLVER_KWARGS`.
- Individual configurations only override their experimental feature flags.
- The current general ablation baseline has `max_iters=1000`.
- Letter selection is fixed across every benchmark configuration:
  `use_io_selector_bonus=True`; weighted-degree selection was removed.
- Per-configuration solver options cannot override those shared selector
  settings, preventing a pruning ablation from silently changing variable
  ordering.
- The IO selector bonus remains enabled independently of whether
  `io_pruning` is enabled.

### Solver progress and logging

- Backtracking logs assignment progress as a high-water mark, for example
  `Assignment progress: 17/42 species assigned`.
- Progress is available for both single-component and decomposed searches.
- Solver result information records `max_assigned_species`.
- SynKit's repetitive `N mapping(s) discovered` INFO output is suppressed
  during both lazy backend execution and exact template validation.
- SynKit warnings and errors remain available outside the scoped suppression.

### CSV columns

The configuration columns are:

- `A`
- `T`
- `M`
- `I/O`
- `C`
- `F`
- `S`

The former `P` column was removed. `C` exclusively represents compositional
partial-order pruning.

The retained numeric result columns are:

- `Time (s)`
- `Sol.`
- `Correct sol.`
- `Nodes`
- `Bal.`
- `Mech.`
- `Dom. red.`

Other numeric diagnostic columns were removed from the standard result table.

## 3. Isomer/oligomer target-count correction

### Original problem

NOG generation stored isomer and oligomer counts inside the requested strict
interval `(30, 200)`, but `network_information_seed.csv` sometimes recomputed
oligomer counts of 400--1200.

Generation used abstract-letter appearance order, while `Problem.parse()` used
lexicographically sorted letters. The conservation-law code derived absolute
levels from an arbitrary nullspace basis, so species ordering changed which
members survived the `max_level=12` filter.

### Fix

- Reworked conservation-law ray handling in
  `syndoku/Chem/conservation_law.py`.
- Opposite rays remain distinct instead of discarding a ray according to the
  sign of its first coordinate.
- Member scales are normalized together to relatively prime integer levels.
- `max_level` is applied only after this groupwise normalization.
- IO groups and obligatory-relation counts are now invariant to species order
  and nullspace-basis scaling.

### Result

- Generation-time analysis and saved/reloaded analysis agreed for all 40
  checked NOG files.
- Existing JSON metadata and CSV files were produced using the old calculation
  and are therefore stale.
- Thirty of the 40 existing JSON networks were outside `(30, 200)` under the
  corrected calculation and must be regenerated.

## 4. Pure and coupled symmetry control

### Symmetry analysis

`analyse_symmetry_orbits()` now reports:

- full automorphism-group orbits;
- pure independently swappable blocks;
- coupled/non-pure orbits;
- `has_coupled_symmetry` and `n_coupled_orbits`.

A full group orbit is classified as coupled when it does not coincide with an
independently permutable pure block.

### Generation control

Added:

```python
exclude_coupled_symmetry=True
```

When symmetry control is active, completed candidate networks containing a
coupled orbit are rejected. Diagnostics record them in
`rejected_coupled_symmetry_profiles`.

The seeded NOG generator explicitly enables this option and validates the
condition again before writing JSON.

All 40 existing checked NOG files had no coupled symmetry.

## 5. Alternative solutions not caused by symmetry

### Seed 42 diagnosis

`network_42_seed42` contains two pure pair blocks:

```text
{AD, Q}
{H, J}
```

The raw solver result is:

```text
8 raw solutions
= 2 symmetry-inequivalent solution classes
  x (2! x 2!) symmetry permutations
```

One class is ground-truth-equivalent and the other exchanges the assignments
of `T` and `W`. This exchange is not a network automorphism.

The ambiguity is chemically feasible under the current constraints:

```text
N + F -> W    atom-balanced and AL-template-valid
G + M -> T    atom-balanced and AL-template-valid
```

`T` and `W` both have formula `C8H17O11P`. Consequently atom balance,
IO/formula pruning, and the available aldol template cannot distinguish the
two assignments.

This is an example of alternative solutions that are not simply connected by
network symmetry.

## 6. Solution count is not a generation constraint

Generation does not solve candidate networks or reject networks with multiple
solution classes. The temporary solution-uniqueness control was removed.

Seed 42 is intentionally retained as an example with two solution classes that
are not connected by network symmetry. Generation continues to control size,
reaction-pattern ratios, pure symmetry blocks, coupled symmetry, and obligatory
relation-count ranges only.

## 8. Main files changed or added

### Added

- `syndoku/Domain/composition_poset.py`
- `test/Domain/test_composition_poset.py`
- `test/Chem/test_conservation_law.py`
- `Data/NOG/mod_network_control/network_42_seed42_local_TW_r1.json`
- `Data/syndoku_abstract_chain.json`
  - Added a three-reaction abstract example for acetylene hydrogenation,
    hydrocyanation, and nitrile hydration.
  - Uses an empty template pool (`tpool`) and includes the complete
    letter-to-SMILES `ground_truth` mapping for `A` through `G`.

### Updated

- `syndoku/Domain/domain_pruner.py`
- `syndoku/Solver/solver_backtrack_disjoint_edited.py`
- `syndoku/TempConstraint/backend.py`
- `syndoku/Constraint/template_validation.py`
- `syndoku/Benchmark/experiment_setting.py`
- `syndoku/Benchmark/mod_network_control.py`
- `syndoku/Benchmark/generate_seeded_nog_networks.py`
- `syndoku/Chem/conservation_law.py`
- `test/Opt/test_solver_backtrack.py`
- `test/Benchmark/test_experiment_setting.py`
- `test/Benchmark/test_mod_network_control.py`

## 9. Verification

The earlier complete test suite passed:

```text
103 passed
```

Additional direct checks confirmed:

- all 20 focused solver and benchmark tests pass;
- all seven focused composition-poset tests pass;
- 1,000 randomized general-reaction support checks found no over-pruning;
- B2 returned all expected solutions in fresh 42- and 63-species benchmark
  validation runs;
- conservation-law counts are invariant between generation and reload paths;
- the existing 40 NOG files contain no coupled symmetry;
- full seed 42 has two symmetry-inequivalent solution classes;
- the radius-one `T/W` local example has two classes and no coupled symmetry.

## 10. Required next step

The old generated JSON networks and `network_information_seed.csv` should not
be used as evidence for the corrected `(30, 200)` relation targets. Regenerate
the controlled networks with overwrite enabled, then rebuild the information
CSV and rerun the ablation benchmark.

The ablation should be written to a fresh CSV because the meanings and number
of the B-configurations changed. Resume matching prevents incompatible rows
from satisfying new jobs, but a fresh output keeps obsolete configuration
definitions and former exhaustive-pruning rows out of the final report.
