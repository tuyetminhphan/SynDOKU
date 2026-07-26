# SynDOKU Session Log

**Session date:** 2026-07-24  
**Working repository:** `/home/minh/Documents/Workspace/SynDOKU`

## Objectives

- Implement and optimize compositional partial-order pruning.
- Make benchmark configurations reproducible and keep their meanings aligned
  across the experiment script, result CSV, and manuscript.
- Improve benchmark statistics and reporting.
- Correct NOG network metadata and generation controls.
- Add a small abstract reaction-chain example for explaining the composition
  poset and frontier scheduling.

## Solver and pruning changes

- Added `CompositionPoset`, based on componentwise elemental-composition
  inclusion, together with a cached reduced DAG.
- Integrated compositional partial-order pruning into iterative domain
  pruning.
- Extended it from semi-assigned and almost-assigned reactions to general
  reactions through conservative element-wise bounds consistency.
- Added relation transfer for unit-coefficient `2 -> 2` reactions. For
  `A + B -> C + D`, a guaranteed `A > C` relation can therefore infer
  `B < D`.
- Optimized the implementation by restricting work to the current reaction,
  caching collapsed reaction terms, reusing the pruner and DAG, operating on
  unique composition nodes, and maintaining incremental side bounds.
- Kept the IO selector bonus enabled whether or not IO pruning is enabled.
- Added assignment-progress reporting as the maximum number of assigned
  species reached.
- Suppressed SynKit's repetitive INFO messages of the form
  `N mapping(s) discovered`, while retaining warnings and errors.
- Removed weighted-degree and experimental frequency-based letter selection;
  benchmark configurations use the same original cheap letter selector.
- Exhaustive formula pruning is always disabled and is not represented by an
  ablation configuration.

## Current ablation configurations

All configurations include atom conservation (`A`) and template validation
(`T`).

| Config | Additional components |
|---|---|
| `B0` | none |
| `B1` | `M` |
| `B2` | `C` |
| `B3` | `M + I/O` |
| `B4` | `M + C` |
| `B5` | `I/O + C` |
| `B6` | `M + I/O + C` |
| `B7` | `M + F` |
| `B8` | `M + I/O + F` |
| `B9` | `I/O + C + F` |
| `B10` | `M + I/O + C + F` |
| `B11` | `M + I/O + F + S` |
| `B12` | `I/O + C + F + S` |
| `B13` | `M + I/O + C + F + S` |
| `B14` | `C + F` |

Here `M` is mass pruning, `I/O` is obligatory isomer/oligomer pruning, `C` is
compositional partial-order pruning, `F` is frontier scheduling, and `S` is
symmetry breaking.

## Benchmark and result handling

- Fixed the letter selector across configurations so an ablation changes only
  the requested pruning or scheduling component.
- Set the general ablation iteration limit to `max_iters=1000`.
- Added median and IQR computation alongside mean and sample standard
  deviation.
- Restricted the requested aggregate ablation results to seeds 0--9 and made
  the reported `n` reflect the number of retained seeds.
- Updated configuration names in
  `Results/NOG_ablation/ablation_seeds_2307.csv` as the ablation design
  evolved.
- Updated the manuscript ablation table from the CSV, including group
  separators and bold/underlined lowest and second-lowest runtimes.
- Kept unavailable `B2` entries as `--` when requested.
- Recursive diagnostic statistics were excluded from the reported table.

## NOG generation and network analysis

- Corrected obligatory isomer/oligomer relation calculation so it is
  invariant to species order and nullspace-basis scaling.
- Added analysis of pure independently swappable symmetry blocks and coupled
  symmetry.
- Added generation-time rejection of coupled symmetry while retaining the
  requested controlled pure symmetry.
- Confirmed that alternative solutions can exist without being related by a
  network automorphism; the seed-42 `T/W` exchange is the recorded example.
- Updated the manuscript network-information table from
  `Data/NOG/mod_network_control/network_information.csv`.
- Replaced raw isomer/oligomer relation counts in the table with pair-density
  percentages and reported reaction-pattern classes as percentages.

## Manuscript and explanatory artifacts

- Updated `/home/minh/Documents/Workspace/SYNDOKU/syndoku.tex` to align the
  network-information and ablation tables with the latest CSV files.
- Added `composition_poset_frontier.html`, an interactive illustration of
  composition-poset DAG pruning and frontier scheduling.
- Kept the HTML unchanged when producing the later abstract chemistry
  example.

## Abstract reaction-chain dataset

Added `Data/syndoku_abstract_chain.json` with:

```text
A + B -> C
C + D -> E
E + F -> G
```

The species represent acetylene, hydrogen, ethylene, hydrogen cyanide,
propanenitrile, water, and propanamide (`CH3CH2CONH2`). The file contains:

- a seven-entry SMILES `spool`;
- an empty `tpool`;
- the three abstract reactions; and
- a complete letter-to-SMILES `ground_truth` mapping for `A` through `G`.

## Verification performed

- The full test suite previously passed with `103 passed`.
- Focused solver, benchmark, composition-poset, and conservation-law tests
  passed.
- Randomized `2 -> 2` checks found no composition-pruning over-pruning.
- The abstract reaction-chain JSON parses successfully, and its ground-truth
  values exactly cover its species pool.
- `git diff --check` passed for the abstract JSON and change-summary update.

## Follow-up

- Regenerate controlled NOG networks created under the old obligatory-relation
  calculation before using them as evidence for relation-count targets.
- Rebuild the network-information CSV and rerun the ablation benchmark in a
  fresh output file after regeneration.
- Recheck that the manuscript tables and configuration caption still match
  `DEFAULT_CONFIGURATIONS` whenever configurations or seed coverage change.

