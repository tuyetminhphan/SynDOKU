# Why compositional pruning wins only after frontier scheduling

## Conclusion

The apparent reversal is a **cost–selectivity interaction**:

> Mass-interval pruning is a cheap, weak propagator. Compositional-poset
> pruning is a more expensive, stronger propagator. Without frontier
> scheduling, the solver repeatedly pays the compositional cost on every
> reaction, including reactions whose domains cannot have changed. With
> frontier scheduling, it pays that cost only on reactions touched by a changed
> letter, so the stronger pruning produces fewer subsequent reaction visits and
> can dominate total runtime.

NOG illustrates this clearly. Across the ten NOG-42 instances, composition
used 43.7% fewer reaction visits than mass without frontier, but 57.7% fewer
with frontier. Frontier itself removed 62.4% of mass's visits and 71.7% of
composition's visits. The scheduler and propagator are therefore not additive
independent optimizations: frontier preferentially removes the redundant work
that is most costly for composition.

The no-frontier timing difference is small and should not be treated as a
universal ranking. It reversed in a fresh single-pass timing run on the current
checkout. The robust result is that frontier makes composition substantially
more competitive, and usually faster, by increasing the ratio of useful
pruning to expensive visits.

## Compared configurations

The controlled comparison uses the repository's existing ablation definitions:

| Config | Atom balance | Template validation | Mass | Composition | Frontier | I/O | Symmetry |
|---|---:|---:|---:|---:|---:|---:|---:|
| B1 | yes | yes | yes | no | no | no | no |
| B3 | yes | yes | no | yes | no | no | no |
| B8 | yes | yes | yes | no | yes | no | no |
| B9 | yes | yes | no | yes | yes | no | no |

Thus the comparisons are B1 versus B3 without frontier and B8 versus B9 with
frontier. All four configurations perform the same final `AtomBalance` and
`TemplateValidation` checks. Exhaustive formula-sum pruning is disabled.

The performance data are the cold-cache, interleaved, seed-42 runs already
recorded in
`Results/NOG_ablation/ablation_seeds_2307.csv`. Each network size contains ten
independently seeded NOG instances (`seed0` through `seed9`). I also reran all
four configurations on all ten NOG-42 instances on the current checkout to
collect deterministic propagation counters, and profiled NOG-42 seed 2 to
identify the expensive operations.

The study predates the insertion of the standalone I/O configuration, but the
CSV labels have been migrated to the current naming: B1/B3/B8/B9. B2 is absent
because the I/O-only configuration was not part of these runs.

## Timing result

### Recorded performance study

| Network group | No frontier: mass B1 | No frontier: comp. B3 | With frontier: mass B8 | With frontier: comp. B9 |
|---|---:|---:|---:|---:|
| NOG-42, mean | 1.587 s | 1.633 s | 1.619 s | **1.388 s** |
| NOG-42, median | 1.456 s | 1.495 s | 1.528 s | **1.274 s** |
| NOG-63, mean | 6.343 s | 6.555 s | 6.123 s | **4.642 s** |
| NOG-63, median | 5.272 s | 6.549 s | 5.155 s | **4.514 s** |

Using the paired network seeds:

- Without frontier, composition was slower on 7/10 NOG-42 instances and 8/10
  NOG-63 instances. Its mean penalty was 2.8% on NOG-42 and 3.3% on NOG-63.
- With frontier, composition was faster on 10/10 NOG-42 instances and 9/10
  NOG-63 instances. Its mean advantage was 14.3% on NOG-42 and 24.2% on
  NOG-63.
- Every run returned four solutions and all four were assessed as correct, so
  the timing crossover is not caused by different completeness or final-check
  policies.

NOG-63 is useful confirmation rather than a different explanation: the same
crossover becomes larger as the amount of avoidable propagation work grows.

### Fresh NOG-42 confirmation run

The fresh single-pass run on the current checkout gave:

| Config | Mean time | Median time | Mean reaction visits | Mean rounds |
|---|---:|---:|---:|---:|
| B1: mass | 1.875 s | 1.777 s | 22,232 | 548.5 |
| B3: composition | 1.842 s | 1.800 s | 12,512 | 334.7 |
| B8: mass + frontier | 1.701 s | 1.666 s | 8,367 | 533.1 |
| B9: composition + frontier | **1.561 s** | **1.550 s** | **3,540** | 345.3 |

This rerun preserved the strong frontier result: current B9 was faster than
current B8 on all
ten instances and was 8.2% faster by the group mean. It did **not** preserve a
meaningful no-frontier mass advantage: B1 and current B3 were effectively tied,
with B3 1.8% faster by mean but B1 faster by median. That is consistent with the
explanation below—the no-frontier outcome is the difference between a larger
per-visit composition cost and fewer composition visits, and can move with
machine noise, interpreter warm-up, instance mix, or implementation changes.

## Mechanism

### 1. A mass visit is cheap

Mass propagation reduces every formula to one scalar monoisotopic mass. For a
reaction it:

1. computes the minimum and maximum mass on each side;
2. derives a scalar interval for each unresolved letter; and
3. slices a sorted mass index with binary searches.

Its core work is interval arithmetic plus `keep_between`; it does not inspect
each element of each candidate composition.

### 2. A composition visit is stronger but more expensive

The composition pruner retains the full elemental vector. Its rules include
exact residual composition, predecessor/successor masks in the composition
DAG, strict-subset transfer, and general element-wise bounds consistency. The
general pass iterates candidate nodes and their element coordinates.

On the profiled NOG-42 seed 2 run without frontier:

| Pruner | Reaction visits | Cumulative profiled time in core `prune` | Approx. profiled cost/visit |
|---|---:|---:|---:|
| Mass B1 | 42,792 | 1.783 s | 42 µs |
| Composition B3 | 19,653 | 2.761 s | 140 µs |

The absolute values include profiler overhead, but the call structure explains
the trade-off: a composition visit was roughly 3.4 times as costly, while
composition needed fewer than half as many visits.

### 3. Global scheduling wastes the expensive strength

Initial pruning is correctly global in every configuration because no frontier
exists yet. During search, however, the no-frontier configurations call the
pruner globally after every branch. Each fixed-point round scans the reaction
network again, even when a reaction shares no letter with the changed domains.

Across NOG-42:

| Config | Mean reaction visits | Mean visits/round |
|---|---:|---:|
| B1: mass | 22,232 | 40.5 |
| B3: composition | 12,512 | 37.4 |

Composition reaches a fixed point in fewer rounds, but it still examines almost
the whole network in each round. The saved visits are therefore only just
enough to offset—or, in the recorded performance study, not quite offset—its
higher per-visit cost.

### 4. Frontier scheduling makes strength produce locality

When frontier is enabled, a reaction is visited only if it intersects the set
of letters whose domains changed. Domain reductions populate the next frontier;
an empty frontier stops propagation.

Across NOG-42:

| Config | Mean reaction visits | Mean visits/round |
|---|---:|---:|
| B8: mass + frontier | 8,367 | 15.7 |
| B9: composition + frontier | **3,540** | **10.3** |

Composition now benefits twice from a strong reduction:

1. the reduced domain can remove more unsupported candidates or expose a
   contradiction; and
2. only neighboring reactions are scheduled to consume that information.

Mass often makes weaker scalar-bound changes, so more frontier waves and more
affected reactions remain. Composition's richer elemental information makes
the propagation cone narrower and/or terminates it sooner. This raises its
visit reduction relative to mass from 43.7% without frontier to 57.7% with
frontier, enough to overcome its higher cost per visit.

### 5. Final checks do not explain the crossover

Atom balance and template validation are identical final constraints in all
four configurations. Their counts may differ because a pruner changes the
search tree, but the checks themselves and the acceptance rule do not change.
For example, on NOG-42 seed 2, mass reached 116 nodes and performed 201 checks
of each type, while composition reached 190 nodes and performed 286 checks of
each type. Despite doing more final checks on that instance, composition plus
frontier still beat mass plus frontier in the recorded run (1.766 s versus
2.041 s). The propagation scheduling saving was therefore large enough to
overcome both the expensive pruner and the less favorable search tree.

## General form of the result

For a propagator \(P\), a useful runtime model is

\[
T(P,S) \approx
N_{\mathrm{visit}}(P,S)\,C_{\mathrm{visit}}(P)
+ T_{\mathrm{search}}(P)
+ T_{\mathrm{final}}(P),
\]

where \(S\) is the scheduling policy.

- Mass has low \(C_{\mathrm{visit}}\) but usually higher
  \(N_{\mathrm{visit}}\).
- Composition has high \(C_{\mathrm{visit}}\) but usually lower
  \(N_{\mathrm{visit}}\).
- Global scheduling keeps \(N_{\mathrm{visit}}\) unnecessarily high and can
  hide the value of a stronger propagator.
- Frontier scheduling reduces \(N_{\mathrm{visit}}\), especially for a
  propagator whose reductions localize subsequent work.

Therefore the general lesson is:

> Compare a pruning rule together with its scheduling policy. A stronger
> propagator may lose under global rescanning but win under incremental
> scheduling, even with exactly the same final correctness checks.

The crossover is most likely when the network is large or sparse enough for a
small changed-letter frontier to touch only a minority of reactions, and when
the stronger propagator materially reduces future frontier size. It may
disappear on small, dense, or weakly pruneable instances.

## Implementation evidence

- `syndoku/Domain/mass_pruning.py`: scalar interval propagation and per-letter
  interval filtering.
- `syndoku/Domain/composition_poset.py`: composition DAG construction,
  subset-mask rules, and per-candidate element-wise bounds.
- `syndoku/Domain/domain_pruner.py`: changed letters are added to
  `next_frontier`; reactions disjoint from the current frontier are skipped.
- `syndoku/Solver/solver_backtrack_disjoint_edited.py`: initial pruning is
  global, while recursive pruning receives `affected_letters` only when
  frontier mode is enabled.

## Reproducibility note

The recorded ten-seed timing table is the appropriate evidence for the stated
timing crossover because it used cold caches and interleaved job ordering.
Tracing and `cProfile` were used only for causal diagnostics, not for headline
timings. For a publication-quality timing claim, repeat each
network/configuration pair several times in fresh processes and report paired
confidence intervals; the small no-frontier NOG-42 difference is not robust
enough to support a broad statement by itself.
