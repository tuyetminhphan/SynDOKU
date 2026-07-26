# Toy Example: Solving Process from the Pruning Trace

The solver treats the puzzle as a constraint-satisfaction problem over the
reaction chain

$$
A+B\rightarrow C,\qquad C+D\rightarrow E,\qquad E+F\rightarrow G
$$

using seven candidate species:

| SMILES | Molecular formula | Interpretation |
|---|---:|---|
| `C#C` | C₂H₂ | Acetylene |
| `[H][H]` | H₂ | Hydrogen |
| `C=C` | C₂H₄ | Ethylene |
| `C#N` | CHN | Hydrogen cyanide |
| `CCC#N` | C₃H₅N | Propionitrile |
| `O` | H₂O | Water |
| `CCC(N)=O` | C₃H₇NO | Propanamide |

Initially, every letter can take any of the seven candidates. The solver
combines:

- **Composition-poset pruning:** the elemental composition of a reactant must
  fit inside that of a supported product.
- **All-different propagation:** different letters cannot be assigned the same
  species.
- **Exact atom-balance checking:** performed when every letter in a reaction
  has been assigned.
- **Backtracking:** used to explore the alternatives that remain after
  propagation.

## 1. Initial Composition Pruning

The solver repeatedly propagates the three reactions until no domain changes.

### First propagation pass

For

$$
A+B\rightarrow C,
$$

- `CCC(N)=O` cannot be assigned to \(A\) or \(B\), because no possible product
  \(C\) can contain it together with another reactant.
- `[H][H]` and `C#N` cannot be assigned to \(C\), because neither can contain
  two supported reactants.

The domain sizes change as follows:

$$
(A,B,C):(7,7,7)\rightarrow(6,6,5).
$$

For

$$
C+D\rightarrow E,
$$

- `CCC(N)=O` is too large to be \(C\) or \(D\).
- `C#C`, `[H][H]`, `C#N`, and `O` are too small to be \(E\).

Therefore:

$$
(C,D,E):(5,7,7)\rightarrow(4,6,3).
$$

For

$$
E+F\rightarrow G,
$$

- `CCC(N)=O` cannot be either reactant.
- Only the larger compounds `CCC#N` and `CCC(N)=O` can currently serve as
  \(G\).

Therefore:

$$
(E,F,G):(3,7,7)\rightarrow(2,6,2).
$$

### Second propagation pass

The restrictions produced by the later reactions propagate backward through
the shared variables:

- `CCC#N` and `O` are removed from \(A\) and \(B\).
- `CCC#N` and `O` are removed from \(C\) and \(D\).

Thus:

$$
A,B:6\rightarrow4,\qquad C:4\rightarrow2,\qquad D:6\rightarrow4.
$$

### Third propagation pass

The now-restricted domain of \(C\) eliminates `C=C` and `C#N` from \(A\) and
\(B\):

$$
A,B:4\rightarrow2.
$$

The fixed-point domains after initial pruning are:

| Letter | Domain |
|---|---|
| \(A\) | `{C#C, [H][H]}` |
| \(B\) | `{C#C, [H][H]}` |
| \(C\) | `{C=C, C#C}` |
| \(D\) | `{C#C, [H][H], C=C, C#N}` |
| \(E\) | `{C=C, CCC#N}` |
| \(F\) | All candidates except `CCC(N)=O` |
| \(G\) | `{CCC#N, CCC(N)=O}` |

Composition pruning has reduced the raw search space from

$$
7^7=823{,}543
$$

assignments to at most

$$
2\cdot2\cdot2\cdot4\cdot2\cdot6\cdot2=768
$$

assignments before backtracking starts.

## 2. First Search Branch: `C = C=C`

The variable-selection heuristic chooses \(C\) first because it has a
two-value domain and participates in two reactions.

The first attempted assignment is

$$
C=\texttt{C=C}=\mathrm{C_2H_4}.
$$

### All-different propagation

Because `C=C` is assigned to \(C\), it is removed from \(D\), \(E\), and \(F\).
This leaves:

$$
E=\{\texttt{CCC#N}\}.
$$

Composition propagation also removes `CCC#N` from \(G\), leaving:

$$
G=\{\texttt{CCC(N)=O}\}.
$$

The solver therefore assigns:

$$
E=\texttt{CCC#N}=\mathrm{C_3H_5N}.
$$

### Determining `D`

After assigning \(E\), all-different propagation removes `CCC#N` from \(F\).

For

$$
C+D\rightarrow E,
$$

composition pruning removes `C#C` and `[H][H]` from \(D\), leaving:

$$
D=\texttt{C#N}=\mathrm{CHN}.
$$

All variables in this reaction are now assigned, so the solver performs an
exact atom-balance check:

$$
\mathrm{C_2H_4}+\mathrm{CHN}=\mathrm{C_3H_5N}.
$$

The trace reports:

```text
left      = C3 H5 N1
right     = C3 H5 N1
imbalance = {}
```

The second reaction therefore passes.

### Determining `G` and `F`

The solver assigns the singleton product:

$$
G=\texttt{CCC(N)=O}=\mathrm{C_3H_7NO}.
$$

For

$$
E+F\rightarrow G,
$$

composition pruning removes `C#C` and `[H][H]` from \(F\). Together with the
earlier all-different removals, only water remains:

$$
F=\texttt{O}=\mathrm{H_2O}.
$$

Exact atom balance passes:

$$
\mathrm{C_3H_5N}+\mathrm{H_2O}=\mathrm{C_3H_7NO}.
$$

The trace reports:

```text
left      = C3 H7 N1 O1
right     = C3 H7 N1 O1
imbalance = {}
```

At this point, the latter part of the chain is fixed:

$$
\mathrm{C_2H_4}+\mathrm{CHN}\rightarrow\mathrm{C_3H_5N},
$$

$$
\mathrm{C_3H_5N}+\mathrm{H_2O}\rightarrow\mathrm{C_3H_7NO}.
$$

## 3. Solving `A + B -> C`

The remaining domains are:

$$
A,B\in\{\texttt{C#C},\texttt{[H][H]}\}.
$$

### First ordering

The solver first assigns:

$$
A=\texttt{C#C}.
$$

All-different propagation removes `C#C` from \(B\), forcing:

$$
B=\texttt{[H][H]}.
$$

Exact atom balance passes:

$$
\mathrm{C_2H_2}+\mathrm{H_2}=\mathrm{C_2H_4}.
$$

This gives the first labeled solution:

```text
A = C#C
B = [H][H]
C = C=C
D = C#N
E = CCC#N
F = O
G = CCC(N)=O
```

### Symmetric ordering

The solver backtracks and tries:

$$
A=\texttt{[H][H]}.
$$

All-different propagation then forces:

$$
B=\texttt{C#C}.
$$

The same atom-balance check passes, producing the second labeled solution:

```text
A = [H][H]
B = C#C
C = C=C
D = C#N
E = CCC#N
F = O
G = CCC(N)=O
```

These two assignments are chemically equivalent. They differ only because
\(A\) and \(B\) are separately labeled reactant positions.

## 4. Second Search Branch: `C = C#C`

After finding the two solutions above, the solver backtracks to the other
candidate for \(C\):

$$
C=\texttt{C#C}.
$$

All-different propagation removes `C#C` from \(A\) and \(B\). Since their
domains were

$$
\{\texttt{C#C},\texttt{[H][H]}\},
$$

both are forced to `[H][H]`.

The solver assigns:

$$
A=\texttt{[H][H]}.
$$

All-different propagation then removes `[H][H]` from \(B\), making its domain
empty:

$$
|D(B)|:1\rightarrow0.
$$

This branch fails immediately and is abandoned. No exact atom-balance check is
needed.

## 5. Search Tree Summary

```text
C
├── C=C
│   ├── E = CCC#N
│   │   ├── D = C#N          [C + D -> E balances]
│   │   ├── G = CCC(N)=O
│   │   └── F = O            [E + F -> G balances]
│   │
│   └── A
│       ├── C#C
│       │   └── B = [H][H]   [solution 1]
│       └── [H][H]
│           └── B = C#C      [solution 2]
│
└── C#C
    └── A = [H][H]
        └── B domain empty   [failure]
```

## 6. Final Result

The chemically meaningful solution is:

$$
\boxed{
\begin{aligned}
A+B &: \mathrm{C_2H_2}+\mathrm{H_2}\\
C &: \mathrm{C_2H_4}\\
D &: \mathrm{HCN}\\
E &: \mathrm{C_3H_5N}\\
F &: \mathrm{H_2O}\\
G &: \mathrm{C_3H_7NO}
\end{aligned}}
$$

The resulting reaction sequence is:

$$
\boxed{\mathrm{C_2H_2+H_2\rightarrow C_2H_4}}
$$

$$
\boxed{\mathrm{C_2H_4+HCN\rightarrow C_3H_5N}}
$$

$$
\boxed{\mathrm{C_3H_5N+H_2O\rightarrow C_3H_7NO}}
$$

The solver reports two solutions because swapping \(A\) and \(B\) produces two
distinct labeled assignments. According to
`logs/toy_example_comp_frontier.log`, the complete search found both solutions
in approximately **0.007 seconds**.
