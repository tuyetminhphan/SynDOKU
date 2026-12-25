# Changelog

## 0.4.0

### Solver and CLI

- The CLI now enumerates all solutions allowed by the symmetry settings by
  default. Use `--first-solution` to stop after the first valid assignment.
  Existing commands that pass `--all-solutions` still work.
- Use `fixed_assignment` in Python or JSON, or `--fixed-assignments` on the
  command line, to hold known entity-to-candidate assignments fixed during
  search.
- The backtracking solver detects networks that lack strictly positive
  conservation laws before starting a complete search. It also uses
  lex-leader constraints to prune equivalent assignments under coupled
  network symmetries.
- Scaled masses remain additive across atom-balanced reactions, so rounding
  no longer removes valid assignments during mass pruning or MILP solving.

### Python API and output

- The abstract-network API uses entity terminology. Use
  `ReactionNetwork.entities`, `ReactionTerm.entity_label`,
  `Domain.entity_labels()`, and `EntitySelector`. Pass `entity_order=` to
  `stoichiometric_matrix()` and `entities=` to `ConservationLawFinder.find()`.
  The earlier `species` names have been removed from the SynDOKU API.
- The `ReactionTerm.letter` and `Domain.letters()` accessors remain available.
  Trace dictionaries provide `entity_labels` and `focus_entity_label`
  alongside the legacy `letters` and `focus_letter` keys.
- `MoleculeLibrary` replaces `FormulaPool` and `StructurePool`. Use
  `MoleculeLibrary.from_formulas()` or `MoleculeLibrary.from_smiles()`
  and look up a candidate with `library[candidate_id]`. The read-only
  `formulas` and `structures` mappings also use candidate IDs as keys.
  The `syndoku.chem.pool` module has been removed.
- Use `DomainPruner(composition_before_io=False)` to run composition
  pruning after IO-group pruning.

### Installation and documentation

- SynTemp is optional. Install `syndoku[benchmark]` to rebuild the KEGG
  M00001 benchmark data.
- The `milp` extra selects the compatible PuLP 3.x API.
- The documentation includes examples for conservation checks, fixed
  assignments, and reaction templates supplied as mapped strings, ITS
  graphs, or converted MØD GML rules.
