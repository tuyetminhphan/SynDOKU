API reference
=============

The module index follows the Python files in the ``syndoku/`` source tree.
Package initializers are listed under the corresponding package name.
For benchmark datasets and run commands, see :doc:`benchmarks`.

.. automodule:: syndoku

``syndoku.__main__``
--------------------

.. automodule:: syndoku.__main__

``syndoku.benchmarks``
----------------------

.. automodule:: syndoku.benchmarks

``analyse``
~~~~~~~~~~~

.. automodule:: syndoku.benchmarks.analyse

``check_abs``
~~~~~~~~~~~~~

.. automodule:: syndoku.benchmarks.check_abs

``check_problem``
~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.benchmarks.check_problem

``check_result``
~~~~~~~~~~~~~~~~

.. automodule:: syndoku.benchmarks.check_result

``experiment_setting``
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.benchmarks.experiment_setting

``kegg``
~~~~~~~~

.. automodule:: syndoku.benchmarks.kegg

``__main__``
^^^^^^^^^^^^

.. automodule:: syndoku.benchmarks.kegg.__main__

``analyze_m00001``
^^^^^^^^^^^^^^^^^^

.. automodule:: syndoku.benchmarks.kegg.analyze_m00001

``build_m00001``
^^^^^^^^^^^^^^^^

.. automodule:: syndoku.benchmarks.kegg.build_m00001

``query``
^^^^^^^^^

.. automodule:: syndoku.benchmarks.kegg.query

``kegg_api``
""""""""""""

.. automodule:: syndoku.benchmarks.kegg.query.kegg_api

``kegg_extract``
""""""""""""""""

.. automodule:: syndoku.benchmarks.kegg.query.kegg_extract

``kegg_impute``
"""""""""""""""

.. automodule:: syndoku.benchmarks.kegg.query.kegg_impute

``kegg_parse``
""""""""""""""

.. automodule:: syndoku.benchmarks.kegg.query.kegg_parse

``run_m00001``
^^^^^^^^^^^^^^

.. automodule:: syndoku.benchmarks.kegg.run_m00001

``load_data``
~~~~~~~~~~~~~

.. automodule:: syndoku.benchmarks.load_data

``make_abs``
~~~~~~~~~~~~

.. automodule:: syndoku.benchmarks.make_abs

``milp``
~~~~~~~~

.. automodule:: syndoku.benchmarks.milp

``__main__``
^^^^^^^^^^^^

.. automodule:: syndoku.benchmarks.milp.__main__

``compare_results``
^^^^^^^^^^^^^^^^^^^

.. automodule:: syndoku.benchmarks.milp.compare_results

``run_nog``
^^^^^^^^^^^

.. automodule:: syndoku.benchmarks.milp.run_nog

``mod_network_control``
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.benchmarks.mod_network_control

``nog``
~~~~~~~

.. automodule:: syndoku.benchmarks.nog

``__main__``
^^^^^^^^^^^^

.. automodule:: syndoku.benchmarks.nog.__main__

``analyze_nog``
^^^^^^^^^^^^^^^

.. automodule:: syndoku.benchmarks.nog.analyze_nog

``extend_nog``
^^^^^^^^^^^^^^

.. automodule:: syndoku.benchmarks.nog.extend_nog

``generate_nog``
^^^^^^^^^^^^^^^^

.. automodule:: syndoku.benchmarks.nog.generate_nog

``run_ablation``
^^^^^^^^^^^^^^^^

.. automodule:: syndoku.benchmarks.nog.run_ablation

``run_reaction_enriched``
^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: syndoku.benchmarks.nog.run_reaction_enriched

``rc_utils``
~~~~~~~~~~~~

.. automodule:: syndoku.benchmarks.rc_utils

``reaction_patterns``
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.benchmarks.reaction_patterns

``syndoku.chem``
----------------

.. automodule:: syndoku.chem

``conservation_law``
~~~~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.chem.conservation_law

.. autoclass:: syndoku.chem.conservation_law.ConservationLaw
   :members: to_dict

.. autoclass:: syndoku.chem.conservation_law.ConservationLawFinder
   :members: find, has_positive_law

``elements``
~~~~~~~~~~~~

.. automodule:: syndoku.chem.elements

``formula``
~~~~~~~~~~~

.. automodule:: syndoku.chem.formula

.. autoclass:: syndoku.chem.formula.HillFormula
   :members: parse, to_hill

``reaction``
~~~~~~~~~~~~

.. automodule:: syndoku.chem.reaction

.. autoclass:: syndoku.chem.reaction.ReactionTerm
   :members: entity_label

.. autoclass:: syndoku.chem.reaction.Reaction
   :members: parse, entities

.. autoclass:: syndoku.chem.reaction.ReactionNetwork
   :members: from_str, entities, stoichiometric_matrix, is_conservative

``template``
~~~~~~~~~~~~

.. automodule:: syndoku.chem.template

.. autoclass:: syndoku.chem.template.Template
   :members: from_rule, from_record

``utils``
~~~~~~~~~

.. automodule:: syndoku.chem.utils

``syndoku.cli``
---------------

.. automodule:: syndoku.cli
   :members: main, solve_problem

``syndoku.models``
------------------

.. automodule:: syndoku.models

``domain``
~~~~~~~~~~

.. automodule:: syndoku.models.domain

.. autoclass:: syndoku.models.Domain
   :members:

``molecule``
~~~~~~~~~~~~

.. automodule:: syndoku.models.molecule

.. autoclass:: syndoku.models.MoleculeCandidate
   :members:

.. autoclass:: syndoku.models.MoleculeLibrary
   :members:

``problem``
~~~~~~~~~~~

.. automodule:: syndoku.models.problem

.. autoclass:: syndoku.models.Problem
   :members:

``problem_analysis``
~~~~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.models.problem_analysis

.. autoclass:: syndoku.models.ProblemAnalysis
   :members:

.. autoclass:: syndoku.models.ProblemAnalyzer
   :members:

``problem_builder``
~~~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.models.problem_builder

.. autoclass:: syndoku.models.ProblemBuilder
   :members:

``problem_io``
~~~~~~~~~~~~~~

.. automodule:: syndoku.models.problem_io

.. autoclass:: syndoku.models.ProblemJSON
   :members:

.. autofunction:: syndoku.models.decode_rule_records

``problem_view``
~~~~~~~~~~~~~~~~

.. automodule:: syndoku.models.problem_view

.. autoclass:: syndoku.models.ProblemView
   :members:

``result``
~~~~~~~~~~

.. automodule:: syndoku.models.result

.. autoclass:: syndoku.models.SolveResult
   :members:

``rule``
~~~~~~~~

.. automodule:: syndoku.models.rule

.. autoclass:: syndoku.models.RuleLibrary
   :members:

``search_state``
~~~~~~~~~~~~~~~~

.. automodule:: syndoku.models.search_state

.. autoclass:: syndoku.models.SearchState
   :members:

``syndoku.propagation``
-----------------------

.. automodule:: syndoku.propagation

``composition_poset``
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.propagation.composition_poset

.. automethod:: syndoku.propagation.composition_poset.CompositionPoset.build

.. automethod:: syndoku.propagation.composition_poset.CompositionPosetPruner.prune

``domain_pruner``
~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.propagation.domain_pruner

.. autoclass:: syndoku.propagation.domain_pruner.DomainPruner
   :members: iterative_prune

``formula_pruning``
~~~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.propagation.formula_pruning

.. automethod:: syndoku.propagation.formula_pruning.IOGroupPruner.prune

``mass_index``
~~~~~~~~~~~~~~

.. automodule:: syndoku.propagation.mass_index
   :members: build_mass_index, compute_candidate_masses

``mass_pruning``
~~~~~~~~~~~~~~~~

.. automodule:: syndoku.propagation.mass_pruning

.. autoclass:: syndoku.propagation.mass_pruning.MassConstraintPropagator
   :class-doc-from: both
   :members: prune

``syndoku.search``
------------------

.. automodule:: syndoku.search

``entity_selector``
~~~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.search.entity_selector

.. autoclass:: syndoku.search.entity_selector.EntitySelector
   :class-doc-from: both
   :members: next_entity_label

``letter_selector``
~~~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.search.letter_selector

``tuple_constraint``
~~~~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.search.tuple_constraint

.. autoclass:: syndoku.search.tuple_constraint.TupleConstraint
   :members: filtered, supported_domains, is_satisfied_by

``syndoku.solvers``
-------------------

.. automodule:: syndoku.solvers

``backtrack``
~~~~~~~~~~~~~

.. automodule:: syndoku.solvers.backtrack

.. autoclass:: syndoku.solvers.backtrack.BacktrackSolver
   :class-doc-from: both
   :members: solve

``exhaustive``
~~~~~~~~~~~~~~

.. automodule:: syndoku.solvers.exhaustive

.. autoclass:: syndoku.solvers.exhaustive.ExhaustiveSolver
   :members: solve

``factory``
~~~~~~~~~~~

.. automodule:: syndoku.solvers.factory

.. autofunction:: syndoku.solvers.make_solver

``milp``
~~~~~~~~

.. automodule:: syndoku.solvers.milp

.. autoclass:: syndoku.solvers.milp.MILPSolver
   :members: solve

``partial``
~~~~~~~~~~~

.. automodule:: syndoku.solvers.partial

.. autoclass:: syndoku.solvers.partial.PartialSolver
   :class-doc-from: both
   :members: solve

``syndoku.symmetry``
--------------------

.. automodule:: syndoku.symmetry

``base``
~~~~~~~~

.. automodule:: syndoku.symmetry.base

.. autoclass:: syndoku.symmetry.base.Orbit
   :members: from_any, as_frozenset

``detection``
~~~~~~~~~~~~~

.. automodule:: syndoku.symmetry.detection
   :members: detect_symmetry_orbits, independent_symmetry_blocks

``dominance``
~~~~~~~~~~~~~

.. automodule:: syndoku.symmetry.dominance

.. automethod:: syndoku.symmetry.dominance.SBDDDominance.canonical_key

``lex_leader``
~~~~~~~~~~~~~~

.. automodule:: syndoku.symmetry.lex_leader

.. autofunction:: syndoku.symmetry.lex_leader._lex_leader_constraints

``nogood``
~~~~~~~~~~

.. automodule:: syndoku.symmetry.nogood

.. autoclass:: syndoku.symmetry.nogood.NoGood
   :members: from_mapping, violated_by

``orbits``
~~~~~~~~~~

.. automodule:: syndoku.symmetry.orbits

.. automethod:: syndoku.symmetry.orbits.OrbitBucketModel.bucket_key

``symmetry_breaking``
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.symmetry.symmetry_breaking

.. automethod:: syndoku.symmetry.symmetry_breaking.SymmetryBreaking.from_orbits

``syndoku.templates``
---------------------

.. automodule:: syndoku.templates

``applicability``
~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.templates.applicability
   :members: rxn2temp

``backend``
~~~~~~~~~~~

.. automodule:: syndoku.templates.backend

.. autoclass:: syndoku.templates.backend.SynReactorBackend
   :members: apply

``syndoku.utils``
-----------------

.. automodule:: syndoku.utils

``log_helpers``
~~~~~~~~~~~~~~~

.. automodule:: syndoku.utils.log_helpers

``trace``
~~~~~~~~~

.. automodule:: syndoku.utils.trace
   :members: PruningTrace, summarize_traces

``syndoku.validation``
----------------------

.. automodule:: syndoku.validation

``atom_balance``
~~~~~~~~~~~~~~~~

.. automodule:: syndoku.validation.atom_balance

.. autoclass:: syndoku.validation.AtomBalance
   :members:

``base``
~~~~~~~~

.. automodule:: syndoku.validation.base

.. autoclass:: syndoku.validation.Constraint
   :members:

``template_validation``
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: syndoku.validation.template_validation

.. autoclass:: syndoku.validation.TemplateValidation
   :members:

.. autofunction:: syndoku.validation.clear_template_validation_caches
