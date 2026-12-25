Usage
=====

Create a Conda environment and install SynDOKU from the repository root.

.. code-block:: console

   conda create -n syndoku python=3.11
   conda activate syndoku
   python -m pip install .

Solve one of the bundled examples:

.. code-block:: console

   syndoku data/toy_instances.json --example-id ex_9

In Python, specify the abstract reactions and candidate molecules.

.. code-block:: python

   from syndoku.models import ProblemBuilder
   from syndoku.solvers import make_solver
   from syndoku.validation import AtomBalance

   problem = ProblemBuilder.from_strings(
       reactions=["A+B>>C"],
       molecular_structures=["C#C", "[H][H]", "C=C"],
   )
   solver = make_solver("bt", atom=AtomBalance())
   result = solver.solve(problem)
   print(result.solutions)

The solver enumerates assignments by default, subject to symmetry reduction.
Use ``--first-solution`` on the command line or set the Python solver's
``stop_at_first`` argument to ``True`` to stop after the first valid assignment.

JSON problem files
------------------

``ProblemJSON`` accepts molecule records containing only SMILES. It derives
the formula and candidate ID automatically:

.. code-block:: json

   {
     "network": {"reactions": ["A+B>>C"]},
     "molecules": [
       {"smiles": "C#C"},
       {"smiles": "[H][H]"},
       {"smiles": "C=C"}
     ],
     "rules": []
   }

Formula-only records are also accepted:

.. code-block:: json

   "molecules": [
     {"formula": "C2H2"},
     {"formula": "H2"},
     {"formula": "C2H4"}
   ]

For compact files, use a plain list of SMILES strings or a plain list of
formula strings:

.. code-block:: json

   "molecules": ["C#C", "[H][H]", "C=C"]

.. code-block:: json

   "molecules": ["C2H2", "H2", "C2H4"]

The full ``{"id": ..., "formula": ..., "smiles": ...}`` record remains
supported for custom candidate IDs. Plain SMILES and formula strings must not
be mixed in the same list.

Entity labels
--------------

``Problem.entities`` and ``ReactionNetwork.entities`` contain the abstract
entity labels. ``ReactionTerm.entity_label`` identifies one entity, and
``EntitySelector`` implements the entity-ordering heuristic described in
the paper. The older ``ReactionTerm.letter`` and ``Domain.letters()`` accessors
remain available. Trace dictionaries include both ``entity_labels`` and
``letters``, and both ``focus_entity_label`` and ``focus_letter`` when a trace
has a focused entity.
