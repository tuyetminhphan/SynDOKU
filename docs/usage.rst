Usage
=====

Install SynDOKU from the repository:

.. code-block:: console

   python -m pip install .

Solve one of the bundled examples:

.. code-block:: console

   syndoku data/toy_instances.json --example-id ex_9

The Python interface exposes problem builders, validation constraints, and
solver factories:

.. code-block:: python

   from syndoku.models import ProblemBuilder
   from syndoku.solvers import make_solver
   from syndoku.validation import AtomBalance

   problem = ProblemBuilder.from_strings(
       reactions=["A+B>>C"],
       molecular_structures=["[H][H]", "O=O", "O"],
   )
   solver = make_solver("bt", atom=AtomBalance())
   result = solver.solve(problem, stop_at_first=True)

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
