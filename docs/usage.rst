Usage
=====

Install SynDOKU from the repository:

.. code-block:: console

   python -m pip install .

Solve one of the bundled examples:

.. code-block:: console

   python run_backtrack.py data/toy_instances.json --example-id ex_9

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
