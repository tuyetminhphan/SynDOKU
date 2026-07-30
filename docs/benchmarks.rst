Benchmarks
==========

Run the standard seeded NOG ablation:

.. code-block:: console

   python -m syndoku.benchmarks.nog.run_ablation

Run the reaction-enriched NOG study:

.. code-block:: console

   python -m syndoku.benchmarks.nog.run_reaction_enriched

Both commands checkpoint their CSV output and resume completed runs by
default. Use ``--sizes``, ``--seeds``, and ``--configs`` to select a subset.

Run the KEGG M00001 benchmark:

.. code-block:: console

   python -m syndoku.benchmarks.kegg --configs B15
