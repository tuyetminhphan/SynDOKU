Benchmarks
==========

Run the benchmarks from a repository checkout. The commands below pass
input and output paths explicitly so they also work with an installed wheel.

The standard and reaction-enriched NOG runs both use network sizes
42, 63, 84, and 105 and seeds 0 through 9 by default.

Run the standard NOG ablation with configurations B0 through B16.

.. code-block:: console

   python -m syndoku.benchmarks.nog.run_ablation \
       --data-dir data/nog/mod_network_control/original_networks \
       --output results/nog_ablation/ablation.csv

Run the reaction-enriched NOG study with configurations B13, B15, and B16.

.. code-block:: console

   python -m syndoku.benchmarks.nog.run_reaction_enriched \
       --data-dir data/nog/mod_network_control/original_networks/extended_reactions \
       --output results/nog_reaction_enriched/reaction_extended.csv

Both commands checkpoint their CSV output and resume completed runs by
default. Use ``--sizes``, ``--seeds``, and ``--configs`` to select a subset.

Run the KEGG M00001 benchmark with the bundled reaction-center data.

.. code-block:: console

   python -m syndoku.benchmarks.kegg --configs B15 \
       --input data/kegg_M00001/M00001_abs_rc.json \
       --output results/kegg/M00001_backtrack.csv

Install the optional benchmark dependencies before rebuilding the KEGG
M00001 data.

.. code-block:: console

   python -m pip install '.[benchmark]'
