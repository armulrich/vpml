Simulation, training and plotting
=================================

Kinetic simulations and benchmarks
----------------------------------

The benchmark suite reproduces the Fourier–Hermite examples in
`Issan et al. <https://arxiv.org/abs/2412.07073>`_. Run the suite or inspect
the available problems:

.. code-block:: bash

   bash benchmarks/run_all_benchmarks.sh out_bench/benchmarks
   python -m vpml.benchmarks.fh_benchmarks_2412_07073_jax --help

For physical-grid two-stream or bump-on-tail simulations:

.. code-block:: bash

   python -m vpml.benchmarks.fh_nonlinear_sim_jax two_stream --outdir out_bench/two_stream
   python -m vpml.benchmarks.fh_nonlinear_sim_jax bump_on_tail --help

Use :doc:`datasets` when the goal is a reproducible collection of Gaussian
reference trajectories rather than one benchmark calculation.

Closure training
----------------

The Fourier–Hermite interface-flux trainer and the low-moment FNO trainer use
different state representations and data formats. Select the appropriate
entry point before preparing training inputs:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Model
     - Entry point
   * - Fourier–Hermite interface closure
     - ``python -m vpml.training.interface_train --help``
   * - History or persistent-memory low-moment FNO
     - ``python -m vpml.training.low_moment_train --help``
   * - Persistent-memory low-moment FNO on Gaussian moment trajectories
     - ``python -m vpml.cli.gaussian_training --help``

For the interface closure, the maintained workflow script configures the solver,
reference cache, training and evaluation:

.. code-block:: bash

   bash model/train/run_fh_interface_flux_rollout.sh out_bench/interface_closure

The low-moment option ``--memory-backend burles_latent_fno`` supports a history-only
model with ``--latent-memory-dim 0`` or persistent memory with
``--latent-memory-dim 6``. Its expected inputs are defined by the trainer;
the Gaussian ``gaussian-moments`` and historical ``gaussian-fields-v1`` outputs
are not interchangeable with an older ``states.npy`` array.

Training on Gaussian trajectories
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Gaussian trainer reads the manifest from a completed reference directory.
The train, validation and test split is assigned by initial field shape and is
shared by all five strengths. Each 48-window training batch draws from shuffled
trajectory and start-time pairs. Every five batches give each strength equal
exposure. A cache stores each trajectory's conserved moments once on disk.

The model initializes its six latent channels from the reference moments at
the start of each window and an equilibrium-padded history. It predicts 600
steps at a spacing of 0.025. The loss averages the per-window relative L2
error in density, velocity, pressure and electric field over the whole
15-unit interval. Validation uses a fixed set of windows paired across
strengths. The test split is reserved for final evaluation.

Use the original E10 normalization archive with fresh model weights. A
continuation uses the same run directory, dataset and normalization. Each
checkpoint records the parameters, optimizer state and next batch. Time
limits and cumulative update or epoch targets control how long the worker
runs. Extending the target preserves the learning-rate schedule in optimizer
updates. For submission and accounting on Delta, see :doc:`delta`.

Comparing archived validation checkpoints
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In a validation phase, each check saves its own model and optimizer state in
``snapshots/step-NNNNNNNN/checkpoint.npz`` alongside its checksum receipt.
The latest and best checkpoints have separate names. To compare archived models
on a different selection of held-out windows, supply the same panel to all steps:

.. code-block:: bash

   python -m vpml.cli.gaussian_validation \
       --dataset "$reference" --run "$training_run" --normalization "$normalization" \
       --steps 400 450 500 --panel "$panel" --output "$new_results"

The panel JSON has a ``rows`` list. Each row identifies a validation trajectory
by manifest ``case_id`` and ``case_index``, and its window by ``anchor_index``.
Each report records the checkpoint identity, panel identity and per-window losses.
On Delta, ``--cache`` can reuse the indexed training cache. Locally, the evaluator
can read the completed reference files and use a temporary cache.

Autonomous Gaussian rollouts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Evaluate a saved checkpoint on one held-out field shape at selected strengths.
The diagnostic gives the seeded and trained models the same initial moments.
Each forecast carries its own state and memory through the recorded time
interval. The kinetic trajectory supplies the comparison energy.

.. code-block:: bash

   python -m vpml.diagnostics.gaussian_rollout \
       --dataset "$reference" --run "$training_run" --normalization "$normalization" \
       --checkpoint "$checkpoint" --checkpoint-sha256 "$checkpoint_sha256" \
       --shape-id "$shape_id" --strengths 0.1 0.3 0.5 0.7 1.0 --output "$results"
   python -m vpml.diagnostics.gaussian_rollout_plot "$results"

Use a fresh results directory for each checkpoint. The energy curves and
report can be copied and plotted on a machine without the training dataset.

Wavenumber transfer and linear Landau benchmarks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The design in ``benchmarks/wavenumber_transfer.json`` selects validation
coefficient sets, strengths, spatial fundamentals and a density-cosine
amplitude. Preparing a suite identifies exact matches in the two reference
archives and writes the missing cases into native solver manifests.

.. code-block:: bash

   python -m vpml.cli.benchmark_references prepare \
       --design benchmarks/wavenumber_transfer.json \
       --gaussian-manifest "$gaussian_reference/manifest.json" \
       --landau-manifest "$landau_archive/manifest.json" --out "$suite"

To generate the missing references on Delta, stage the prepared directory
and a pinned source checkout. Use the project Python environment and an
explicit cumulative GPU allowance. The launcher records submission IDs and
charges in the suite directory. The scheduler enforces the wall limit if the
client disconnects.

.. code-block:: bash

   python scripts/delta/run_benchmark_references.py test-submit \
       --out "$suite" --budget-su 1 --wall-minutes 55
   python scripts/delta/run_benchmark_references.py submit \
       --out "$suite" --budget-su 1 --wall-minutes 55
   python scripts/delta/run_benchmark_references.py budget --out "$suite" --budget-su 1

Copy completed references and their integrity records back to the evaluation
machine. For each checkpoint, supply its original normalization and training
protocol. Repeating the command verifies and reuses completed curves.

.. code-block:: bash

   python -m vpml.diagnostics.benchmark_rollout --manifest "$suite/suite.json" \
       --reference-root "gaussian_validation=$gaussian_reference" \
       --reference-root "gaussian_generated=$suite/gaussian" \
       --reference-root "landau_archive=$landau_archive/reference" \
       --reference-root "landau_generated=$suite/landau" \
       --protocol "$training_run/training-protocol.json" --normalization "$normalization" \
       --checkpoint "$checkpoint" --checkpoint-sha256 "$checkpoint_sha256" --output "$run"
   python -m vpml.diagnostics.benchmark_energy_plot --suite "$suite/suite.json" \
       --run "$run" --show-step "$optimizer_update" --output "$figures"

Provide additional ``--run`` directories to score other checkpoints against
the same references. For a different training dataset, verify overlap of its
initial conditions and pass its actual fundamentals with ``--training-k``.
The mixture tests hold the dimensionless initial profiles fixed across domains.
The single-cosine tests measure the damping rate from half the slope of log
peak energy and the oscillation frequency from the spacing of energy peaks.

Historical Modal runs
~~~~~~~~~~~~~~~~~~~~~

The retained Modal launchers reproduce their own fixed configurations. They
require the referenced cache and Modal authentication before use. Staging
uploads data; remote preflight allocates a GPU; launch commands train models.
These are distinct operations:

.. code-block:: bash

   bash model/train/stage_modal_burles_history_fno.sh
   modal run model/train/modal_burles_history_fno.py::preflight
   bash model/train/run_modal_burles_history_fno_E20.sh
   bash model/train/download_modal_burles_history_fno.sh

The latent-model counterpart is
``model/train/run_modal_burles_latent_fno_E20.sh``. These launchers resume their
recorded lineage; changing a scientific setting requires a new configuration
and output location. Keep their archived source snapshots available: a
maintained package refactor does not replace a frozen experiment's code.
Delta reference generation does not start training.

For Python integrations, import model implementations from ``vpml.models``,
rollouts from ``vpml.solvers`` and reusable training functions from their
owning ``vpml.training`` modules. The trainer entry points expose their command
interfaces; they are not aggregate import locations for shared helpers.

Resolution diagnostics
----------------------

.. code-block:: bash

   bash model/diagnostics/run_landau_resolution_diagnostics.sh out_bench/resolution
   python -m vpml.diagnostics.physical_velocity_grid_convergence --help
   python -m vpml.diagnostics.projection_quadrature_convergence --help

Use convergence comparisons alongside conservation and positivity diagnostics.
A finite trajectory or a conserved integral alone does not establish accuracy.

Frozen closure on a different spatial grid
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Choose one case from a benchmark suite and its original kinetic manifest.
Generate a new reference with the original kinetic discretization and a finer
moment output grid. Use a fresh directory for each artifact.

.. code-block:: bash

   python -m vpml.diagnostics.grid_reference --manifest "$suite" \
     --native-manifest "$native" --case-id "$case_id" --output-nx 256 \
     --output "$run/reference"
   for nx in 128 256; do
     python -m vpml.diagnostics.grid_rollout --reference "$run/reference/reference.npz" \
       --protocol "$protocol" --normalization "$normalization" \
       --checkpoint "$checkpoint" --checkpoint-sha256 "$checkpoint_sha256" \
       --nx "$nx" --output "$run/nx$nx"
   done
   python -m vpml.diagnostics.grid_comparison \
     --case "$run/reference" "$run/nx128" "$run/nx256" --output "$run/figures"

Both autonomous forecasts use the same kinetic initial condition and frozen
weights. The comparison evaluates the two forecasts on the fine reference
grid over their common finite time interval. It Fourier-interpolates the
coarse density, velocity and pressure and reports a relative error for each
field. Repeat ``--case`` for additional initial conditions. To check sensitivity
to the integration step, use ``--substeps 2`` on both grids and supply new output
directories. This preserves the physical intervals between history and output
samples. Compare runtime for completed trajectories on the same hardware,
with compilation reported separately.

For a runtime comparison at equal spatial resolution, pass both
``--kinetic-nx`` and ``--kinetic-nv`` to the reference generator, and set
``--output-nx`` to that kinetic spatial resolution. The reference records
the original and evaluated kinetic grid sizes. The density-mode report
compares the forecasts' complex Fourier coefficients with the reference
on the common time interval.

Plot saved energy trajectories
------------------------------

``scripts/plot_wavenumber_energy_comparison.py`` reads saved arrays without
training or evaluating a model:

.. code-block:: bash

   python scripts/plot_wavenumber_energy_comparison.py \
     --root /path/to/saved/run --output /path/to/new/energy.png

This renderer expects a 21-case held-out manifest and evaluation directories
for updates 2960, 4736 and 5920. Each array contains ``times``,
``teacher_energy`` and ``model_energy``. It checks agreement of the saved
reference trajectories and writes a provenance sidecar. Use a new output path;
existing figures are not overwritten. ``--style families`` and ``--footer``
select the optional labels. This is a renderer for that saved format, not a
generic dataset evaluator.
