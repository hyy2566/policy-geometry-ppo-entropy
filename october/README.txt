Supplementary results for TMLR submission 11675
Where Entropy Is Measured Matters: Policy Geometry in Bounded Continuous-Control PPO

This package supplies the frozen records, analysis code and policy-output arrays
for Tables 4, 5 and 11 and Figure 7, together with selected canonical records
from the original experiments. manifest.json maps each result to its inputs.

Verify the reported summaries
  python verify_summaries.py
Requirements: Python 3 and NumPy.

The verifier checks the packaged file hashes, reconstructs the coefficient-study
summaries, recomputes the estimator statistics, and checks the per-actuator
JSON/CSV records and common-state aggregates. The coefficient study combines
the original baseline and coefficient records with the added coefficient runs.
Method-level summaries use three trained policies per condition.

Replay the estimator analysis and Figure 7
  python replay_estimator.py
  python replot_figure7.py

The estimator replay uses the included signed-mean and log-standard-deviation
arrays. It requires NumPy, SciPy, PyTorch and Matplotlib and runs on the CPU.
The figure replay requires NumPy and Matplotlib. Generated files are written to
replayed_results/.

Package layout
  manifest.json                 Result-to-input mapping and file fingerprints.
  data/original/                Original canonical evaluations and diagnostics.
  data/rebuttal/results/        Added evaluations and analysis summaries.
  data/rebuttal/shared_cache/   Policy-output arrays for the estimator replay.
  code_snapshots/               Training, evaluation and analysis implementations.
  verify_summaries.py           Summary verification.
  replay_estimator.py           Estimator replay from the packaged arrays.
  replot_figure7.py              Per-actuator plot generation.

For full training, the code snapshots require the project environment and
simulator/model/motion assets. Evaluating trained policies additionally requires
their checkpoints. Configure the <PROJECT_ROOT>, <ENV_ROOT> and <USER_ROOT>
placeholders when restoring that layout. The packaged verification and replay
helpers use relative paths.

The manifest records original and packaged SHA-256 fingerprints. Use the
packaged fingerprints to verify this distribution; the original fingerprints
identify the source records. Scientific records retain the fingerprints of the
inputs used in their analyses.
