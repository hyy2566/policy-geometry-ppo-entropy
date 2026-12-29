Supplementary results for TMLR submission 11675
Where Entropy Is Measured Matters: Policy Geometry in Bounded Continuous-Control PPO

This package supplies the frozen records, analysis code and policy-output arrays
for Tables 4, 5 and 11 and Figure 7. It also includes the canonical evaluations
for the occupancy contrasts in Tables 2 and 3, temporal summaries for Figure 6
and selected records for other numerical checks. The manifest maps each
result to its inputs.

Verify the reported summaries
  python verify_summaries.py
Requirements: Python 3.9 or later and NumPy.

The verifier checks the packaged file hashes, reconstructs the coefficient-study
summaries, recomputes the estimator statistics, and checks the per-actuator
JSON/CSV records and common-state aggregates. The coefficient study combines
the original baseline and coefficient records with the added coefficient runs.
Method-level summaries use three trained policies per condition.

Recompute the interaction contrasts in Tables 2 and 3
  python verify_interactions.py
This check also runs inside verify_summaries.py. The standalone command uses
only the Python standard library. Both commands work offline.

The file data/interaction_by_seed.csv gives a row for each training run. It
links each row to the corresponding stochastic evaluation at the 5% margin.
For each condition we report training seeds 0, 1 and 2 in that order. The
labels latent, none and executed stand for H(u), no bonus and H(a). The
Dog-Stand labels tanh2 and l2 denote the two direct mean penalties.

P11 is the expected total occupancy on stochastic rollout states. P10 uses
the transformed latent mean on those same states. P01 is the dispersion-only
occupancy, computed from the two Gaussian tails at the centered mean for
each action dimension and then averaged. P00 is zero at the action midpoint.
Each P column is in percent. The per-seed interaction in percentage points is

  I = (P11 - P10) - (P01 - P00)

The helper checks each record and reports the mean and sample SD of the three
unrounded contrasts. It also computes paired differences by subtracting H(a)
from the no-bonus policy within each training seed. The two policies use
their own rollout states. The shared-state comparison is a separate analysis.

The same command reports the ratio of geometric mean standard deviations
for the executed-action entropy and pre-tanh L2 policies. We average log
standard deviations across dimensions and training runs, then exponentiate
the difference of the unrounded means.

For Figure 6, we use the temporal_secondary statistics saved by the Dog-Stand
evaluator. The command reports each seed and the mean across three seeds.
The flip rates are per component per second. Stochastic dwell is measured in
control steps. Deterministic total_variation is the mean absolute change in
normalized action components over consecutive time steps.

Replay the estimator analysis and Figure 7
  python replay_estimator.py
  python replot_figure7.py

The estimator replay uses the included signed-mean and log-standard-deviation
arrays. It requires NumPy, SciPy, PyTorch and Matplotlib and runs on the CPU.
The figure replay requires NumPy and Matplotlib. Generated files are written to
replayed_results/.

Table 1 uses the three fixed-step symmetric-tau checkpoints at 145,001,172
steps in the symtau entry of data/original/verify_table1_CANONICAL_FINAL.json.
The repository's original/symtau_best_canonical.json contains separate
best-checkpoint evaluations. To verify Table 1, run python verify_tables.py
from the root of the paper's GitHub repository.

For Table 7, each donor contributes episodes 0-9. The diagonal entries in
data/original/common_state_dog.json therefore use the first ten stochastic
episodes of each policy in Table 3, which uses episodes 0-29. Each episode
includes the observation immediately after reset and before the first action.
The extra autoreset observation after the last action is excluded.

Package layout
  manifest.json                 Result-to-input mapping and file fingerprints.
  data/interaction_by_seed.csv  Per-seed occupancy components and contrasts.
  data/original/                Original canonical evaluations and diagnostics.
  data/rebuttal/results/        Added evaluations and analysis summaries.
  data/rebuttal/shared_cache/   Policy-output arrays for the estimator replay.
  code_snapshots/               Training, evaluation and analysis implementations.
  verify_summaries.py           Summary verification.
  verify_interactions.py        Interaction contrasts from 24 evaluations.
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
