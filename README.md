# Where Entropy Is Measured Matters

**Policy Geometry in Bounded Continuous-Control PPO**

Yiyang He, Zhichun Zhou, Ziwei Wang, Tao Xue and Haolin Fei

[Paper](paper/11675_TMLR_CameraReady.pdf) · [OpenReview](https://openreview.net/forum?id=Wz8kfzhWWM) · [LaTeX](paper/main.tex) · [Downloads and checkpoints](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/tag/v1.1.8)

[Download the LaTeX project](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.1.8/11675_TMLR_CameraReady_LaTeX.zip) · [CPU motor records](motor_cpu/) · [October supplement](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.1.8/11675_October_supplement.zip) · [SHA-256 checksums](SHA256SUMS.txt)

Why does a bounded policy keep reaching its action limits? The learned mean can lie near a bound, or sampling noise can push actions there. We separate these effects on the same visited states in MyoLeg and Dog-Stand. For a tanh-transformed Gaussian at fixed dispersion, maximizing entropy after the transform has a direct gradient that pulls a free nonzero latent mean toward zero. The return ranking varies between tasks.

Version 1.1.8 contains the 29-page camera-ready paper and its [abstract](paper/abstract.txt). Section 5.1 separates mean placement from dispersion on the same states. Sections 5.2 and 5.3 report the entropy comparisons. Sections 5.4–5.6 cover mean penalties, temporal behavior, and sensitivity analyses.

The figures and tables label the stochastic baseline **No bonus**. This condition uses no entropy bonus or direct mean penalty. The archived data use the keys `none` and `noent` for this baseline.

## Reproduce the interaction contrast

Tables 2 and 3 report the interaction contrast in percentage points. For each training seed we compute **I = (P₁₁ − P₁₀) − (P₀₁ − P₀₀)** using unrounded occupancies expressed as percentages. P₁₁ is the expected total occupancy on the stochastic rollout states. P₁₀ retains only the learned means on those same states. P₀₁ is dispersion-only occupancy, evaluated by centering the means and averaging the Gaussian tail probabilities over action dimensions. P₀₀ is zero at all tested margins.

| Condition | MyoLeg, Table 2 | Dog-Stand, Table 3 |
| --- | ---: | ---: |
| Latent entropy H(u) | −41.10 ± 2.27 | −9.16 ± 1.31 |
| No bonus | +2.56 ± 0.23 | +1.35 ± 0.16 |
| Tanh-squared mean penalty | — | +0.05 ± 0.02 |
| Pre-tanh ℓ₂ | — | +0.89 ± 0.12 |
| Executed-action entropy H(a) | +4.77 ± 0.21 | +3.06 ± 0.68 |

The entries are means ± sample SD in percentage points across training seeds 0, 1 and 2 at a 5% boundary margin. MyoLeg runs completed 145,022,976 steps and Dog-Stand runs completed 3,000,320 steps. The two direct penalties were tested only in Dog-Stand. The verifier prints the seed-level contrasts and checks the differences between No bonus and H(a) in Sections 5.2 and 5.3. Rounding occurs after taking each difference, so subtracting printed table entries can shift the last digit.

## Motor occupancy in Table 1 and Figure 2A

We compute occupancy at both margins on the same CPU rollouts. Each of the three checkpoints contributes 30 stochastic episodes. Occupancy counts individual motor action components. The paper reports the mean and sample standard deviation of the three checkpoint percentages.

| Motor margin | Executed motor action | Occupancy | Where to find it |
| --- | --- | --- | --- |
| 5% of the full range | abs(a) ≥ 0.90 | **10.21% ± 0.15%** | Introduction and Section 5.1 |
| 2.5% of the full range | abs(a) ≥ 0.95 | **9.49% ± 0.10%** | Table 1 and Section 5.1 |

The 10% motor label in Figure 2A comes from 433 of 4,200 components over the first 300 steps of one episode. Section 5.1 gives the three-run summaries over the full rollouts. See the [per-episode counts and replay instructions](motor_cpu/README.md).

For the Filter policy, Table 1 and the abstract report the observed frequency (89.07%). Section 5.1 reports the expected occupancy in Figure 2B (89.06%) on a separate set of rollouts from the same checkpoints. All four cells in that decomposition use the same states.

The [v1.0.0 archive](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/tag/v1.0.0) and the three original CUDA records for [run 0](original/motor_margin_s0.json), [run 1](original/motor_margin_s1.json) and [run 2](original/motor_margin_s2.json) remain available for reproducing the earlier 10.12% ± 0.06% estimate. The archived script `original/verify_release.py` checks that historical snapshot. Use the root scripts below for the current paper.

## Check the paper's numbers

Run these commands from the repository root with Python 3.9 or later. All three use only the standard library and the included records.

```sh
python verify_tables.py
python -m unittest -v test_verify_tables
python verify_files.py
```

`verify_tables.py` recomputes 375 numerical results in Tables 1–8 and 11, checks them against `paper/main.tex`, and separately checks both motor thresholds against the same 90 episodes. The 375 statistics include six interaction entries in Table 2 and ten in Table 3. The script separately checks the comparisons in Sections 5.2–5.4 and key configuration and architecture entries in Tables 9 and 10. The tests check that changes to the values, signs, headers, condition labels and contrasts are detected. `verify_files.py` checks the PDF and the archived files against the release, CPU, original and October manifests. To verify the October coefficient sweep, estimator statistics and per-actuator records in more detail, install NumPy and run `python october/verify_summaries.py`.

To verify the interaction contrasts directly from the supplement, run the following command from the repository root. After extracting the standalone ZIP, run the same script from its top-level directory without the october/ prefix.

~~~sh
python october/verify_interactions.py
~~~

The script also reproduces the 1.82 ratio of geometric mean standard deviations in Section 5.4 and the Dog-Stand temporal summaries in Figure 6. The ratio is the exponential of the unrounded difference between two mean log standard deviations. For the temporal metrics, the evaluator uses normalized actions y = tanh(u) before affine rescaling.

## Locate each experiment

| Paper | Records and code |
| --- | --- |
| Table 1 and Figure 2 | [CPU replay](motor_cpu/), [original evaluations](original/), including `verify_table1_CANONICAL_FINAL.json`, condition-specific evaluations, `clipdecomp_filter_seed*.json` and `fig_traces.json` |
| Tables 2, 3 and 8, Figures 3–6 | [MyoLeg and Dog-Stand](original/) evaluation JSONs, per-buffer gradient measurements, temporal diagnostics and training logs |
| Tables 4, 5 and 11, Figure 7 | [October records](october/data/rebuttal/results/), [analysis code](october/code_snapshots/) and [input mapping](october/manifest.json) |
| Tables 6 and 7 | [MyoLeg margins](original/margin_myoleg.json), [Dog-Stand margins](original/margin_dog.json) and [shared states](original/common_state_dog.json) |
| Tables 9 and 10 | [Environment and checkpoint metadata](original/release_manifest.json), [MyoLeg training](original/step2_train_muscle_tanh_env.py) and [Dog-Stand training](original/ppo_dog_entropy_space.py) |

Table 1 uses the three fixed-step symmetric-τ checkpoints at 145,001,172 steps in the `symtau` entry of [verify_table1_CANONICAL_FINAL.json](original/verify_table1_CANONICAL_FINAL.json). The [best-checkpoint evaluations](original/symtau_best_canonical.json) are separate. Use the repository-level `verify_tables.py` for the camera-ready results.

For Table 7, each donor contributes episodes 0–9. The diagonal entries in [common_state_dog.json](original/common_state_dog.json) therefore use the first ten stochastic episodes of each policy in Table 3, which uses episodes 0–29. Each episode includes the observation immediately after reset and before the first action. The extra autoreset observation after the last action is excluded.

All earlier evaluation records and training code snapshots are unchanged. The [October supplement](october/README.txt) also includes the three pre-tanh ℓ₂ evaluations, the [24 seed-level contrasts](october/data/interaction_by_seed.csv) and a [standalone verification script](october/verify_interactions.py). Its [manifest](october/manifest.json) maps each analysis to its source records. The August README, table numbering, anonymous URL, checkpoint plans and plotting scripts in `original/` describe that earlier snapshot. Use this page, the root scripts and the [v1.1.8 release](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/tag/v1.1.8) for the camera-ready paper.

## Recreate the plots and estimator analysis

Figures 2–7 require NumPy and Matplotlib. The release plots were checked with Python 3.9.25, NumPy 2.0.2 and Matplotlib 3.9.4. The estimator replay additionally uses SciPy and PyTorch on CPU. See the [recorded versions](original/env_freeze.txt).

```sh
python make_figures.py
python make_figure7.py
python october/replay_estimator.py
```

The figure scripts write to `figures/`. They preserve the manuscript files in `paper/figures/`. The Figure 7 script verifies 114 seed-level points and 38 actuator means against the October records. Figure 1 is a TikZ diagram in the paper. The estimator replay reads frozen policy outputs and writes its results to `october/replayed_results/estimator/`. The released PDF was compiled in Overleaf using pdfLaTeX with TeX Live 2026. To rebuild it, use `paper/main.tex` as the root file and run pdfLaTeX, BibTeX, and two more pdfLaTeX passes. Other TeX engines may change line breaks and pagination.

## Download trained policies

[Release v1.1.8](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/tag/v1.1.8) includes the paper, LaTeX, [CPU replay package](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.1.8/11675_Motor_CPU_Records.zip), October supplement and the following three checkpoint archives. All three checkpoint archives retain their v1.0.0 hashes.

| Download | Files | Contents |
| --- | ---: | --- |
| [MyoLeg controls](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.1.8/MyoLeg_controls.zip) | 18 | Table 1 configurations, including the 145,001,172-step and best symmetric-time-constant checkpoints for each seed |
| [MyoLeg entropy comparison](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.1.8/MyoLeg_entropy.zip) | 9 | Three entropy conditions, three training seeds, 145,022,976 environment steps |
| [Dog-Stand sweep](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.1.8/DogStand_sweep.zip) | 12 | Two additional nonzero coefficients, two entropy objectives and three seeds |

The original [Dog-Stand checkpoints](original/dog_runs_final3m/) are already in the repository. They include 15 final policies and their intermediate saves. The October sweep reuses the original no-entropy runs and the two original entropy conditions at 0.001.

Download the three ZIPs into one directory and check them without deserializing any policies.

```sh
python verify_files.py --weights /path/to/downloads
```

To check the complete release, put all eight assets (including `SHA256SUMS.txt`) in one directory. The command below checks the release digests, compares the LaTeX project, CPU files and October package with the tracked files, and verifies the 39 archived checkpoints.

```sh
python verify_files.py --release /path/to/downloads
```

The [index](checkpoints.json) records SHA-256 digests for the archives and each of their 39 members. Extract the outer ZIPs into a working copy of `original/` to restore relative paths. Keep the individual Stable-Baselines3 model ZIPs intact. For Dog-Stand, the [October manifest](october/manifest.json) identifies the exact checkpoint for each evaluation. Each of the twelve additional coefficient runs was trained from initialization.

## Running the simulators

The archived environment used Python 3.9.25, PyTorch 2.8.0, Stable-Baselines3 2.7.1 and MuJoCo 3.3.0. Use the [environment record](original/release_manifest.json) and [package list](original/env_freeze.txt) to choose compatible packages for your system. Run the original training and evaluation scripts from a working copy of `original/`. Adjust local paths before using the archived launchers.

For MyoLeg, obtain motion clip `02_01.c3d` (subject 2, trial 1) from the [CMU Motion Capture Database](http://mocap.cs.cmu.edu/), check the hash under `third_party_assets` in the original manifest, and place the file in the working directory. With MyoSuite installed, run `python step1_generate_hybrid_model.py`. The raw motion file and third-party simulator assets are distributed by their providers.

For the symmetric-time-constant continuation, use `step2_train_muscle_symmetric_tau.py --resume <checkpoint>` with the corresponding seed and remaining training budget. The archived helper `continue_symtau_to_145M.py` expects a module-level environment factory that the training script defines locally. Table 1 uses the fixed-step checkpoints for all three runs.

The Dog-Stand PPO implementation adapts [CleanRL's continuous-action PPO](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py). The [CleanRL MIT notice](CLEANRL-LICENSE.txt) applies to those upstream portions in both snapshots.
