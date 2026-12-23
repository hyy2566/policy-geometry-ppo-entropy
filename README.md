# Where Entropy Is Measured Matters

**Policy Geometry in Bounded Continuous-Control PPO**

Yiyang He, Zhichun Zhou, Ziwei Wang, Tao Xue and Haolin Fei

[Paper](paper/11675_TMLR_CameraReady.pdf) · [OpenReview](https://openreview.net/forum?id=Wz8kfzhWWM) · [LaTeX](paper/main.tex) · [Downloads and checkpoints](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/tag/v1.1.3)

[Download the LaTeX project](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.1.3/11675_TMLR_CameraReady_LaTeX.zip) · [CPU motor records](motor_cpu/) · [October supplement](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.1.3/11675_October_supplement.zip) · [SHA-256 checksums](SHA256SUMS.txt)

Why does a bounded policy keep reaching its action limits? The learned mean can lie near a bound, or sampling noise can push actions there. We separate these effects on the same visited states in MyoLeg and Dog-Stand. For a tanh-transformed Gaussian at fixed dispersion, maximizing entropy after the transform has a direct gradient that pulls a free nonzero latent mean toward zero. The return ranking varies between tasks.

Version 1.1.3 contains the 28-page camera-ready paper and its [abstract](paper/abstract.txt). Section 5.1 separates mean placement from dispersion on the same states. Sections 5.2 and 5.3 report the entropy comparisons. Sections 5.4–5.6 cover mean penalties, temporal behavior, and sensitivity analyses.

The figures and tables label the stochastic baseline **No bonus**. This condition uses no entropy bonus or direct mean penalty. The archived data use the keys `none` and `noent` for this baseline.

## Motor occupancy in Table 1 and Figure 2A

We compute occupancy at both margins on the same CPU rollouts. Each of the three checkpoints contributes 30 stochastic episodes. Occupancy counts individual motor action components. The paper reports the mean and sample standard deviation of the three checkpoint percentages.

| Motor margin | Executed motor action | Occupancy | Where to find it |
| --- | --- | --- | --- |
| 5% of the full range | abs(a) ≥ 0.90 | **10.21% ± 0.15%** | Introduction, Section 5.1 and Figure 2A caption |
| 2.5% of the full range | abs(a) ≥ 0.95 | **9.49% ± 0.10%** | Table 1 and Figure 2A caption |

The 10% label inside the motor heatmap counts the displayed 300 steps. The three-run summary in the caption uses the full rollouts. See the [per-episode counts and replay instructions](motor_cpu/README.md).

The [v1.0.0 archive](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/tag/v1.0.0) and the three original CUDA records for [seed 0](original/motor_margin_s0.json), [seed 1](original/motor_margin_s1.json) and [seed 2](original/motor_margin_s2.json) remain available for reproducing the earlier 10.12% ± 0.06% estimate. The archived script `original/verify_release.py` checks that historical snapshot. Use the root scripts below for the current paper.

## Check the paper's numbers

Run these commands from the repository root with Python 3.9 or later. Both use only the standard library and the included records.

```sh
python verify_tables.py
python verify_files.py
```

`verify_tables.py` recomputes 359 numerical results in Tables 1–8 and 11, checks them against `paper/main.tex`, and separately checks both motor thresholds against the same 90 episodes. Tables 9 and 10 describe training settings and architectures. `verify_files.py` checks the PDF and the archived files against the release, CPU, original and October manifests. To verify the October coefficient sweep, estimator statistics and per-actuator records in more detail, install NumPy and run `python october/verify_summaries.py`.

## Locate each experiment

| Paper | Records and code |
| --- | --- |
| Table 1 and Figure 2 | [CPU replay](motor_cpu/), [original evaluations](original/), including `verify_table1_CANONICAL_FINAL.json`, condition-specific evaluations, `clipdecomp_filter_seed*.json` and `fig_traces.json` |
| Tables 2, 3 and 8, Figures 3–6 | [MyoLeg and Dog-Stand](original/) evaluation JSONs, per-buffer gradient measurements, temporal diagnostics and training logs |
| Tables 4, 5 and 11, Figure 7 | [October records](october/data/rebuttal/results/), [analysis code](october/code_snapshots/) and [input mapping](october/manifest.json) |
| Tables 6 and 7 | [MyoLeg margins](original/margin_myoleg.json), [Dog-Stand margins](original/margin_dog.json) and [shared states](original/common_state_dog.json) |
| Tables 9 and 10 | [Environment and checkpoint metadata](original/release_manifest.json), [MyoLeg training](original/step2_train_muscle_tanh_env.py) and [Dog-Stand training](original/ppo_dog_entropy_space.py) |

The original and October archives are byte-identical to those in v1.0.0. The August README, table numbering, anonymous URL, checkpoint plans and plotting scripts in `original/` describe that earlier snapshot. Use this page, the root scripts and the [v1.1.3 release](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/tag/v1.1.3) for the camera-ready paper.

## Recreate the plots and estimator analysis

Figures 2–7 require NumPy and Matplotlib. The estimator replay additionally uses SciPy and PyTorch on CPU. See the [recorded versions](original/env_freeze.txt).

```sh
python make_figures.py
python make_figure7.py
python october/replay_estimator.py
```

The figure scripts write to `figures/`. Figure 1 is a TikZ diagram in the paper. The estimator replay reads frozen policy outputs and writes its results to `october/replayed_results/estimator/`. The released PDF was compiled in Overleaf using pdfLaTeX with TeX Live 2026. To rebuild it, use `paper/main.tex` as the root file and run pdfLaTeX, BibTeX, and two more pdfLaTeX passes. Other TeX engines may change line breaks and pagination.

## Download trained policies

[Release v1.1.3](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/tag/v1.1.3) includes the paper, LaTeX, [CPU replay package](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.1.3/11675_Motor_CPU_Records.zip), October supplement and the following three checkpoint archives. The checkpoint archives and October supplement have the same hashes as in v1.0.0.

| Download | Files | Contents |
| --- | ---: | --- |
| [MyoLeg controls](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.1.3/MyoLeg_controls.zip) | 18 | Table 1 configurations, including both terminal and selected symmetric-time-constant checkpoints |
| [MyoLeg entropy comparison](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.1.3/MyoLeg_entropy.zip) | 9 | Three entropy conditions, three training seeds, 145,022,976 environment steps |
| [Dog-Stand sweep](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.1.3/DogStand_sweep.zip) | 12 | Two additional nonzero coefficients, two entropy objectives and three seeds |

The original [Dog-Stand checkpoints](original/dog_runs_final3m/) are already in the repository. They include 15 final policies and their intermediate saves. The October sweep reuses the original no-entropy runs and the two original entropy conditions at 0.001.

Download the three ZIPs into one directory and check them without deserializing any policies.

```sh
python verify_files.py --weights /path/to/downloads
```

To check the complete release, put all eight assets (including `SHA256SUMS.txt`) in one directory. The command below checks the release digests, compares the LaTeX project, CPU files and October package with the tracked files, and verifies the 39 archived checkpoints.

```sh
python verify_files.py --release /path/to/downloads
```

The [index](checkpoints.json) records SHA-256 digests for the archives and each of their 39 members. Extract the outer ZIPs into a working copy of `original/` to restore relative paths. Keep the individual Stable-Baselines3 model ZIPs intact. For Dog-Stand, the [October manifest](october/manifest.json) identifies the exact checkpoint for each evaluation, including resumed runs.

## Running the simulators

The archived environment used Python 3.9.25, PyTorch 2.8.0, Stable-Baselines3 2.7.1 and MuJoCo 3.3.0. Use the [environment record](original/release_manifest.json) and [package list](original/env_freeze.txt) to choose compatible packages for your system. Run the original training and evaluation scripts from a working copy of `original/`. Adjust local paths before using the archived launchers.

For MyoLeg, obtain motion clip `02_01.c3d` (subject 2, trial 1) from the [CMU Motion Capture Database](http://mocap.cs.cmu.edu/), check the hash under `third_party_assets` in the original manifest, and place the file in the working directory. With MyoSuite installed, run `python step1_generate_hybrid_model.py`. The raw motion file and third-party simulator assets are distributed by their providers.

The Dog-Stand PPO implementation adapts [CleanRL's continuous-action PPO](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py). The [CleanRL MIT notice](CLEANRL-LICENSE.txt) applies to those upstream portions in both snapshots.
