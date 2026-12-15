# Where Entropy Is Measured Matters

**Policy Geometry in Bounded Continuous-Control PPO**

Yiyang He, Zhichun Zhou, Ziwei Wang, Tao Xue and Haolin Fei

[Paper](paper/11675_TMLR_CameraReady.pdf) · [OpenReview](https://openreview.net/forum?id=Wz8kfzhWWM) · [LaTeX](paper/main.tex) · [Downloads and checkpoints](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/tag/v1.0.0)

Why does a bounded policy keep reaching its action limits? The learned mean can lie near a bound, or sampling noise can push actions there. We separate these effects on the same visited states in MyoLeg and Dog-Stand. For a tanh-transformed Gaussian, maximizing entropy after the transform pulls a nonzero latent mean toward zero. The return ranking varies between tasks.

## Check the paper's numbers

Run from the repository root with Python 3.9 or later. The first two commands use only the standard library. They require no model downloads, simulator, GPU or training.

```sh
python verify_tables.py
python verify_files.py
```

`verify_tables.py` recomputes 359 printed numerical results in Tables 1–8 and 11. Tables 9 and 10 describe training settings and architectures. `verify_files.py` checks the archived files against the original and October manifests. To verify the October coefficient sweep, estimator statistics and per-actuator records in more detail, install NumPy and run `python october/verify_summaries.py`.

## Locate each experiment

| Paper | Records and code |
| --- | --- |
| Table 1 and Figure 2 | [Original evaluations](original/), including `verify_table1_CANONICAL_FINAL.json`, condition-specific evaluations, `clipdecomp_filter_seed*.json` and `fig_traces.json` |
| Tables 2, 3 and 8, Figures 3–6 | [MyoLeg and Dog-Stand](original/) evaluation JSONs, per-buffer gradient measurements, temporal diagnostics and training logs |
| Tables 4, 5 and 11, Figure 7 | [October records](october/data/rebuttal/results/), [analysis code](october/code_snapshots/) and [input mapping](october/manifest.json) |
| Tables 6 and 7 | [MyoLeg margins](original/margin_myoleg.json), [Dog-Stand margins](original/margin_dog.json) and [shared states](original/common_state_dog.json) |
| Tables 9 and 10 | [Environment and checkpoint metadata](original/release_manifest.json), [MyoLeg training](original/step2_train_muscle_tanh_env.py) and [Dog-Stand training](original/ppo_dog_entropy_space.py) |

The files in `original/` and `october/` preserve the bytes used by their respective manifests. The August README, table numbering, anonymous URL, checkpoint plans and plotting scripts in `original/` describe that earlier snapshot. Use this page, the root scripts and the [v1.0.0 release](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/tag/v1.0.0) for the camera-ready paper.

## Recreate the plots and estimator analysis

Figures 2–7 require NumPy and Matplotlib. The estimator replay additionally uses SciPy and PyTorch on CPU. See the [recorded versions](original/env_freeze.txt).

```sh
python make_figures.py
python make_figure7.py
python october/replay_estimator.py
```

The figure scripts write to `figures/`. Figure 1 is a TikZ diagram in the paper. The estimator replay reads frozen policy outputs and writes its results to `october/replayed_results/estimator/`. To build the paper, run `tectonic main.tex` inside `paper/`.

## Download trained policies

[Release v1.0.0](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/tag/v1.0.0) contains the paper, LaTeX, October supplement and these three additional checkpoint archives.

| Download | Files | Contents |
| --- | ---: | --- |
| [MyoLeg controls](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.0.0/MyoLeg_controls.zip) | 18 | Table 1 configurations, including both terminal and selected symmetric-time-constant checkpoints |
| [MyoLeg entropy comparison](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.0.0/MyoLeg_entropy.zip) | 9 | Three entropy conditions, three training seeds, 145,022,976 environment steps |
| [Dog-Stand sweep](https://github.com/hyy2566/policy-geometry-ppo-entropy/releases/download/v1.0.0/DogStand_sweep.zip) | 12 | Two additional nonzero coefficients, two entropy objectives and three seeds |

The original [Dog-Stand checkpoints](original/dog_runs_final3m/) are already in the repository. They include 15 final policies and their intermediate saves. The October sweep reuses the original no-entropy runs and the two original entropy conditions at 0.001.

Download the three ZIPs into one directory and check them without deserializing any policies.

```sh
python verify_files.py --weights /path/to/downloads
```

The [index](checkpoints.json) records SHA-256 digests for the archives and each of their 39 members. Extract the outer ZIPs into a working copy of `original/` to restore relative paths. Keep the individual Stable-Baselines3 model ZIPs intact. For Dog-Stand, the [October manifest](october/manifest.json) identifies the exact checkpoint for each evaluation, including resumed runs.

## Running the simulators

The archived environment used Python 3.9.25, PyTorch 2.8.0, Stable-Baselines3 2.7.1 and MuJoCo 3.3.0. Use the [environment record](original/release_manifest.json) and [package list](original/env_freeze.txt) to choose compatible packages for your system. Run the original training and evaluation scripts from a working copy of `original/`. Adjust local paths before using the archived launchers.

For MyoLeg, obtain motion clip `02_01.c3d` (subject 2, trial 1) from the [CMU Motion Capture Database](http://mocap.cs.cmu.edu/), check the hash under `third_party_assets` in the original manifest, and place the file in the working directory. With MyoSuite installed, run `python step1_generate_hybrid_model.py`. The raw motion file and third-party simulator assets are distributed by their providers.

The Dog-Stand PPO implementation adapts [CleanRL's continuous-action PPO](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py). The [CleanRL MIT notice](CLEANRL-LICENSE.txt) applies to those upstream portions in both snapshots.
