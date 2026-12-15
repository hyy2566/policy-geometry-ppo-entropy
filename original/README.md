# Where Entropy Is Measured Matters — anonymized code and frozen results

Flat layout, deliberately: it mirrors the working directory that every recorded
script SHA-256 refers to, so sibling imports, log paths, and hash provenance all
remain valid. Run everything from this directory; no PYTHONPATH setup is needed.

## Install
Python 3.9 (results were produced with 3.9.25). Create a fresh environment and
install the pinned packages from `env_freeze.txt` (PyTorch 2.8.0/CUDA 12.8,
Stable-Baselines3 2.7.1, Gymnasium 0.29.1, MyoSuite, dm_control, shimmy,
numpy 2.0.2). PyTorch CUDA wheels need the index flag:
`pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128`. The full lockfile and system record are in `release_manifest.json`.

## Verify the reported tables and headline metrics (no simulator needed)
    python verify_release.py
The verifier prints its check count at runtime; the checks reconstruct the headline cells of Tables 1-3 (every Table 3 row
and the Beta dispersion cell included), the P01 column, both gradient-cosine
sets, the Figure 6 temporal metrics, the latent-box incidence, the motor
dual-threshold values, the script-provenance ties, and the 48/48 margin
orderings directly from the frozen JSONs, with PASS/FAIL per line.

## Data setup for re-running evaluators
1. Download CMU mocap clip `02_01.c3d` from mocap.cs.cmu.edu, place it here,
   check its SHA-256 against `release_manifest.json`. The two released patch
   modules adjust `c3d.Reader` behavior at import time; the file itself is
   never modified.
2. Generate the hybrid model XML: `python step1_generate_hybrid_model.py`
   (writes a local `hybrid_model_path.txt`; the release ships none on purpose).

## Checkpoints
Dog: all final and late checkpoints are included under `dog_runs_final3m/`
(180 files). MyoLeg: the nine 145M final checkpoints are not shipped for size;
their SHA-256 values appear under `sb3_checkpoints` in `release_manifest.json`
(all nine entries), and the files will be archived with a DOI upon acceptance.

## Source of record (table -> script -> frozen JSON)
Table 1: verify_table1.py -> verify_table1_CANONICAL_FINAL.json (+motor/beta/symtau);
  the Beta log-dispersion cell (-1.938 +/- 0.008) is beta_log_state_mean_sigma_eff
  (aggregate log_sigma_mean) in verify_table1_beta_FIXED2.json
Table 2: eval_tanh_checkpoints.py -> tanh_eval_*_145M*.json (P11 = analytic
  sat_expected_prob; P10 = sat_mean_action); P01 column: margin_sensitivity.py
  -> margin_myoleg.json, cells at the 0.05 margin
Table 3/4: eval_dog_checkpoints.py -> dogeval_*.json; margin_sensitivity.py -> margin_dog.json
Table 5: common_state_dog.py -> common_state_dog.json
make_figures.py is the source-of-record figure builder for every manuscript figure.
Gradients (Fig. 3C/4C): diagnose_mu_sigma_gradients.py -> mugrad_*.json;
  diagnose_dog_mu_sigma_gradients.py -> doggrad_*.json
Sec. 4.1 clip incidence: latent_box_incidence.py -> latent_box_*.json
Table 1 caption motor 5%-of-range: motor_5pct_threshold.py -> motor_margin_s*.json

## Provenance notes
- Eight analysis scripts are byte-identical to the revisions whose sha256[:12]
  appear inside the frozen JSONs (eval_dog d76de28055ba, eval_tanh 5d7368106222,
  decompose 17c390cb4c70, common_state 4d8541043180, margin d916c6d8b06d,
  MyoLeg gradients ea5f65d3fe12, Dog gradients fc18940a5490, and the shared
  evaluation core myoleg_eval_core.py 19cebc1faa61). Incidental development
  comments — and any neutral working-directory literals — in these
  files were intentionally left untouched to preserve the hashes.
- The doggrad_*.json and dogeval_*_at*.json files were regenerated with the
  released script revisions (fc18940a5490 and d76de28055ba) after the original
  producing revisions were retired. The regeneration reproduced every published
  value, including the per-seed entropy-mean cosines to four decimals and the
  9/9 late-checkpoint ordering; run `python verify_release.py` to confirm.
- Aggregate `*_std` fields inside verify_table1_CANONICAL_FINAL.json are
  population standard deviations; the paper reports the sample SD (ddof=1),
  i.e. multiply by sqrt(3/2) for n=3 seeds. verify_release.py does this.
