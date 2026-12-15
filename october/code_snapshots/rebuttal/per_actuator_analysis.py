#!/usr/bin/env python3
"""Reproduce canonical Dog donor-state audit and retain actuator-level geometry.

Read-only with respect to all original experiments. New outputs live exclusively
in rebuttal_20261009/results/per_actuator and shared_cache/dog_common_state.
Training seeds, not state-action components, are the replication unit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
LABELS = ("latent", "none", "executed", "tanh2", "l2")
DISPLAY = {"latent": "H(u)", "none": "No entropy", "executed": "H(a)",
           "tanh2": "tanh² penalty", "l2": "Pre-tanh L2"}
PROTOCOL = "dog-per-actuator-rebuttal-20261009-v1"


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def save_npz_atomic(path, metadata, **arrays):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, metadata_json=np.asarray(json.dumps(metadata)), **arrays)
    os.replace(tmp, path)


def save_json_atomic(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def signed_means(agent, raw, stats, th, batch=4096):
    mean, var = stats
    pieces = []
    for start in range(0, len(raw), batch):
        x = np.clip((raw[start:start + batch] - mean) / np.sqrt(var + 1e-8), -10, 10)
        with th.no_grad():
            pieces.append(agent.actor_mean(th.as_tensor(x, dtype=th.float32)).cpu().numpy())
    out = np.concatenate(pieces)
    assert out.shape == (len(raw), 38) and np.all(np.isfinite(out))
    return out


def stats_by_actuator(mu, log_std, threshold):
    from scipy.special import ndtr
    m = mu.astype(np.float64)
    sd = np.exp(log_std)[None, :]
    p10 = (np.abs(m) >= threshold).mean(axis=0) * 100
    p11 = (ndtr((-threshold - m) / sd) + ndtr((m - threshold) / sd)).mean(axis=0) * 100
    p01 = 2 * ndtr(-threshold / sd[0]) * 100
    return {"n_states": len(mu), "P10": float(p10.mean()),
            "P10_per_dim": p10.tolist(), "P11_per_dim": p11.tolist(),
            "P01_per_dim": p01.tolist(),
            "abs_mu_mean_per_dim": np.abs(m).mean(axis=0).tolist(),
            "log_std_per_dim": log_std.tolist()}


def actuator_names(envs):
    base = envs.envs[0].unwrapped
    physics = getattr(getattr(base, "_env", None), "physics", None)
    if physics is None:
        raise RuntimeError("Unable to inspect the canonical dm_control actuator names")
    names = [physics.model.id2name(i, "actuator") for i in range(physics.model.nu)]
    assert len(names) == 38 and len(set(names)) == 38 and all(names)
    return names


def make_plots(result, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    names = result["actuator_names"]
    cells = result["cells"]
    values = np.asarray([[cells[f"{s}|pooled|{lab}"]["P10_per_dim"]
                          for lab in LABELS] for s in range(3)])
    avg = values.mean(axis=0)
    fig, ax = plt.subplots(figsize=(8.0, 13.0))
    im = ax.imshow(avg.T, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(5), [DISPLAY[x] for x in LABELS], rotation=22, ha="right")
    ax.set_yticks(range(38), names, fontsize=8)
    ax.set_title("Mean-only boundary occupancy by actuator\nSame pooled states; mean of 3 training seeds", pad=13)
    fig.colorbar(im, ax=ax, shrink=.6, label=r"$P_{10,i}$ (%)")
    fig.text(.5, .018, "Each seed: equal mixture of 3,000 states from each of five donors.\n"
             "Boundary: |tanh μ| ≥ 0.9. Policies use their own frozen observation normalizers.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"pooled_p10_actuator_heatmap.{ext}", dpi=200)
    plt.close(fig)

    dif = values[:, 0] - values[:, 2]
    fig, ax = plt.subplots(figsize=(9.0, 13.0))
    y = np.arange(38)
    colors = ("#2166ac", "#b35806", "#5e3c99")
    for s in range(3):
        ax.scatter(dif[s], y + (s - 1) * .16, s=19, alpha=.8,
                   label=f"Training seed {s}", color=colors[s])
    ax.scatter(dif.mean(axis=0), y, marker="D", s=27, color="black", label="Seed mean", zorder=5)
    ax.axvline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_yticks(y, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(r"$P_{10,i}[H(u)] - P_{10,i}[H(a)]$ (percentage points)")
    ax.set_title("Reduction in mean-only boundary occupancy\nAll 38 actuators; same pooled states")
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"pooled_p10_paired_differences.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference-tolerance-pp", type=float, default=1e-6)
    args = ap.parse_args()
    out_dir = HERE / "results" / "per_actuator"
    cache_dir = HERE / "shared_cache" / "dog_common_state"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    import torch as th
    import gymnasium as gym
    import common_state_dog as C
    import ppo_dog_entropy_space as P
    th.set_num_threads(1)
    th.set_num_interop_threads(1)
    ref_path = ROOT / "common_state_dog.json"
    reference = json.loads(ref_path.read_text(encoding="utf-8"))
    started = time.monotonic()
    result = {"metadata": {"protocol": PROTOCOL, "device": "cpu", "torch_threads": 1,
              "torch_version": th.__version__, "numpy_version": np.__version__,
              "gymnasium_version": gym.__version__, "seeds": [0, 1, 2],
              "conditions": list(LABELS), "donor_episodes": 10, "max_steps": 1000,
              "reset_and_action_noise_seeds": list(range(10)),
              "pool_per_donor": 3000, "pool_rng_seed": 12345,
              "u_star": C.U_STAR, "reference_sha256": sha_file(ref_path),
              "collector_script_sha256": sha_file(ROOT / "common_state_dog.py"),
              "analysis_script_sha256": sha_file(__file__),
              "replication_unit": "training seed; n=3; no state- or actuator-level significance test",
              "normalization": "raw pre-action states; each policy uses its own restored frozen obs_rms"},
              "provenance": {}, "cells": {}, "reference_audit": []}
    print("START per-actuator Dog analysis: 15 policies, 15 donors, 150,000 environment steps; CPU threads=1", flush=True)
    for seed in range(3):
        policies, donors, donor_meta = {}, {}, {}
        print(f"SEED {seed}: loading policies and collecting raw donor states", flush=True)
        for label in LABELS:
            path = Path(C.ckpt_path(str(ROOT / "dog_runs_final3m"), label, seed))
            agent, envs, recorder, norm_stats, prov = C.load_policy(str(path), th, P, gym, label, seed)
            try:
                checksum = sha_file(path)
                canonical = reference["provenance"][f"{seed}|{label}"]
                assert checksum[:12] == canonical["checkpoint_sha256_12"]
                names = actuator_names(envs)
                if "actuator_names" in result:
                    assert names == result["actuator_names"]
                result["actuator_names"] = names
                norm_wrapper = P._find_wrapper(envs.envs[0], "NormalizeObservation")
                count_before = float(norm_wrapper.obs_rms.count)
                base_meta = {"protocol": PROTOCOL, "training_seed": seed, "donor": label,
                             "checkpoint": str(path), "checkpoint_sha256": checksum,
                             "checkpoint_sha256_12": checksum[:12], "n_episodes": 10,
                             "max_steps": 1000, "episode_seeds": list(range(10)),
                             "obs_normalizer_mean_sha256": sha_array(norm_stats[0]),
                             "obs_normalizer_var_sha256": sha_array(norm_stats[1]),
                             "obs_rms_count": count_before,
                             "collector_script_sha256": result["metadata"]["collector_script_sha256"],
                             "state_semantics": "exactly one raw observation immediately before every action"}
                raw_path = cache_dir / f"raw_s{seed}_{label}.npz"
                if raw_path.exists():
                    with np.load(raw_path, allow_pickle=False) as saved:
                        old_meta = json.loads(str(saved["metadata_json"].item()))
                        for key, val in base_meta.items():
                            assert old_meta[key] == val, f"Incompatible cache {raw_path}: {key}"
                        raw = saved["raw_obs"]
                        assert sha_array(raw) == old_meta["raw_obs_sha256"]
                    print(f"  {label}: reuse verified cache {raw.shape}", flush=True)
                else:
                    print(f"  {label}: collecting 10 × 1000 pre-action states ...", flush=True)
                    t0 = time.monotonic()
                    raw = C.collect_raw(agent, envs, recorder, 10, 1000, 0, th)
                    assert raw.shape == (10000, 223) and np.all(np.isfinite(raw))
                    base_meta["raw_obs_sha256"] = sha_array(raw)
                    save_npz_atomic(raw_path, base_meta, raw_obs=raw)
                    print(f"  {label}: cached {raw.shape} in {time.monotonic()-t0:.1f}s", flush=True)
                assert float(norm_wrapper.obs_rms.count) == count_before
                assert np.array_equal(norm_wrapper.obs_rms.mean, norm_stats[0])
                assert np.array_equal(norm_wrapper.obs_rms.var, norm_stats[1])
                base_meta["raw_obs_sha256"] = sha_array(raw)
                base_meta["normalizer_frozen_verified"] = True
                prov.update(base_meta)
                result["provenance"][f"{seed}|{label}"] = prov
                policies[label] = (agent, norm_stats)
                donors[label] = raw
                donor_meta[label] = base_meta
            finally:
                envs.close()
        rng = np.random.RandomState(12345)
        pool_indices = {label: rng.choice(10000, 3000, replace=False) for label in LABELS}
        pool = np.concatenate([donors[label][pool_indices[label]] for label in LABELS])
        assert pool.shape == (15000, 223)
        pool_meta = {"protocol": PROTOCOL, "training_seed": seed,
                     "donor": "pooled", "donor_order": list(LABELS),
                     "pool_per_donor": 3000, "pool_rng_seed": 12345,
                     "n_states": 15000, "raw_pool_sha256": sha_array(pool),
                     "donor_checkpoint_sha256": {k: v["checkpoint_sha256"] for k, v in donor_meta.items()},
                     "collector_script_sha256": result["metadata"]["collector_script_sha256"]}
        save_npz_atomic(cache_dir / f"raw_s{seed}_pooled.npz", pool_meta, raw_obs=pool,
                        **{f"indices_{k}": v for k, v in pool_indices.items()})
        donors["pooled"] = pool
        pooled_evaluated = {}
        for donor, raw in donors.items():
            for label, (agent, norm_stats) in policies.items():
                mu = signed_means(agent, raw, norm_stats, th)
                log_std = agent.actor_logstd.detach().cpu().numpy().ravel().astype(np.float64)
                cell = stats_by_actuator(mu, log_std, C.U_STAR)
                key = f"{seed}|{donor}|{label}"
                reference_value = reference["cells"][key]["P10"]
                delta = cell["P10"] - reference_value
                audit = {"cell": key, "got_P10": cell["P10"], "reference_P10": reference_value,
                         "difference_pp": delta, "pass": abs(delta) <= args.reference_tolerance_pp}
                result["reference_audit"].append(audit)
                result["cells"][key] = cell
                if donor == "pooled":
                    pooled_evaluated[label] = (mu, log_std)
        seed_audits = [a for a in result["reference_audit"] if a["cell"].startswith(f"{seed}|")]
        max_error = max(abs(a["difference_pp"]) for a in seed_audits)
        print(f"SEED {seed}: 30 reference cells; max absolute P10 error {max_error:.12g} pp", flush=True)
        if not all(a["pass"] for a in seed_audits):
            save_json_atomic(out_dir / "reference_mismatch_diagnostic.json", result)
            raise RuntimeError("Canonical aggregate P10 reproduction failed; inspect mismatch diagnostic")
        for label, (mu, log_std) in pooled_evaluated.items():
            meta = dict(pool_meta)
            prov = result["provenance"][f"{seed}|{label}"]
            meta.update({"policy": label, "policy_checkpoint": prov["checkpoint"],
                         "checkpoint_sha256": prov["checkpoint_sha256"],
                         "checkpoint_sha256_12": prov["checkpoint_sha256_12"],
                         "obs_normalizer_mean_sha256": prov["obs_normalizer_mean_sha256"],
                         "obs_normalizer_var_sha256": prov["obs_normalizer_var_sha256"],
                         "obs_rms_count": prov["obs_rms_count"],
                         "normalizer_frozen_verified": True,
                         "mu_sha256": sha_array(mu), "log_std_sha256": sha_array(log_std),
                         "reference_max_abs_error_pp": max_error,
                         "reference_validation_passed": True, "actuator_names": result["actuator_names"],
                         "reset_and_action_noise_seeds": list(range(10))})
            save_npz_atomic(cache_dir / f"pooled_policy_{label}_s{seed}.npz", meta, mu=mu, log_std=log_std)
        print(f"CACHE READY seed={seed}: pooled_policy_executed_s{seed}.npz (and four other policies)", flush=True)
        save_json_atomic(out_dir / "per_actuator_partial.json", result)

    cells = result["cells"]
    pooled = np.asarray([[cells[f"{s}|pooled|{lab}"]["P10_per_dim"] for lab in LABELS] for s in range(3)])
    diff = pooled[:, 0] - pooled[:, 2]
    mean_diff = diff.mean(axis=0)
    result["summary"] = {
        "reference_cells_passed": sum(a["pass"] for a in result["reference_audit"]),
        "reference_cells_total": len(result["reference_audit"]),
        "reference_max_abs_difference_pp": max(abs(a["difference_pp"]) for a in result["reference_audit"]),
        "pooled_P10_seed_mean": {lab: float(pooled[:, i].mean()) for i, lab in enumerate(LABELS)},
        "pooled_P10_seed_sample_sd": {lab: float(pooled[:, i].mean(axis=1).std(ddof=1)) for i, lab in enumerate(LABELS)},
        "actuator_Hu_minus_Ha_positive_count_by_seed": (diff > 0).sum(axis=1).tolist(),
        "actuator_Hu_minus_Ha_positive_in_all_3_seeds": int((diff > 0).all(axis=0).sum()),
        "actuator_Hu_minus_Ha_seed_mean_positive_count": int((mean_diff > 0).sum()),
        "top5_actuator_share_of_total_net_Hu_minus_Ha": float(np.sort(mean_diff)[-5:].sum()/mean_diff.sum()),
        "top5_actuator_names_by_mean_reduction": [result["actuator_names"][i] for i in np.argsort(mean_diff)[-5:][::-1]],
        "elapsed_seconds": time.monotonic() - started,
    }
    with (out_dir / "per_actuator_all_donors.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["training_seed", "donor", "policy", "actuator_index", "actuator_name",
                  "n_states", "P10_percent", "P11_percent", "P01_percent", "mean_abs_mu", "log_std"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for key, cell in cells.items():
            seed, donor, label = key.split("|")
            for i, name in enumerate(result["actuator_names"]):
                writer.writerow(dict(zip(fields, [seed, donor, label, i, name, cell["n_states"],
                    cell["P10_per_dim"][i], cell["P11_per_dim"][i], cell["P01_per_dim"][i],
                    cell["abs_mu_mean_per_dim"][i], cell["log_std_per_dim"][i]])))
    make_plots(result, out_dir)
    save_json_atomic(out_dir / "per_actuator_results.json", result)
    print("DONE " + json.dumps(result["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
