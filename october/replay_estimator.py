#!/usr/bin/env python3
"""Frozen Dog H(a) entropy-gradient Monte Carlo audit; no environment or training.

The input caches must contain signed mu[N,D], state-independent log_std[D],
and metadata_json from dog_supplements. Four fixed B=64 minibatches per seed
match the entropy loss reduction used in the original PPO training. Repeated
estimates vary only antithetic Gaussian noise. These results do not measure
training sensitivity to K, task gradients, or gradients of network weights.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.special import roots_hermitenorm
import torch


PROTOCOL = "dog-frozen-antithetic-gradient-variance-v1"
ENT_COEF = 0.001
SELECTION_SEED = 20261009
DRAW_SEED = 6100901


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def array_sha256(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def quadrature(mu, log_std, order):
    """Expected unscaled derivatives (before -c/B loss reduction)."""
    z, weights = roots_hermitenorm(order)
    weights = weights / math.sqrt(2.0 * math.pi)
    sd = np.exp(log_std)[None, :]
    u = mu[None, :, :] + z[:, None, None] * sd[None, :, :]
    t = np.tanh(u)
    etanh = np.einsum("q,qbd->bd", weights, t)
    esech2 = np.einsum("q,qbd->bd", weights, 1.0 - t * t)
    etanh_sigma_eps = np.einsum(
        "q,qbd->bd", weights, t * z[:, None, None] * sd[None, :, :]
    )
    # d L / d mu for a single state's entropy, prior to batch averaging.
    gmu = 2.0 * ENT_COEF * etanh
    gls_stein = -ENT_COEF * (1.0 - 2.0 * sd * sd * esech2)
    gls_pathwise = -ENT_COEF * (1.0 - 2.0 * etanh_sigma_eps)
    return gmu, gls_stein, gls_pathwise


def reference(mu, log_std):
    levels = {}
    prior = None
    final = None
    # Always inspect 64, 128, 256; increase only if necessary.
    for order in [64, 128, 256, 512, 1024]:
        cur = quadrature(mu, log_std, order)
        entry = {
            "stein_vs_pathwise_logstd_max_abs": float(np.max(np.abs(cur[1] - cur[2])))
        }
        if prior is not None:
            entry["mu_max_abs_change"] = float(np.max(np.abs(cur[0] - prior[0])))
            entry["logstd_max_abs_change"] = float(np.max(np.abs(cur[1] - prior[1])))
        levels[str(order)] = entry
        if order >= 256 and prior is not None:
            if max(entry.values()) < 1e-10:
                final = cur
                break
        prior = cur
    if final is None:
        raise RuntimeError(f"Quadrature did not meet absolute 1e-10 convergence: {levels}")
    batch_size = len(mu)
    return {"output_mu": final[0] / batch_size,
            "shared_logstd": final[1].mean(axis=0)}, {
        "orders": levels, "selected_order": order,
        "tolerance": 1e-10,
        "tolerance_units": "single-state entropy-loss derivative before B reduction",
        "reference_mu_rms": float(np.sqrt(np.mean((final[0] / batch_size) ** 2))),
        "reference_logstd_rms": float(np.sqrt(np.mean(final[1].mean(axis=0) ** 2))),
    }


def mc_estimates(mu, log_std, k, repeats, rng):
    """Independent antithetic estimates with the original loss's reductions."""
    batch_size, dims = mu.shape
    sd = np.exp(log_std)[None, None, :]
    out_mu = np.empty((repeats, batch_size, dims), dtype=np.float64)
    out_ls = np.empty((repeats, dims), dtype=np.float64)
    for first in range(0, repeats, 16):
        n = min(16, repeats - first)
        eps_half = rng.standard_normal((n, k // 2, batch_size, dims))
        eps = np.concatenate((eps_half, -eps_half), axis=1)
        u = mu[None, None, :, :] + sd[None, :, :, :] * eps
        t = np.tanh(u)
        out_mu[first:first + n] = 2.0 * ENT_COEF * t.mean(axis=1) / batch_size
        out_ls[first:first + n] = -ENT_COEF * (
            1.0 - 2.0 * (t * sd[None, :, :, :] * eps).mean(axis=(1, 2))
        )
    return {"output_mu": out_mu, "shared_logstd": out_ls}


def metrics(estimates, truth):
    repeats = estimates.shape[0]
    error = estimates - truth[None, ...]
    bias = error.mean(axis=0)
    variance = estimates.var(axis=0, ddof=1)
    mc_se = np.sqrt(variance / repeats)
    mse = (error ** 2).mean(axis=0)
    ref_rms = float(np.sqrt(np.mean(truth ** 2)))
    summary = {
        "n_components": truth.size,
        "reference_rms": ref_rms,
        "bias_rms": float(np.sqrt(np.mean(bias ** 2))),
        "max_abs_bias": float(np.max(np.abs(bias))),
        "bias_mc_se_rms": float(np.sqrt(np.mean(mc_se ** 2))),
        "single_estimate_variance_mean": float(np.mean(variance)),
        "single_estimate_sd_rms": float(np.sqrt(np.mean(variance))),
        "single_estimate_rmse": float(np.sqrt(np.mean(mse))),
        "relative_rmse": float(np.sqrt(np.mean(mse)) / ref_rms) if ref_rms > 0 else None,
        "bias_rms_over_mc_se_rms": float(np.sqrt(np.mean(bias ** 2) / np.mean(mc_se ** 2)))
            if np.mean(mc_se ** 2) > 0 else None,
    }
    return summary, {"reference": truth, "estimate_mean": estimates.mean(axis=0),
                     "bias": bias, "mc_se": mc_se, "variance": variance, "mse": mse}


def self_check():
    """Check the explicit estimators against autograd, not another approximation."""
    torch.set_num_threads(1)
    torch.manual_seed(SELECTION_SEED)
    gen = np.random.default_rng(SELECTION_SEED)
    checks = []
    for k in (2, 4, 8):
        mu_np = gen.normal(0.4, 1.1, (5, 3))
        ls_np = np.array([-1.2, -0.2, 0.4], dtype=np.float64)
        eps_half = gen.standard_normal((k // 2, 5, 3))
        eps_np = np.concatenate((eps_half, -eps_half), axis=0)
        mu = torch.tensor(mu_np, dtype=torch.float64, requires_grad=True)
        ls = torch.tensor(ls_np, dtype=torch.float64, requires_grad=True)
        eps = torch.from_numpy(eps_np)
        u = mu[None] + ls.exp()[None, None] * eps
        jac = math.log(4.0) - 2.0 * u - 2.0 * torch.nn.functional.softplus(-2.0 * u)
        h_u = (ls + 0.5 * math.log(2.0 * math.pi * math.e)).sum()
        entropy = h_u + jac.mean(dim=0).sum(dim=-1)
        loss = -ENT_COEF * entropy.mean()
        actual_mu, actual_ls = torch.autograd.grad(loss, (mu, ls))
        tn = np.tanh(mu_np[None] + np.exp(ls_np)[None, None] * eps_np)
        expected_mu = 2.0 * ENT_COEF * tn.mean(axis=0) / len(mu_np)
        expected_ls = -ENT_COEF * (1.0 - 2.0 * (tn * np.exp(ls_np)[None, None] * eps_np).mean(axis=(0, 1)))
        mu_error = float(np.max(np.abs(actual_mu.numpy() - expected_mu)))
        ls_error = float(np.max(np.abs(actual_ls.numpy() - expected_ls)))
        assert mu_error < 1e-14 and ls_error < 1e-14
        checks.append({"k": k, "mu_max_abs_error": mu_error, "logstd_max_abs_error": ls_error})
    zero = mc_estimates(np.zeros((8, 3)), np.array([-1.0, 0.0, 0.5]), 4, 8,
                        np.random.default_rng(23))["output_mu"]
    assert np.max(np.abs(zero)) < 1e-15
    ref, convergence = reference(mu_np, ls_np)
    # Validate metric identity and declared reduction.
    samples = mc_estimates(mu_np, ls_np, 4, 17, np.random.default_rng(12))
    for key in samples:
        summary, component = metrics(samples[key], ref[key])
        np.testing.assert_allclose(component["mse"], component["bias"] ** 2 +
                                   component["variance"] * 16 / 17, atol=1e-20, rtol=1e-12)
    return {"autograd_comparisons": checks,
            "zero_mean_antithetic_mu_max_abs": float(np.max(np.abs(zero))),
            "quadrature_sanity": convergence, "mse_bias_variance_identity": "passed"}


def save_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plot(rows, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.65), constrained_layout=True)
    colors = ["#0f766e", "#b45309", "#6366f1"]
    for ax, kind, title in zip(axes, ["output_mu", "shared_logstd"],
                              ["Mean outputs", "Shared log standard deviations"]):
        for seed, color in zip(sorted({r['training_seed'] for r in rows}), colors):
            selected = [r for r in rows if r['training_seed'] == seed and r['gradient'] == kind]
            selected.sort(key=lambda r: r['k'])
            ax.plot([r['k'] for r in selected], [r['relative_rmse'] for r in selected],
                    "o-", color=color, lw=1.7, label=f"Training seed {seed}")
        ax.set_title(title)
        ax.set_xlabel("Antithetic samples K")
        ax.set_xticks([2, 4, 8])
        ax.set_ylabel("Single-estimate RMSE / reference RMS")
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Frozen Dog-Stand H(a) checkpoints: four fixed batches of 64 states", fontsize=11)
    fig.savefig(out_dir / "estimator_relative_rmse.png", dpi=220)
    fig.savefig(out_dir / "estimator_relative_rmse.pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    p.add_argument("--cache-root", type=Path, default=root / "data" / "rebuttal" / "shared_cache" / "dog_common_state")
    p.add_argument("--out-dir", type=Path, default=root / "replayed_results" / "estimator")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--states", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--repeats", type=int, default=256)
    p.add_argument("--self-check-only", action="store_true")
    args = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(1)
    if args.states % args.batch_size or any(k < 2 or k % 2 for k in args.ks):
        raise ValueError("States must be divisible by B; K must be positive and even.")
    checks = self_check()
    if args.self_check_only:
        print(json.dumps(checks, indent=2))
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    result = {"protocol": PROTOCOL,
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "method": {
                  "ent_coef": ENT_COEF, "batch_size": args.batch_size,
                  "states_per_training_seed": args.states,
                  "fixed_batches_per_training_seed": args.states // args.batch_size,
                  "independent_mc_repetitions_per_batch_per_k": args.repeats,
                  "ks": args.ks, "training_seeds": args.seeds,
                  "selection_seed": SELECTION_SEED, "draw_seed": DRAW_SEED,
                  "sampling": "independent standard Gaussian epsilon and its negative; K/2 pairs",
                  "loss": "-c * mean_state(sum_action(H_gaussian + mean_K(log_sech_squared(u))))",
                  "output_mu": "gradient wrt each signed mean output: (2c/B) mean_K tanh(u)",
                  "shared_logstd": "gradient wrt one shared logstd per action: -c*(1-2 mean_state,K(tanh(u)*sigma*epsilon))",
                  "reference": "Gauss-Hermite quadrature over standard normal; 64/128/256 minimum; Stein and pathwise agreement checked",
                  "state_distribution": "fixed equal mixture of five policy donor-state buffers; recorded in cache metadata",
                  "aggregation": "four fixed minibatches pooled over gradient components; three training seeds kept separate",
                  "limitation": "Frozen entropy-gradient noise only; no optimizer steps, no training-K sensitivity conclusion, no network-weight gradient claim",
              },
              "runtime": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                          "torch": torch.__version__, "platform": platform.platform(),
                          "torch_num_threads": torch.get_num_threads(), "dtype": "float64",
                          "script_sha256": sha256(__file__),
                          "canonical_trainer_sha256": sha256(root / "code_snapshots" / "ppo_dog_entropy_space.py")},
              "self_checks": checks, "seeds": {}, "cached_replay_note": "Numeric estimator unchanged. Cache archive hashes verified; omitted checkpoint weights not loaded or independently reverified."}
    batch_rows, seed_rows, dimension_rows = [], [], []
    for seed in args.seeds:
        path = args.cache_root / f"pooled_policy_executed_s{seed}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Cache must be ready before audit: {path}")
        with np.load(path, allow_pickle=False) as cache:
            all_mu = np.asarray(cache["mu"], dtype=np.float64)
            ls = np.asarray(cache["log_std"], dtype=np.float64).reshape(-1)
            metadata = json.loads(str(cache["metadata_json"].item()))
        if all_mu.ndim != 2 or all_mu.shape[1] != len(ls) or not np.isfinite(all_mu).all() or not np.isfinite(ls).all():
            raise ValueError(f"Invalid cache shapes/numbers: {path}")
        if (metadata.get("policy") != "executed" or metadata.get("training_seed") != seed
                or not metadata.get("normalizer_frozen_verified")
                or not metadata.get("reference_validation_passed")):
            raise ValueError(f"Cache policy/protocol validation failed: {path}")
        # Weights are intentionally omitted. Validate the cache archive against the
        # package manifest, not against a nonexistent local checkpoint file.
        package_manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        relative_cache = path.resolve().relative_to(root).as_posix()
        expected_cache = next(item for item in package_manifest["files"] if item["path"] == relative_cache)
        if sha256(path) != expected_cache["packaged_sha256"]:
            raise ValueError(f"Packaged cache checksum mismatch: {path}")
        select_rng = np.random.default_rng(np.random.SeedSequence([SELECTION_SEED, seed]))
        indices = select_rng.choice(len(all_mu), size=args.states, replace=False)
        selected_mu = all_mu[indices]
        seed_result = {"cache": str(path.resolve()), "cache_sha256": sha256(path),
                       "cache_metadata": metadata, "selected_state_indices": indices.tolist(),
                       "selected_mu_sha256": array_sha256(selected_mu),
                       "log_std_sha256": array_sha256(ls),
                       "selected_mu_abs_mean": float(np.abs(selected_mu).mean()),
                       "fraction_exact_zero_mu": float(np.mean(selected_mu == 0)),
                       "fraction_negative_mu": float(np.mean(selected_mu < 0)),
                       "log_std_mean": float(ls.mean()), "batches": []}
        storage = {k: {name: [] for name in ("output_mu", "shared_logstd")} for k in args.ks}
        for batch_index, first in enumerate(range(0, args.states, args.batch_size)):
            mu = selected_mu[first:first + args.batch_size]
            ref, convergence = reference(mu, ls)
            record = {"batch_index": batch_index, "quadrature": convergence, "ks": {}}
            for k in args.ks:
                rng = np.random.default_rng(np.random.SeedSequence([DRAW_SEED, seed, batch_index, k]))
                estimated = mc_estimates(mu, ls, k, args.repeats, rng)
                record["ks"][str(k)] = {}
                payload = {}
                for kind in ("output_mu", "shared_logstd"):
                    summary, components = metrics(estimated[kind], ref[kind])
                    record["ks"][str(k)][kind] = summary
                    batch_rows.append({"training_seed": seed, "batch_index": batch_index, "k": k,
                                       "gradient": kind, **summary})
                    storage[k][kind].append(components)
                    for key, array in components.items():
                        payload[f"{kind}_{key}"] = array
                    for dim in range(len(ls)):
                        c = {key: value[..., dim] for key, value in components.items()}
                        dimension_rows.append({"training_seed": seed, "batch_index": batch_index,
                                               "k": k, "gradient": kind, "action_dim": dim,
                                               "actuator_name": metadata.get("actuator_names", list(range(len(ls))))[dim],
                                               "reference_rms": float(np.sqrt(np.mean(c['reference'] ** 2))),
                                               "bias_rms": float(np.sqrt(np.mean(c['bias'] ** 2))),
                                               "bias_mc_se_rms": float(np.sqrt(np.mean(c['mc_se'] ** 2))),
                                               "single_estimate_variance_mean": float(np.mean(c['variance'])),
                                               "single_estimate_rmse": float(np.sqrt(np.mean(c['mse'])))})
                np.savez_compressed(args.out_dir / f"components_seed{seed}_batch{batch_index}_K{k}.npz", **payload)
            seed_result["batches"].append(record)
        seed_result["aggregate"] = {}
        for k in args.ks:
            seed_result["aggregate"][str(k)] = {}
            for kind in ("output_mu", "shared_logstd"):
                components = {key: np.concatenate([part[key].reshape(-1) for part in storage[k][kind]])
                              for key in storage[k][kind][0]}
                v = components
                ref_rms = float(np.sqrt(np.mean(v['reference'] ** 2)))
                summary = {"n_components": v['reference'].size,
                           "reference_rms": ref_rms,
                           "bias_rms": float(np.sqrt(np.mean(v['bias'] ** 2))),
                           "max_abs_bias": float(np.max(np.abs(v['bias']))),
                           "bias_mc_se_rms": float(np.sqrt(np.mean(v['mc_se'] ** 2))),
                           "single_estimate_variance_mean": float(np.mean(v['variance'])),
                           "single_estimate_sd_rms": float(np.sqrt(np.mean(v['variance']))),
                           "single_estimate_rmse": float(np.sqrt(np.mean(v['mse']))),
                           "relative_rmse": float(np.sqrt(np.mean(v['mse'])) / ref_rms),
                           "bias_rms_over_mc_se_rms": float(np.sqrt(np.mean(v['bias'] ** 2) / np.mean(v['mc_se'] ** 2)))}
                seed_result["aggregate"][str(k)][kind] = summary
                seed_rows.append({"training_seed": seed, "k": k, "gradient": kind, **summary})
        result["seeds"][str(seed)] = seed_result
        print(f"Completed training seed {seed}: {args.states} states, {len(seed_result['batches'])} batches", flush=True)
    result["runtime"]["elapsed_seconds"] = time.perf_counter() - started
    result["artifact_files"] = {"batch_csv": "batch_summary.csv", "seed_csv": "seed_summary.csv",
                                "dimension_csv": "dimension_summary.csv", "plot_png": "estimator_relative_rmse.png",
                                "plot_pdf": "estimator_relative_rmse.pdf"}
    save_csv(args.out_dir / "batch_summary.csv", batch_rows)
    save_csv(args.out_dir / "seed_summary.csv", seed_rows)
    save_csv(args.out_dir / "dimension_summary.csv", dimension_rows)
    make_plot(seed_rows, args.out_dir)
    (args.out_dir / "estimator_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.out_dir.resolve()), "elapsed_seconds": result['runtime']['elapsed_seconds'],
                      "seed_summaries": seed_rows}, indent=2))


if __name__ == "__main__":
    main()
