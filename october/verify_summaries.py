"""Verify the anonymous result archive offline. Requires Python 3 and NumPy only.

No simulator, checkpoint, network connection, training, or file writes are used.
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def near(a, b, label, atol=1e-10):
    if not np.allclose(a, b, rtol=1e-11, atol=atol, equal_nan=False):
        raise AssertionError(f"{label}: {a!r} != {b!r}")


def verify_hashes():
    manifest = read("manifest.json")
    for item in manifest["files"]:
        path = ROOT / item["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item["packaged_sha256"]:
            raise AssertionError(f"Package checksum mismatch: {item['path']}")
    return manifest


def coefficient_check(manifest):
    summary = read("data/rebuttal/results/sweep_summary.json")
    assert summary["status"] == "complete" and len(summary["runs"]) == 21
    groups = {}
    for item in manifest["coefficient_evaluations"]:
        data = read(item["path"])
        md = data["run_metadata"]
        assert md["checkpoint_steps"] == 3000320
        assert md["n_episodes"] == 30 and md["reset_seed_base"] == 0
        assert md["max_steps"] == 1000
        assert md["obs_norm_restored_and_frozen"] and not md["reward_normalisation_applied"]
        st, dt, ss = data["stochastic"], data["deterministic"], data["stochastic"]["same_state"]
        near(np.mean(st["returns"]), st["R_mean"], "episode stochastic mean")
        near(np.mean(dt["returns"]), dt["R_mean"], "episode deterministic mean")
        vals = {"log_std_mean": data["log_std"]["mean"], "P10": ss["P10"],
                "P11": ss["P11"], "P01": ss["P01"], "R_stoch": st["R_mean"],
                "R_det": dt["R_mean"], "mean_abs_mu": st["mean_abs_mu"]}
        key = item["group"]
        groups.setdefault(key, {})[md["train_seed"]] = vals
        record = next(r for r in summary["runs"] if r["group"] == key and r["seed"] == md["train_seed"])
        for metric, value in vals.items():
            near(value, record["metrics"][metric], f"run {key} {metric}")
    assert len(groups) == 7
    for group in summary["groups"]:
        records = groups[group["group"]]
        assert sorted(records) == [0, 1, 2]
        for metric, saved in group["metrics"].items():
            values = [records[s][metric] for s in range(3)]
            near(np.mean(values), saved["mean"], f"group mean {group['group']} {metric}")
            near(np.std(values, ddof=1), saved["sample_sd"], f"group SD {group['group']} {metric}")
    for comparison in summary["paired_differences"]:
        for record in comparison["per_seed"]:
            seed = record["seed"]
            for metric, saved in record["metrics"].items():
                got = groups[comparison["left_group"]][seed][metric] - groups[comparison["right_group"]][seed][metric]
                near(got, saved, "paired-seed difference")
    for coefficient in (0.0003, 0.001, 0.003):
        for seed in range(3):
            for metric in ("P10", "P11"):
                assert groups[f"latent_c{coefficient:g}"][seed][metric] > groups["none_c0"][seed][metric] > groups[f"executed_c{coefficient:g}"][seed][metric]
    return {"canonical_evaluations": 21, "groups_recomputed": 7,
            "metrics_per_group": 7, "paired_comparisons": len(summary["paired_differences"]),
            "geometry_ordering_coefficient_seed_cases": 9}


def estimator_check():
    audit = read("data/rebuttal/results/estimator/estimator_audit.json")
    with (ROOT / "data/rebuttal/results/estimator/seed_summary.csv").open(newline="", encoding="utf-8") as f:
        seed_rows = list(csv.DictReader(f))
    with (ROOT / "data/rebuttal/results/estimator/batch_summary.csv").open(newline="", encoding="utf-8") as f:
        batch_rows = list(csv.DictReader(f))
    assert len(seed_rows) == 18 and len(batch_rows) == 72
    table = {}
    for k in (2, 4, 8):
        table[str(k)] = {}
        for gradient in ("output_mu", "shared_logstd"):
            values = []
            for seed in range(3):
                rows = [r for r in batch_rows if int(r["training_seed"]) == seed and int(r["k"]) == k and r["gradient"] == gradient]
                assert len(rows) == 4
                ref2 = np.mean([float(r["reference_rms"]) ** 2 for r in rows])
                mse = np.mean([float(r["single_estimate_rmse"]) ** 2 for r in rows])
                ratio = float(np.sqrt(mse / ref2))
                saved = audit["seeds"][str(seed)]["aggregate"][str(k)][gradient]
                near(ratio, saved["relative_rmse"], "batch-to-seed rRMSE")
                for field in ("single_estimate_variance_mean", "n_components"):
                    got = np.mean([float(r[field]) for r in rows]) if field != "n_components" else sum(int(r[field]) for r in rows)
                    near(got, saved[field], "batch aggregation")
                csv_row = next(r for r in seed_rows if int(r["training_seed"]) == seed and int(r["k"]) == k and r["gradient"] == gradient)
                near(ratio, float(csv_row["relative_rmse"]), "seed CSV rRMSE")
                values.append(ratio * 100)
            table[str(k)][gradient] = {"mean_percent": float(np.mean(values)), "sample_sd_percent": float(np.std(values, ddof=1))}
    printed = {2: ((11.78, .98), (6.40, .91)), 4: ((8.33, .70), (4.51, .64)), 8: ((5.90, .49), (3.18, .45))}
    for k, pairs in printed.items():
        for gradient, expected in zip(("output_mu", "shared_logstd"), pairs):
            got = table[str(k)][gradient]
            assert round(got["mean_percent"], 2) == expected[0]
            assert round(got["sample_sd_percent"], 2) == expected[1]
    # The supplied signed outputs, rather than synthetic zero means, were used.
    for seed in range(3):
        file = ROOT / f"data/rebuttal/shared_cache/dog_common_state/pooled_policy_executed_s{seed}.npz"
        with np.load(file, allow_pickle=False) as cache:
            assert cache["mu"].shape == (15000, 38) and cache["log_std"].shape == (38,)
            metadata = json.loads(str(cache["metadata_json"].item()))
            assert metadata["training_seed"] == seed and metadata["policy"] == "executed"
            assert metadata["normalizer_frozen_verified"] and metadata["reference_validation_passed"]
            ids = audit["seeds"][str(seed)]["selected_state_indices"]
            selected = np.asarray(cache["mu"][ids], dtype=np.float64)
            near(np.abs(selected).mean(), audit["seeds"][str(seed)]["selected_mu_abs_mean"], "cache state selection")
    return table


def actuator_check():
    result = read("data/rebuttal/results/per_actuator/per_actuator_results.json")
    original = read("data/original/common_state_dog.json")
    assert len(result["actuator_names"]) == 38 and len(result["cells"]) == 90
    with (ROOT / "data/rebuttal/results/per_actuator/per_actuator_all_donors.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 90 * 38
    for row in rows:
        key = f"{row['training_seed']}|{row['donor']}|{row['policy']}"
        dim = int(row["actuator_index"])
        near(float(row["P10_percent"]), result["cells"][key]["P10_per_dim"][dim], "CSV/JSON per-actuator")
    for key, cell in result["cells"].items():
        near(np.mean(cell["P10_per_dim"]), cell["P10"], "per-actuator aggregate")
        near(cell["P10"], original["cells"][key]["P10"], "original 90-cell audit")
    difference, order_counts = [], []
    for seed in range(3):
        u = np.asarray(result["cells"][f"{seed}|pooled|latent"]["P10_per_dim"])
        a = np.asarray(result["cells"][f"{seed}|pooled|executed"]["P10_per_dim"])
        n = np.asarray(result["cells"][f"{seed}|pooled|none"]["P10_per_dim"])
        difference.append(u - a)
        order_counts.append(int(np.sum((u > n) & (n > a))))
        assert np.all(u > a)
    assert order_counts == [28, 30, 30]
    means = np.mean(difference, axis=0)
    share = float(np.sort(means)[-5:].sum() / means.sum())
    near(share, result["summary"]["top5_actuator_share_of_total_net_Hu_minus_Ha"], "top-five actuator share")
    return {"actuators": 38, "positive_Hu_minus_Ha_by_seed": [38, 38, 38],
            "full_three_condition_order_by_seed": order_counts,
            "top5_net_reduction_percent": share * 100, "original_cells_reproduced": 90}


def original_display_checks():
    data = read("data/original/verify_table1_CANONICAL_FINAL.json")
    sample = lambda cond, key: [r[key] for r in data[cond]["per_seed"]]
    out = {
        "Table1_motor_R_sample_sd": float(np.std(sample("motor", "R_stoch_mean"), ddof=1)),
        "Table1_filter_R_mean": float(np.mean(sample("filter", "R_stoch_mean"))),
        "Table1_beta_R_sample_sd": float(np.std(sample("beta", "R_stoch_mean"), ddof=1)),
    }
    for condition in ("noent", "Ha"):
        ds = [read("data/original/tanh_eval_%s_145M%s.json" % (condition, suffix)) for suffix in ("", "_s1", "_s2")]
        values = [d["stochastic"]["mean_abs_mu"] for d in ds]
        out[f"Table2_{condition}_mean_abs_mu_mean"] = float(np.mean(values))
        out[f"Table2_{condition}_mean_abs_mu_sample_sd"] = float(np.std(values, ddof=1))
    ha = read("data/original/tanh_eval_Ha_145M.json")["stochastic"]["same_state"]
    out["Table2_Ha_seed0_analytic_realized_difference_pp"] = abs(ha["sat_realized_sample"] - ha["sat_expected_prob"])
    ts = [read(f"data/original/dogeval_tanh2_s{s}.json")["stochastic"]["mean_abs_mu"] for s in range(3)]
    out["Table3_tanh2_mean_abs_mu_sample_sd"] = float(np.std(ts, ddof=1))
    gs = [json.loads(p.read_text())["g_logsigma_net"] for p in (ROOT / "data/original").glob("mugrad_Hu145_s*.json")]
    assert len(gs) == 10
    out["MyoLeg_Hu_net_t95_lower"] = float(np.mean(gs) - 2.2621571628540993 * np.std(gs, ddof=1) / np.sqrt(10))
    dog = [read(f"data/original/doggrad_executed_s{s}.json")["g_mu_ent_dot"]["mean"] for s in range(3)]
    out["Dog_Ha_entropy_mu_dot_seed_range"] = [min(dog), max(dog)]
    return out


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable the archive checks")
    from verify_interactions import verify as verify_interactions

    manifest = verify_hashes()
    result = {"status": "passed", "packaged_file_hashes_verified": len(manifest["files"]),
              "interactions": verify_interactions(manifest),
              "coefficient": coefficient_check(manifest), "estimator_Table5": estimator_check(),
              "per_actuator_Figure7": actuator_check(), "original_display_checks": original_display_checks(),
              "scope": "Offline aggregate and cache validation; no checkpoint or simulator execution."}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
