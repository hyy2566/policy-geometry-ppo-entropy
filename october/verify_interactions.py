"""Recompute the occupancy contrasts and Dog-Stand dispersion and temporal summaries.

Run with Python 3.9+ from any directory. No simulation or optional dependency is needed.
All occupancies below are percentages, and contrasts are in percentage points.
"""
import csv
import hashlib
import json
from math import atanh, erfc, exp, isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "data" / "original"
SUMMARY = "data/interaction_by_seed.csv"
SEEDS = (0, 1, 2)
MODES = {"MyoLeg": ("latent", "none", "executed"),
         "Dog-Stand": ("latent", "none", "tanh2", "l2", "executed")}
FIELDS = ("P11_pct", "P10_pct", "P01_pct", "P00_pct", "I_pp")
LABELS = ("task", "condition", "training_seed", "evaluation_record")
THRESHOLD = atanh(1 - 2 * 0.05)


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def equal(left, right, name):
    require(isclose(left, right, rel_tol=1e-12, abs_tol=1e-10),
            f"{name}: recomputed {left!r}, saved {right!r}")


def record_path(task, condition, seed):
    if task == "Dog-Stand":
        return RECORDS / f"dogeval_{condition}_s{seed}.json"
    code = {"latent": "Hu", "none": "noent", "executed": "Ha"}[condition]
    suffix = ("", "_s1", "_s2")[seed]
    return RECORDS / f"tanh_eval_{code}_145M{suffix}.json"


def evaluate(task, condition, seed, checkpoint, hashes):
    path = record_path(task, condition, seed)
    name = path.relative_to(ROOT).as_posix()
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == hashes[name], f"Digest mismatch in {name}")
    data = json.loads(raw)
    meta = data["run_metadata"]
    require(meta["checkpoint_sha256_12"] == checkpoint[:12], f"Checkpoint mismatch in {name}")
    require(meta["n_episodes"] == 30 and meta["reset_seed_base"] == 0
            and meta["max_steps"] == 1000, f"Evaluation schedule in {name}")
    stoch = data["stochastic"]
    require(len(stoch["returns"]) == 30 and len(stoch["lengths"]) == 30,
            f"Missing episodes in {name}")
    ss = stoch["same_state"]
    if task == "MyoLeg":
        label = {"latent": "H(u)", "none": "none", "executed": "H(a)"}[condition]
        require(meta["condition"] == label and meta["checkpoint_steps"] == 145022976
                and meta["saturation_margin_abs"] == 0.05, f"MyoLeg protocol in {name}")
        equal(meta["latent_boundary_threshold"], THRESHOLD, name)
        logs = data["log_std"]["log_std_per_dim"]
        p11, p10 = ss["sat_expected_prob"], ss["sat_mean_action"]
        require(len(logs) == 80, f"Action dimension in {name}")
    else:
        bonus = condition if condition in ("latent", "executed") else "none"
        penalty = condition if condition in ("tanh2", "l2") else "none"
        require(meta["label"] == f"{condition}_s{seed}" and meta["train_seed"] == seed
                and meta["checkpoint_steps"] == 3000320 and meta["entropy_mode"] == bonus
                and meta["mean_penalty"] == penalty and meta["obs_norm_restored_and_frozen"]
                and meta["ent_coef"] == (0.0 if bonus == "none" else 0.001),
                f"Dog-Stand protocol in {name}")
        equal(meta["u_star"], THRESHOLD, name)
        logs = data["log_std"]["per_dim"]
        p11, p10 = ss["P11"], ss["P10"]
        require(len(logs) == 38, f"Action dimension in {name}")

    # P01 uses the average of per-dimension Gaussian tail probabilities.
    tail = 100 * mean(erfc(THRESHOLD / (sqrt(2) * exp(value))) for value in logs)
    p01 = ss["P01"] if task == "Dog-Stand" else tail
    equal(p01, tail, name)
    p00 = 0.0  # The center of the action interval lies outside both boundary bands.
    interaction = (p11 - p10) - (p01 - p00)
    if task == "Dog-Stand":
        equal(interaction, ss["interaction"], name)
    require(all(0 <= x <= 100 for x in (p11, p10, p01)), f"Invalid occupancy in {name}")
    values = dict(zip(FIELDS, (p11, p10, p01, p00, interaction)))
    return {"task": task, "condition": condition, "training_seed": seed,
            "evaluation_record": name, **values}, mean(logs)


def calculate(manifest):
    hashes = {x["path"]: x["packaged_sha256"] for x in manifest["files"]}
    records = {}
    for task, key in (("MyoLeg", "myoleg_interaction_checkpoint_hashes"),
                      ("Dog-Stand", "common_state_donor_checkpoint_hashes")):
        for row in manifest[key]:
            k = (task, row["condition"], row["training_seed"])
            require(k not in records, f"Duplicate checkpoint for {k}")
            records[k] = row["checkpoint_sha256"]
    result = []
    log_sigma = {}
    for task, conditions in MODES.items():
        for condition in conditions:
            for seed in SEEDS:
                k = (task, condition, seed)
                row, log_sigma[k] = evaluate(*k, records[k], hashes)
                result.append(row)
    require(len(records) == len(set(records.values())) == len(result) == 24,
            "Expected 24 unique final checkpoints")
    gap = mean(log_sigma["Dog-Stand", "executed", i] - log_sigma["Dog-Stand", "l2", i]
               for i in SEEDS)
    return result, gap


def dog_temporal():
    """Aggregate the Figure 6 seed values in the canonical Dog-Stand records."""
    result = {}
    for condition in ("latent", "none", "executed"):
        runs = [json.loads(record_path("Dog-Stand", condition, i).read_bytes()) for i in SEEDS]
        for run in runs:
            meta = run["run_metadata"]
            require(meta["env_id"] == "dm_control/dog-stand-v0", "Unexpected task for Figure 6")
            equal(meta["control_hz"], 1 / 0.015, "Dog-Stand frequency")
            for execution in ("stochastic", "deterministic"):
                require(run[execution]["lengths"] == [1000] * 30, "Incomplete Dog-Stand rollout")
        result[condition] = {}
        for execution, field in (("stochastic", "flip_rate_hz"),
                                 ("deterministic", "flip_rate_hz"),
                                 ("stochastic", "dwell_mean_steps"),
                                 ("deterministic", "total_variation")):
            values = [run[execution]["temporal_secondary"][field] for run in runs]
            require(all(isfinite(x) and x >= 0 for x in values), f"Invalid {field}")
            key = f"{execution}_{field}"
            result[condition][key] = {"by_seed": values, "mean": mean(values)}
    return result


def verify(manifest):
    rows, gap = calculate(manifest)
    table = ROOT / SUMMARY
    digest = next(x["packaged_sha256"] for x in manifest["files"] if x["path"] == SUMMARY)
    require(sha256(table) == digest, "Per-seed file failed the digest check")
    with table.open(encoding="utf-8", newline="") as stream:
        sheet = csv.DictReader(stream)
        require(sheet.fieldnames == list(LABELS + FIELDS), "Unexpected per-seed schema")
        saved = list(sheet)
    require(len(saved) == len(rows), "Unexpected number of rows")
    for row, record in zip(rows, saved):
        for key in LABELS:
            require(str(row[key]) == record[key], f"Per-seed label mismatch in {key}")
        for key in FIELDS:
            equal(row[key], float(record[key]), f"{row['evaluation_record']} {key}")

    by_key = {(row["task"], row["condition"], row["training_seed"]): row for row in rows}
    summary = {}
    for task, conditions in MODES.items():
        summary[task] = {}
        for condition in conditions:
            values = [by_key[task, condition, i]["I_pp"] for i in SEEDS]
            summary[task][condition] = {"I_by_seed_pp": values, "I_mean_pp": mean(values),
                                        "I_sample_sd_pp": stdev(values)}
        differences = []
        for seed in SEEDS:
            no_bonus = by_key[task, "none", seed]
            executed = by_key[task, "executed", seed]
            d11, d10, d01, d00, di = (no_bonus[k] - executed[k] for k in FIELDS)
            equal(d11, d10 + d01 - d00 + di, f"{task} seed {seed} decomposition")
            require(d11 > 0 and d10 > 0 and d01 < 0 and di < 0 and d00 == 0,
                    f"Unexpected paired direction for {task}, seed {seed}")
            differences.append((d11, d10, d01, di))
        summary[task]["no_bonus_minus_executed_pp"] = dict(
            zip(("P11", "P10", "P01", "I"), map(mean, zip(*differences))))
    require(isfinite(gap), "Nonfinite Dog-Stand dispersion gap")
    summary["Dog-Stand"]["executed_minus_l2_mean_log_sigma"] = gap
    summary["Dog-Stand"]["executed_over_l2_geometric_mean_sigma"] = exp(gap)
    summary["Figure6_Dog-Stand"] = dog_temporal()
    return summary


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    metadata = json.loads((ROOT / "manifest.json").read_bytes())
    print(json.dumps(verify(metadata), indent=2, allow_nan=False))
