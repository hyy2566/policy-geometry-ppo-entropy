"""Recompute the camera-ready results in Tables 1–8 and 11 (standard library only).

Run python verify_tables.py in the repository root. Each expected row lists
the printed numbers in column order, omitting the row label and settings.
Tables 1–5 and 11 alternate means and sample SDs across three training seeds.
Tables 6 and 7 list seed means. Table 8 reports means and 95% t intervals
over ten frozen buffers, in units of 1e-3. Tables 9 and 10 describe settings.
"""

import csv
import json
import re
from math import atanh, erfc, exp, sqrt
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "original"
OCTOBER = ROOT / "october"
SEEDS = (0, 1, 2)
EXPECTED = {
    1: {
        "motor": "12637 942 9.49 0.10 -1.594 0.030",
        "override": "13437 730 87.38 0.29 0.832 0.037",
        "filter": "12388 435 89.07 0.16 0.798 0.029",
        "symtau": "12072 250 88.73 0.45 0.852 0.018",
        "beta": "13698 295 15.28 0.30 -1.938 0.008",
    },
    2: {
        "Hu": "0.883 0.050 13829 635 71.42 1.29 60.72 2.23 51.802 1.478 2.142 0.148 899 163 50.09 1.72",
        "noent": "-0.692 0.011 16011 55 29.76 2.54 25.67 2.62 1.535 0.266 1.034 0.070 9154 2480 24.77 1.71",
        "Ha": "-0.575 0.007 15539 37 18.83 0.28 11.62 0.56 2.433 0.101 0.716 0.001 5001 781 10.35 1.01",
    },
    3: {
        "latent": "-0.164 0.113 470.5 47.2 496.3 59.3 45.57 1.71 36.99 1.46 17.737 2.127 1.302 0.043",
        "none": "-1.313 0.071 464.1 73.5 470.2 82.5 23.64 1.47 22.25 1.26 0.046 0.055 0.964 0.028",
        "tanh2": "-1.459 0.048 483.9 48.2 455.4 52.1 0.20 0.15 0.09 0.10 0.053 0.037 0.208 0.006",
        "l2": "-1.518 0.040 465.1 39.4 473.8 32.3 2.49 0.23 1.60 0.25 0.006 0.005 0.475 0.015",
        "executed": "-0.918 0.086 594.4 34.0 643.2 58.4 5.26 1.46 1.91 0.66 0.295 0.124 0.489 0.030",
    },
    4: {
        "none_c0": "-1.313 0.071 22.25 1.26 23.64 1.47 464.1 73.5",
        "latent_c0.0003": "-0.941 0.159 26.92 3.48 29.72 3.66 460.2 63.9",
        "executed_c0.0003": "-1.190 0.087 10.80 0.93 13.24 1.17 498.9 64.8",
        "latent_c0.001": "-0.164 0.113 36.99 1.46 45.57 1.71 470.5 47.2",
        "executed_c0.001": "-0.918 0.086 1.91 0.66 5.26 1.46 594.4 34.0",
        "latent_c0.003": "1.558 0.049 59.11 1.78 83.11 0.16 309.5 39.9",
        "executed_c0.003": "-0.648 0.010 0.08 0.03 3.20 0.23 545.8 17.5",
    },
    5: {2: "11.78 0.98 6.40 0.91", 4: "8.33 0.70 4.51 0.64", 8: "5.90 0.49 3.18 0.45"},
    6: {
        "dog 0.01": "24.47 15.83 6.63 5.88 0.28 0.05",
        "dog 0.025": "35.34 26.31 14.18 13.02 1.63 0.44",
        "dog 0.05": "45.57 36.99 23.64 22.25 5.26 1.91",
        "dog 0.1": "57.77 50.46 37.58 36.10 14.69 7.44",
        "myoleg 0.01": "56.40 40.46 10.30 7.69 2.77 0.82",
        "myoleg 0.025": "64.70 51.62 19.51 15.81 9.28 4.75",
        "myoleg 0.05": "71.42 60.72 29.76 25.67 18.83 11.62",
        "myoleg 0.1": "78.61 70.54 43.55 39.42 33.50 23.19",
    },
    7: {
        "latent": "37.05 28.31 4.56 0.59 5.30",
        "none": "38.00 22.26 5.15 0.96 4.23",
        "executed": "42.06 28.62 1.88 0.57 4.52",
        "tanh2": "42.46 27.31 5.29 0.09 5.13",
        "l2": "38.89 28.52 5.38 0.59 1.60",
        "pooled": "39.69 26.99 4.47 0.56 4.13",
    },
    8: {
        "noent": "0 1.015 1.015 0.363 1.668 0.363 1.668",
        "Hu": "-1.000 0.610 -0.390 0.052 1.168 -0.948 0.168",
        "Ha": "-0.552 0.604 0.052 -0.553 -0.552 -0.175 1.383 -0.727 0.831",
    },
    11: {
        "none_c0": "0.046 0.055 470.2 82.5 0.964 0.028",
        "latent_c0.0003": "0.757 0.147 466.5 61.6 1.066 0.084",
        "executed_c0.0003": "0.053 0.035 526.1 36.8 0.731 0.018",
        "latent_c0.001": "17.737 2.127 496.3 59.3 1.302 0.043",
        "executed_c0.001": "0.295 0.124 643.2 58.4 0.489 0.030",
        "latent_c0.003": "76.499 0.796 387.4 29.8 2.198 0.087",
        "executed_c0.003": "1.238 0.106 555.1 12.4 0.308 0.004",
    },
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(rows):
    """One row per independently trained policy, one column per metric."""
    if len(rows) != 3 or len({len(row) for row in rows}) != 1:
        raise ValueError("Expected three complete training runs")
    return [v for col in zip(*rows) for v in (mean(col), stdev(col))]


def myoleg_tanh(record):
    st, det = record["stochastic"], record["deterministic"]
    ss = st["same_state"]
    logs = record["log_std"]["log_std_per_dim"]
    # Two-sided Gaussian tail after centering the latent mean.
    p01 = 100 * mean(erfc(atanh(0.9) / (sqrt(2) * exp(x))) for x in logs)
    return (record["log_std"]["log_std_mean"], mean(st["returns"]), ss["sat_expected_prob"],
            ss["sat_mean_action"], p01, st["mean_abs_mu"], mean(det["returns"]), det["sat_closed_loop"])


def dog(record, seed):
    md = record["run_metadata"]
    st, det = record["stochastic"], record["deterministic"]
    if md["train_seed"] != seed or md["checkpoint_steps"] != 3000320:
        raise ValueError("Unexpected Dog-Stand checkpoint")
    if len(st["returns"]) != 30 or len(det["returns"]) != 30:
        raise ValueError("Incomplete Dog-Stand evaluation")
    ss = st["same_state"]
    return dict(logstd=mean(record["log_std"]["per_dim"]), stochastic=mean(st["returns"]),
                deterministic=mean(det["returns"]), P11=ss["P11"], P10=ss["P10"],
                P01=ss["P01"], abs_mu=st["mean_abs_mu"])


def relative_rmse(batches, seed, k, gradient):
    # Pool squared errors and squared reference RMS before taking the ratio.
    selected = [row for row in batches if int(row["training_seed"]) == seed
                and int(row["k"]) == k and row["gradient"] == gradient]
    if sorted(int(row["batch_index"]) for row in selected) != [0, 1, 2, 3]:
        raise ValueError("Expected four distinct minibatches")
    error = sum(float(row["single_estimate_rmse"]) ** 2 for row in selected)
    reference = sum(float(row["reference_rms"]) ** 2 for row in selected)
    return 100 * sqrt(error / reference)


def gradients(mode):
    records = [read(p) for p in sorted(ORIGINAL.glob(f"mugrad_{mode}145_s*.json"))]
    if len(records) != 10 or len({r["run_metadata"]["buffer_sha256_12"] for r in records}) != 10:
        raise ValueError(f"Expected ten distinct {mode} buffers")
    centers, intervals = [], []
    for key in ("g_ls_ent", "g_ls_surr", "g_logsigma_net"):
        xs = [1000 * (r[key] if key == "g_logsigma_net" else r[key]["mean"]) for r in records]
        mu = mean(xs)
        centers.append(mu)
        if key == "g_ls_ent" and mode != "Ha":
            if stdev(xs) != 0 or (mode == "noent" and mu != 0):
                raise ValueError(f"Expected constant entropy gradient for {mode}")
            continue
        halfwidth = 2.2621571628540993 * stdev(xs) / sqrt(10)  # t(0.975, df=9)
        intervals.extend([mu - halfwidth, mu + halfwidth])
    return centers + intervals


def results():
    tables = {i: {} for i in EXPECTED}
    canonical = read(ORIGINAL / "verify_table1_CANONICAL_FINAL.json")
    beta = read(ORIGINAL / "verify_table1_beta_FIXED2.json")["beta"]["per_seed"]
    for mode in EXPECTED[1]:
        runs = canonical[mode]["per_seed"]
        dispersion = beta if mode == "beta" else runs
        if any([r["seed"] for r in rows] != list(SEEDS) for rows in (runs, dispersion)):
            raise ValueError(f"Unexpected seed order for {mode}")
        tables[1][mode] = summarize([(r["R_stoch_mean"], r["sat_stoch"], d["log_sigma_mean"])
                                     for r, d in zip(runs, dispersion)])
    for mode in EXPECTED[2]:
        tables[2][mode] = summarize([myoleg_tanh(read(ORIGINAL / f"tanh_eval_{mode}_145M{s}.json"))
                                     for s in ("", "_s1", "_s2")])
        tables[8][mode] = gradients(mode)
    for mode in EXPECTED[3]:
        rows = [dog(read(ORIGINAL / f"dogeval_{mode}_s{s}.json"), s) for s in SEEDS]
        tables[3][mode] = summarize([tuple(row.values()) for row in rows])

    groups = {name: {} for name in EXPECTED[4]}
    for item in read(OCTOBER / "manifest.json")["coefficient_evaluations"]:
        record = read(OCTOBER / item["path"])
        md = record["run_metadata"]
        group, seed = item["group"], item["training_seed"]
        if group != f"{md['entropy_mode']}_c{md['ent_coef']:g}" or seed in groups[group]:
            raise ValueError(f"Mislabeled or duplicate record for {group} seed {seed}")
        groups[group][seed] = dog(record, seed)
    for group, runs in groups.items():
        if sorted(runs) != list(SEEDS):
            raise ValueError(f"Unexpected seeds for {group}")
        for table, keys in [(4, ("logstd", "P10", "P11", "stochastic")), (11, ("P01", "deterministic", "abs_mu"))]:
            tables[table][group] = summarize([[runs[s][key] for key in keys] for s in SEEDS])
    csv_file = OCTOBER / "data/rebuttal/results/estimator/batch_summary.csv"
    with csv_file.open(encoding="utf-8", newline="") as f:
        batches = list(csv.DictReader(f))
    for k in EXPECTED[5]:
        tables[5][k] = summarize([[relative_rmse(batches, s, k, g) for g in ("output_mu", "shared_logstd")]
                                  for s in SEEDS])

    modes = ("latent", "none", "executed")
    for task in ("dog", "myoleg"):
        cells = read(ORIGINAL / f"margin_{task}.json")["cells"]
        for margin in ("0.01", "0.025", "0.05", "0.1"):
            tables[6][f"{task} {margin}"] = [
                mean(cells[f"{s}|{mode}"][margin][key] for s in SEEDS)
                for mode in modes for key in ("P11", "P10")]
    cells = read(ORIGINAL / "common_state_dog.json")["cells"]
    for donor in EXPECTED[7]:
        tables[7][donor] = [mean(cells[f"{s}|{donor}|{policy}"]["P10"] for s in SEEDS)
                            for policy in modes + ("tanh2", "l2")]
    return tables


def paper_rows():
    """Read result cells in the order and precision used by the LaTeX manuscript."""
    source = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    body = source.split(r"\begin{abstract}", 1)[1].split(r"\end{abstract}", 1)[0]
    abstract = " ".join(line.strip() for line in body.splitlines()
                        if line.strip() and not line.lstrip().startswith("%"))
    if abstract.replace(r"\%", "%") != (ROOT / "paper" / "abstract.txt").read_text(encoding="utf-8").strip():
        raise ValueError("The plain-text abstract differs from the manuscript")
    tables = re.findall(r"\\begin\{tabular\}(.*?)\\end\{tabular\}", source, re.S)
    if len(tables) != 11:
        raise ValueError("Expected eleven tabular environments in paper/main.tex")
    for number, reference in EXPECTED.items():
        data = tables[number - 1].split(r"\midrule", 1)[1]
        lines = []
        for line in data.splitlines():
            if "&" not in line:
                continue
            if number == 8 and line.lstrip().startswith("&"):
                # Each condition's confidence intervals occupy a second line.
                lines[-1] += line
            else:
                lines.append(line)
        skip = 2 if number in (4, 6, 11) else 1
        if len(lines) != len(reference):
            raise ValueError(f"Unexpected number of rows in Table {number}")
        for name, line in zip(reference, lines):
            results = " ".join(line.split("&")[skip:])
            printed = re.findall(r"-?\d+(?:\.\d+)?", results)
            if printed != reference[name].split():
                raise ValueError(f"Table {number}, row {name}: manuscript values differ from the release")
    return source


def verify_motor(source):
    """Check both motor margins on one set of CPU rollouts and verify their citations."""
    from motor_cpu.verify_cpu import run

    margins = run(ROOT / "motor_cpu" / "records", ROOT)
    mu, sd = margins["0.90"]
    strict, strict_sd = margins["0.95"]
    text = f"{mu:.2f}" + r"\%"
    pair = text + r"\pm" + f"{sd:.2f}" + r"\%"
    table = f"{strict:.2f}" + r"\pm" + f"{strict_sd:.2f}"
    introduction = source.split(r"\section{Introduction}", 1)[1].split(r"\section{Related Work}", 1)[0]
    motor_section = source.split(r"\label{sec:isolation}", 1)[1].split(r"\subsection{", 1)[0]
    figure_a = source.split(r"\caption{Boundary occupancy in MyoLeg.", 1)[1].split(r"\emph{B.}", 1)[0]
    if text not in introduction or table not in motor_section or pair not in motor_section:
        raise ValueError("Motor results differ in the Introduction, Section 5.1 or Table 1")
    if pair not in figure_a or f"{strict:.2f}" + r"\%" not in figure_a:
        raise ValueError("Motor results differ in the Figure 2A caption")
    print("PASS: CPU motor comparison agrees with the Introduction, Section 5.1, Table 1 and Figure 2A.")


def main():
    source = paper_rows()
    tables = results()
    total = 0
    for table, targets in EXPECTED.items():
        count = 0
        for row, target in targets.items():
            values, printed = tables[table][row], target.split()
            if len(values) != len(printed):
                raise ValueError(f"Table {table}, {row}: wrong number of values")
            for i, (value, text) in enumerate(zip(values, printed), 1):
                places = len(text.partition(".")[2])
                if f"{value:.{places}f}" != text:
                    raise ValueError(f"Table {table}, {row}, value {i}: computed {value}, expected {text}")
                count += 1
        print(f"Table {table}: {count} values verified")
        total += count
    print(f"PASS: {total} values match at the precision printed in the paper.")
    verify_motor(source)


if __name__ == "__main__":
    main()
