"""Verify the 365 results in Tables 1–8 and 11 of paper/main.tex.

Run python verify_tables.py from a checkout. Only Python's standard library
is needed. Tables 9 and 10 describe the training configurations. Table 2's
interaction is calculated within each training seed, before rounding, and
its SD is the sample SD of the three contrasts. Occupancies in the archived
records are already percentages. Differences are in percentage points.
"""

import csv
import json
import re
from math import atanh, erfc, exp, isclose, sqrt
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / "original"
OCTOBER = ROOT / "october"
SEEDS = (0, 1, 2)
MODES = ("latent", "none", "executed")
NAMES = {"latent": r"\Hu{}", "none": "No bonus", "executed": r"\Ha{}",
         "tanh2": r"\tanh^2 mean penalty", "l2": r"Pre-tanh \ell_2"}
PENALTIES = ("tanh2", "l2")
MARGINS = ("0.01", "0.025", "0.05", "0.1")
# Keys and headings protect column order, including the reversed P10/P11 in Table 4.
LABELS = ("isolation", "myo3", "dog5", "coefficients", "estimatornoise", "margins",
          "common", "grad-detail", "hyperparams", "networks", "coefficient-extra")
HEADERS = {
    1: r"Condition & \Rstoch & Near-boundary occupancy (\%) & Log dispersion",
    2: (r"Condition & \meanlogsig & \Rstoch & P_{11} (\%) & P_{10} (\%) & P_{01} (\%)"
        r" & I (pp) & \mathbb{E}|\mu| & \Rdet & Det.\ occ.\ (\%)"),
    3: r"Condition & \meanlogsig & \Rstoch & \Rdet & P_{11} & P_{10} & P_{01} & \mathbb{E}|\mu|",
    4: r"Condition & c_{\mathrm{ent}} & \meanlogsig & \Pten & \Peleven & \Rstoch",
    5: r"K & Mean-output gradient & Shared \log\sigma gradient",
    6: r"Task & Margin & \Hu{} & No bonus & \Ha{}",
    7: r"Donor & \Hu{} & No bonus & \Ha{} & \tanh^2 penalty & Pre-tanh \ell_2",
    8: r"Condition & Entropy loss & PPO surrogate & Net",
    11: r"Condition & c_{\mathrm{ent}} & \Pzeroone & \Rdet & \mathbb{E}|\mu|",
}
# Corresponding summary fields and printed decimal places.
COLUMNS = {
    1: (("stochastic", 0), ("occupancy", 2), ("logstd", 3)),
    2: (("logstd", 3), ("stochastic", 0), ("P11", 2), ("P10", 2), ("P01", 3),
        ("I", 2), ("abs_mu", 3), ("deterministic", 0), ("det_occ", 2)),
    3: (("logstd", 3), ("stochastic", 1), ("deterministic", 1), ("P11", 2),
        ("P10", 2), ("P01", 3), ("abs_mu", 3)),
    4: (("logstd", 3), ("P10", 2), ("P11", 2), ("stochastic", 1)),
    5: (("output_mu", 2), ("shared_logstd", 2)),
    11: (("P01", 3), ("deterministic", 1), ("abs_mu", 3)),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def centered_occupancy(logs):
    """Average each coordinate's two-sided tail at the 5% boundary margin."""
    return 100 * mean(erfc(atanh(0.9) / (sqrt(2) * exp(x))) for x in logs)


def interaction(p11, p10, p01):
    # Centering and suppressing noise gives the action midpoint, so P00 = 0.
    p00 = 0.0
    return (p11 - p10) - (p01 - p00)


def myoleg(mode, seed, checkpoints):
    suffix = ("", "_s1", "_s2")[seed]
    record = read(ORIGINAL / f"tanh_eval_{mode}_145M{suffix}.json")
    md = record["run_metadata"]
    checkpoint = checkpoints[md["checkpoint"]]
    condition = {"Hu": "H(u)", "noent": "none", "Ha": "H(a)"}[mode]
    if (md["condition"] != condition or md["checkpoint_steps"] != 145022976
            or md["saturation_margin_abs"] != 0.05 or checkpoint["resolved"]["seed"] != seed
            or checkpoint["sha256_12"] != md["checkpoint_sha256_12"]):
        raise ValueError(f"Invalid MyoLeg {mode} checkpoint for seed {seed}")
    st, det = record["stochastic"], record["deterministic"]
    logs = record["log_std"]["log_std_per_dim"]
    if len(st["returns"]) != 30 or len(det["returns"]) != 30 or len(logs) != 80:
        raise ValueError(f"Incomplete MyoLeg evaluation for {mode} seed {seed}")
    ss = st["same_state"]
    p11, p10 = ss["sat_expected_prob"], ss["sat_mean_action"]
    p01 = centered_occupancy(logs)
    if abs(p11 - st["sat_closed_loop"]) > 0.04:
        raise ValueError(f"MyoLeg {mode} seed {seed} exceeds the Table 2 occupancy tolerance")
    return dict(logstd=mean(logs), stochastic=mean(st["returns"]), P11=p11, P10=p10, P01=p01,
                I=interaction(p11, p10, p01), abs_mu=st["mean_abs_mu"],
                deterministic=mean(det["returns"]), det_occ=det["sat_closed_loop"])


def dog(record, seed, mode, coefficient):
    md = record["run_metadata"]
    st, det = record["stochastic"], record["deterministic"]
    if (md["train_seed"] != seed or md["checkpoint_steps"] != 3000320
            or md["entropy_mode"] != ("none" if mode in PENALTIES else mode)
            or md["mean_penalty"] != (mode if mode in PENALTIES else "none")
            or md["ent_coef"] != coefficient or not isclose(md["u_star"], atanh(0.9))):
        raise ValueError(f"Invalid Dog-Stand {mode} checkpoint for seed {seed}")
    logs = record["log_std"]["per_dim"]
    if len(st["returns"]) != 30 or len(det["returns"]) != 30 or len(logs) != 38:
        raise ValueError(f"Incomplete Dog-Stand evaluation for {mode} seed {seed}")
    ss = st["same_state"]
    p11, p10, p01 = ss["P11"], ss["P10"], ss["P01"]
    contrast = interaction(p11, p10, p01)
    if (abs(contrast - ss["interaction"]) > 1e-10
            or abs(p01 - centered_occupancy(logs)) > 1e-10):
        raise ValueError(f"Inconsistent Dog-Stand occupancy for {mode} seed {seed}")
    return dict(logstd=mean(logs), stochastic=mean(st["returns"]), deterministic=mean(det["returns"]),
                P11=p11, P10=p10, P01=p01, I=contrast, abs_mu=st["mean_abs_mu"])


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
        centers.append("0" if key == "g_ls_ent" and mode == "noent" else f"{mu:.3f}")
        if key == "g_ls_ent" and mode != "Ha":
            if stdev(xs) != 0 or (mode == "noent" and mu != 0) or (mode == "Hu" and abs(mu + 1) > 1e-6):
                raise ValueError(f"Unexpected entropy gradient for {mode}")
            intervals.append("exact")
        else:
            h = 2.2621571628540993 * stdev(xs) / sqrt(10)  # t(0.975, df=9)
            intervals.append(f"[{mu-h:.3f},{mu+h:.3f}]")
    return centers, intervals


def summarize(number, rows):
    """Format a full table row after computing paired, unrounded run statistics."""
    if len(rows) != 3:
        raise ValueError(f"Expected three complete runs in Table {number}")
    cells = []
    for key, places in COLUMNS[number]:
        values = [row[key] for row in rows]
        sign = "+" if key == "I" else ""
        cells.append(f"{mean(values):{sign}.{places}f}" + r"\pm" + f"{stdev(values):.{places}f}")
    return cells


def results():
    # Each row contains the condition/setting cells and the recomputed result cells.
    tables = {i: [] for i in HEADERS}
    canonical = read(ORIGINAL / "verify_table1_CANONICAL_FINAL.json")
    beta = read(ORIGINAL / "verify_table1_beta_FIXED2.json")["beta"]["per_seed"]
    configs = {"motor": "Motor, 14D", "override": "Override, 80D", "filter": "Filter, 80D",
               "symtau": r"Symmetric \tau, 80D", "beta": "Beta, 80D"}
    for mode, name in configs.items():
        runs = canonical[mode]["per_seed"]
        dispersion = beta if mode == "beta" else runs
        if any([r["seed"] for r in rows] != list(SEEDS) for rows in (runs, dispersion)):
            raise ValueError(f"Unexpected run order for {mode}")
        rows = []
        for run, disp in zip(runs, dispersion):
            if (run["metadata"]["checkpoint"] != disp["metadata"]["checkpoint"]
                    or len(run["sample"]["returns"]) != 30):
                raise ValueError(f"Invalid Table 1 evaluation for {mode}")
            rows.append(dict(stochastic=mean(run["sample"]["returns"]),
                             occupancy=run["sample"]["saturation_pct"], logstd=disp["log_sigma_mean"]))
        tables[1].append(([name], summarize(1, rows)))

    checkpoints = {row["path"]: row for row in read(ORIGINAL / "release_manifest.json")["sb3_checkpoints"]}
    myo = {key: [myoleg(mode, s, checkpoints) for s in SEEDS]
           for key, mode in zip(MODES, ("Hu", "noent", "Ha"))}
    for mode in MODES:
        tables[2].append(([NAMES[mode]], summarize(2, myo[mode])))
    dogs = {}
    for mode in ("latent", "none", "tanh2", "l2", "executed"):
        coef = 0.001 if mode in ("latent", "executed") else 0.0
        rows = [dog(read(ORIGINAL / f"dogeval_{mode}_s{s}.json"), s, mode, coef) for s in SEEDS]
        dogs[mode] = rows
        tables[3].append(([NAMES[mode]], summarize(3, rows)))

    groups = {}
    for item in read(OCTOBER / "manifest.json")["coefficient_evaluations"]:
        record = read(OCTOBER / item["path"])
        mode, coef, seed = item["mode"], item["coefficient"], item["training_seed"]
        key = (mode, coef, seed)
        if key in groups or record["run_metadata"]["checkpoint_sha256_12"] != item["checkpoint_sha256"][:12]:
            raise ValueError(f"Duplicate or mismatched coefficient evaluation {key}")
        groups[key] = dog(record, seed, mode, coef)
    settings = [(0.0, "0"), (0.0003, r"3\times10^{-4}"), (0.001, r"10^{-3}"), (0.003, r"3\times10^{-3}")]
    for coef, label in settings:
        for mode in (("none",) if coef == 0 else ("latent", "executed")):
            rows = [groups.pop((mode, coef, s)) for s in SEEDS]
            for n in (4, 11):
                tables[n].append(([NAMES[mode], label], summarize(n, rows)))
    if groups:
        raise ValueError("Unexpected extra coefficient evaluations")

    csv_file = OCTOBER / "data/rebuttal/results/estimator/batch_summary.csv"
    with csv_file.open(encoding="utf-8", newline="") as f:
        batches = list(csv.DictReader(f))
    for k in (2, 4, 8):
        rows = [{g: relative_rmse(batches, s, k, g) for g, _ in COLUMNS[5]} for s in SEEDS]
        tables[5].append(([str(k)], summarize(5, rows)))

    for task, name in (("dog", "Dog-Stand"), ("myoleg", "MyoLeg")):
        cells = read(ORIGINAL / f"margin_{task}.json")["cells"]
        for margin in MARGINS:
            row = [f"{mean(cells[f'{s}|{mode}'][margin][key] for s in SEEDS):.2f}"
                   for mode in MODES for key in ("P11", "P10")]
            pairs = [f"{left}/{right}" for left, right in zip(row[::2], row[1::2])]
            tables[6].append(([name, f"{float(margin)*100:g}" + r"\%"], pairs))
    cells = read(ORIGINAL / "common_state_dog.json")["cells"]
    policies = MODES + PENALTIES
    for donor in policies + ("pooled",):
        name = {**NAMES, "tanh2": r"\tanh^2 penalty", "pooled": "Equal-mixture pool"}[donor]
        row = [f"{mean(cells[f'{s}|{donor}|{policy}']['P10'] for s in SEEDS):.2f}" for policy in policies]
        tables[7].append(([name], row))
    for name, mode in (("none", "noent"), ("latent", "Hu"), ("executed", "Ha")):
        centers, intervals = gradients(mode)
        tables[8].extend([([NAMES[name]], centers), ([""], intervals)])
    return tables, myo, dogs


def compact(text):
    """Ignore TeX math delimiters, styling and spacing. Keep signs and separators."""
    text = re.sub(r"\\emph\{([^{}]*)\}", r"\1", text)
    return "".join(text.replace("$", "").replace(r"\,", "").split())


def paper_source():
    source = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    source = re.sub(r"(?m)(?<!\\)%.*", "", source)
    body = source.split(r"\begin{abstract}", 1)[1].split(r"\end{abstract}", 1)[0]
    abstract = " ".join(body.replace(r"\%", "%").split())
    if abstract != (ROOT / "paper" / "abstract.txt").read_text(encoding="utf-8").strip():
        raise ValueError("The plain-text abstract differs from the manuscript")
    return source


def verify_tables(source, expected):
    blocks = re.findall(r"\\begin\{table\}(.*?)\\end\{table\}", source, re.S)
    if len(blocks) != len(LABELS):
        raise ValueError("Expected eleven tables in paper/main.tex")
    total = 0
    for number, (block, label) in enumerate(zip(blocks, LABELS), start=1):
        if re.findall(r"\\label\{tab:([^}]+)\}", block) != [label]:
            raise ValueError(f"Expected Table {number} to have label tab:{label}")
        if number not in expected:
            continue  # Tables 9 and 10 report configuration, not evaluation statistics.
        data = block.split(r"\toprule", 1)[1].split(r"\bottomrule", 1)[0]
        header, rows = data.split(r"\midrule", 1)
        if compact(header) != compact(HEADERS[number]) + r"\\":
            raise ValueError(f"Table {number}: check the column names, units and order")
        lines = [line for line in rows.replace(r"\midrule", "").split(r"\\") if line.strip()]
        if len(lines) != len(expected[number]):
            raise ValueError(f"Table {number}: wrong number of rows")
        count = 0
        for i, (line, (labels, values)) in enumerate(zip(lines, expected[number]), start=1):
            actual = [compact(c) for c in line.split("&")]
            target = [compact(c) for c in labels + values]
            if len(actual) != len(target):
                raise ValueError(f"Table {number}, row {i}: wrong number of cells")
            for j, (given, computed) in enumerate(zip(actual, target), start=1):
                if given != computed:
                    raise ValueError(f"Table {number}, row {i}, column {j}: got {given!r}, expected {computed!r}")
            count += sum(len(re.findall(r"[+-]?\d+(?:\.\d+)?", c)) for c in values)
        print(f"Table {number}: {count} values verified")
        total += count
    if total != 365:
        raise ValueError(f"Verified {total} results instead of 365")
    return total


def verify_contrasts(source, myo, dogs):
    """Check the signs and printed differences in Sections 5.2 and 5.3."""
    for task, title, rows in (
        ("MyoLeg", "Effects of entropy measurement on policy geometry", myo),
        ("Dog-Stand", "Cross-task replication and common-state evaluation", dogs),
    ):
        section = source.split(r"\subsection{" + title + "}", 1)[1].split(r"\subsection{", 1)[0]
        pairs = []
        for seed in SEEDS:
            a, b = rows["none"][seed], rows["executed"][seed]
            delta = [a[key] - b[key] for key in ("P10", "P01", "I", "P11")]
            p10, p01, interaction_gap, p11 = delta
            if not (p10 > 0 and p01 < 0 and interaction_gap < 0 and p11 > 0
                    and isclose(p10 + p01 + interaction_gap, p11, abs_tol=1e-10)):
                raise ValueError(f"{task} seed {seed} contradicts the occupancy decomposition")
            pairs.append(delta)
        p10, p01, interaction_gap, p11 = map(mean, zip(*pairs))
        clauses = (
            r"Relative to \Ha{}, the no-bonus policy exhibits a " + f"{p10:.2f}"
            + r"-percentage-point increase in mean-only occupancy $P_{10}$",
            f"{-p01:.2f}" + r"-percentage-point decrease in dispersion-only occupancy $P_{01}$",
            f"{-interaction_gap:.2f}" + r"-percentage-point reduction in the interaction contrast $I$",
            f"{p11:.2f}" + r"-percentage-point increase in total occupancy $P_{11}$",
        )
        text = " ".join(section.split())
        for clause in clauses:
            if text.count(clause) != 1:
                raise ValueError(f"{task}: expected the following statement once: {clause}")
        print(f"{task}, No bonus minus H(a), in pp: P10 {p10:+.2f}, P01 {p01:+.2f}, "
              f"I {interaction_gap:+.2f}, P11 {p11:+.2f} (computed before rounding)")


def verify_motor(source):
    """Check both CPU thresholds and the separate trace definition in Figure 2A."""
    from motor_cpu.verify_cpu import run

    margins = run(ROOT / "motor_cpu" / "records", ROOT)
    mu, sd = margins["0.90"]
    strict, strict_sd = margins["0.95"]
    text = f"{mu:.2f}" + r"\%"
    pair = text + r"\pm" + f"{sd:.2f}" + r"\%"
    table = f"{strict:.2f}" + r"\pm" + f"{strict_sd:.2f}"
    introduction = source.split(r"\section{Introduction}", 1)[1].split(r"\section{Related Work}", 1)[0]
    motor_section = source.split(r"\label{sec:isolation}", 1)[1].split(r"\subsection{", 1)[0]
    figure_a = motor_section.split(r"\emph{A.}", 1)[1].split(r"\emph{B.}", 1)[0]
    if text not in introduction or table not in motor_section or pair not in motor_section:
        raise ValueError("Motor results differ in the Introduction, Section 5.1 or Table 1")
    # The heatmap uses the first 300 steps of one episode, not a 90-episode summary.
    if "first 300 control steps" not in figure_a or r"$|y|\geq0.9$" not in "".join(figure_a.split()):
        raise ValueError("Check the Figure 2A trace length and threshold")
    print("PASS: CPU thresholds match the Introduction and Section 5.1. Figure 2A uses a 300-step trace.")


def main():
    source = paper_source()
    tables, myo, dogs = results()
    total = verify_tables(source, tables)
    for mode in MODES:
        values = [row["I"] for row in myo[mode]]
        print(f"Table 2, {mode}: I per seed (pp) = {', '.join(f'{v:+.6f}' for v in values)}"
              f", mean +/- sample SD = {mean(values):+.2f} +/- {stdev(values):.2f}")
    verify_contrasts(source, myo, dogs)
    verify_motor(source)
    print(f"PASS: {total} results match the manuscript at its printed precision.")


if __name__ == "__main__":
    main()
