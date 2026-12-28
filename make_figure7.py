#!/usr/bin/env python3
"""Recreate Figure 7 and verify the pooled differences against the CSV."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "october" / "data" / "rebuttal" / "results" / "per_actuator"
OUT = ROOT / "figures"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datadir", type=Path, default=DATA,
                        help="Directory containing the October per-actuator JSON and CSV")
    parser.add_argument("--outdir", type=Path, default=OUT,
                        help="Output directory (default: figures/)")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable the CSV and plot checks")
    if args.outdir.resolve() == (ROOT / "paper" / "figures").resolve():
        parser.error("Use a different output directory to preserve the published figures")
    source = args.datadir / "per_actuator_results.json"
    csv_path = args.datadir / "per_actuator_all_donors.csv"
    result = json.loads(source.read_text(encoding="utf-8"))
    names = result["actuator_names"]
    assert len(names) == 38 and len(set(names)) == 38
    difference = np.asarray([
        np.asarray(result["cells"][f"{seed}|pooled|latent"]["P10_per_dim"])
        - np.asarray(result["cells"][f"{seed}|pooled|executed"]["P10_per_dim"])
        for seed in range(3)
    ], dtype=float)
    assert difference.shape == (3, 38)
    assert np.all(np.isfinite(difference)) and np.all(difference > 0)
    assert np.all(difference < 80), "Fixed x-axis would hide a data point"

    # Independently reconstruct every plotted difference from the row-based CSV.
    csv_values = {}
    with csv_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["donor"] == "pooled" and row["policy"] in ("latent", "executed"):
                seed, dim = int(row["training_seed"]), int(row["actuator_index"])
                assert row["actuator_name"] == names[dim]
                key = (seed, row["policy"], dim)
                assert key not in csv_values
                csv_values[key] = float(row["P10_percent"])
    assert len(csv_values) == 3 * 2 * 38
    csv_difference = np.asarray([
        [csv_values[seed, "latent", dim] - csv_values[seed, "executed", dim]
         for dim in range(38)] for seed in range(3)
    ])
    assert np.array_equal(csv_difference, difference)
    mean = difference.mean(axis=0)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.titlesize": 9, "axes.labelsize": 8,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(6.8, 5.5))
    axes = [fig.add_axes([.185, .165, .280, .735]),
            fig.add_axes([.700, .165, .280, .735])]
    colors = ("#2166ac", "#b35806", "#5e3c99")
    plotted_points = 0
    for panel, ax in enumerate(axes):
        dims = np.arange(panel * 19, (panel + 1) * 19)
        ys = np.arange(19)
        for seed in range(3):
            points = ax.scatter(difference[seed, dims], ys + (seed - 1) * .16,
                                s=10, alpha=.8, color=colors[seed], linewidths=0,
                                zorder=3)
            actual = np.asarray(points.get_offsets())
            assert np.array_equal(actual[:, 0], difference[seed, dims])
            assert np.array_equal(actual[:, 1], ys + (seed - 1) * .16)
            plotted_points += len(actual)
        averages = ax.scatter(mean[dims], ys, marker="D", s=15, color="black",
                              linewidths=0, zorder=4)
        assert np.array_equal(np.asarray(averages.get_offsets())[:, 0], mean[dims])
        ax.set_xlim(0, 80)
        ax.set_ylim(18.8, -.8)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.set_yticks(ys, [names[i] for i in dims])
        ax.tick_params(axis="y", length=2, pad=3)
        ax.tick_params(axis="x", length=3, pad=3)
        ax.set_title(f"Actuators {dims[0]+1}-{dims[-1]+1}", pad=7)
        ax.grid(axis="x", color="#d9d9d9", linewidth=.55, alpha=.8)
        for spine in ax.spines.values():
            spine.set_linewidth(.6)
    assert plotted_points == 114
    fig.text(.5, .095,
             r"$P_{10,i}^{H(u)}-P_{10,i}^{H(a)}$ (percentage points)",
             ha="center", va="center", fontsize=9)
    handles = [Line2D([], [], marker="o", color="none", markeredgewidth=0,
                      markerfacecolor=colors[s], markersize=3.5, label=f"Seed {s}")
               for s in range(3)]
    handles.append(Line2D([], [], marker="D", color="none", markeredgewidth=0,
                          markerfacecolor="black", markersize=3.6, label="Seed mean"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .020),
               ncol=4, frameon=False, fontsize=8, handletextpad=.35, columnspacing=1.8)
    args.outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.outdir / "figure7_dog_per_actuator.pdf")
    fig.savefig(args.outdir / "figure7_dog_per_actuator.png", dpi=240)
    # Check that axis labels fit the canvas.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    for ax in axes:
        for label in ax.get_yticklabels() + ax.get_xticklabels():
            bounds = label.get_window_extent(renderer=renderer)
            assert bounds.x0 >= 0 and bounds.x1 <= canvas.x1
            assert bounds.y0 >= 0 and bounds.y1 <= canvas.y1
            assert label.get_fontsize() >= 8
    plt.close(fig)
    audit = {"source_json_sha256": sha(source), "source_csv_sha256": sha(csv_path),
             "script_sha256": sha(__file__), "figure_inches": [6.8, 5.5],
             "panels": 2, "actuators_per_panel": 19, "training_seeds": [0, 1, 2],
             "seed_points_checked": plotted_points, "mean_points_checked": 38,
             "csv_json_exact_match": True, "x_limits": [0, 80],
             "actuator_label_font_pt": 8,
             "pdf_sha256": sha(args.outdir / "figure7_dog_per_actuator.pdf"),
             "png_sha256": sha(args.outdir / "figure7_dog_per_actuator.png")}
    (args.outdir / "figure7_revision_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
