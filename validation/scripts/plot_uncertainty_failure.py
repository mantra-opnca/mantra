#!/usr/bin/env python3
"""Figure of the uncertainty-failure study (issue #106): the selected metric's spectrum per
scenario and method, the objective along the weakest observed direction, and what the ridge does
to the variance along a direction the metric does not inform.

    python3 validation/scripts/plot_uncertainty_failure.py [ROOT] --mode smoke|full
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402
from evidence_tier import add_mode_argument, asset_path, report_path  # noqa: E402

METHODS = {
    "geometry_full_observed_laplace_hessian": ("geometry, observed", ds.TEAL),
    "geometry_expected_block_product_information": ("geometry, expected", ds.ORANGE),
    "sir_fitted_block_covariance": ("SIR, block covariance", ds.PURPLE),
}
NULL_RELATIVE_TOLERANCE = 1e-10
SHORT = {
    "S0": "S0 positive control",
    "S1": "S1 F from oral data only",
    "S2": "S2 absent Ka variance",
    "S3": "S3 converged at a saddle",
    "S4": "S4 near-singular conditional Hessian",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "uncertainty_failure"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    oracle = json.loads(report_path(layer / "reports", "oracle", args.mode).read_text())
    scenarios = study["scenarios"]

    ds.use()
    fig = plt.figure(figsize=(4.2 * len(scenarios), 10.5), constrained_layout=True)
    grid = fig.add_gridspec(2, len(scenarios))
    for column, scenario in enumerate(scenarios):
        axis = fig.add_subplot(grid[0, column])
        for offset, (name, (label, color)) in enumerate(METHODS.items()):
            method = scenario["methods"][name]
            if "metric_spectrum" not in method:
                continue
            spectrum = method["metric_spectrum"]
            values = np.array([d["eigenvalue"] for d in spectrum["directions"]])
            largest = np.max(np.abs(values))
            relative = np.abs(values) / largest
            x = np.full(len(values), offset) + np.linspace(-0.12, 0.12, len(values))
            negative = values < -NULL_RELATIVE_TOLERANCE * largest
            axis.scatter(x[~negative], np.maximum(relative[~negative], 1e-18), color=color, s=26, label=label)
            axis.scatter(x[negative], relative[negative], color=color, marker="v", s=60, edgecolor=ds.TEXT_LIGHT)
        axis.axhline(NULL_RELATIVE_TOLERANCE, color=ds.TEXT_MUTED, linestyle="--", linewidth=1)
        axis.text(2.45, NULL_RELATIVE_TOLERANCE * 2, "null cutoff", color=ds.TEXT_MUTED, fontsize=7, ha="right")
        axis.set_yscale("log")
        axis.set_ylim(1e-18, 3)
        axis.set_xticks(range(len(METHODS)))
        axis.set_xticklabels([label for label, _ in METHODS.values()], rotation=25, ha="right", fontsize=7)
        axis.set_ylabel("|eigenvalue| / largest (chart units)")
        axis.set_title(SHORT[scenario["id"]], fontsize=9)
        axis.grid(True, axis="y")
        if column == 0:
            axis.legend(fontsize=7, loc="lower left")

    profiles = fig.add_subplot(grid[1, : max(1, len(scenarios) // 2)])
    colors = dict(zip(["S0", "S1", "S2", "S3", "S4"], ds.SERIES))
    for scenario in scenarios:
        profile = scenario.get("weakest_observed_direction_profile")
        if not profile:
            continue
        points = [p for p in profile["points"] if "delta_objective" in p]
        steps = [p["step"] for p in points]
        values = [p["delta_objective"] for p in points]
        profiles.plot(steps, values, "o-", color=colors[scenario["id"]], label=f"{scenario['id']} weakest observed direction")
        curve = scenario.get("analytic_null_curve_profile")
        if curve:
            profiles.plot([p["step"] for p in curve["points"]], [p["delta_objective"] for p in curve["points"]],
                          "s--", color=colors[scenario["id"]], mfc="none", label=f"{scenario['id']} exact null curve")
    profiles.set_yscale("symlog", linthresh=1e-12)
    profiles.axhline(0.0, color=ds.TEXT_MUTED, linewidth=1)
    profiles.set_xlabel("step along the direction (chart units)")
    profiles.set_ylabel("objective - fitted objective")
    profiles.set_title("Objective along the weakest observed direction", fontsize=9)
    profiles.legend(fontsize=7)
    profiles.grid(True)

    sweep = fig.add_subplot(grid[1, max(1, len(scenarios) // 2):])
    colors = dict(zip(["S0", "S1", "S2", "S3", "S4"], ds.SERIES))
    for label, sweep_record in oracle["ridge_sweeps"].items():
        color = colors[label.split(" ")[0]]
        style = "o-" if "observed" in label else "s--"
        usable = [row for row in sweep_record["rows"] if row["factors"]]
        if not usable:
            continue
        spectrum_label = label.replace("geometry_full_observed_laplace_hessian", "observed").replace(
            "geometry_expected_block_product_information", "expected")
        sweep.plot([r["ridge"] for r in usable], [r["weakest_variance"] for r in usable], style, color=color,
                   label=f"{spectrum_label}: weakest direction")
        identified = np.array([r["identified_variances"] for r in usable])
        if identified.size:
            sweep.plot([r["ridge"] for r in usable], identified[:, 0], ":", color=color, linewidth=1)
    sweep.set_xscale("log")
    sweep.set_yscale("log")
    sweep.set_xlabel("relative ridge")
    sweep.set_ylabel("variance along the direction (chart units)")
    sweep.set_title("Ridge sweep (NumPy): weakest direction (circles observed, squares expected), an identified one (dotted)", fontsize=9)
    sweep.legend(fontsize=6)
    sweep.grid(True)

    fig.suptitle(f"Issue #106 uncertainty-failure study ({args.mode})")
    for ext in ("svg", "png"):
        path = asset_path(layer / "assets", "uncertainty-failure", ext, args.mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130 if ext == "png" else None)
    print(f"wrote {asset_path(layer / 'assets', 'uncertainty-failure', 'svg', args.mode)}")


if __name__ == "__main__":
    main()
