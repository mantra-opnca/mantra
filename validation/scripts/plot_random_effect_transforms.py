#!/usr/bin/env python3
"""Creates the issue #110 random-effect transforms validation dashboard.

Reads `validation/random_effect_transforms/reports/random_effect_transforms_report.json` (from
`cargo run --example random_effect_transforms_grid -p mantra-model`) and, if present,
`scipy_oracle_comparison.json` and `truth_recovery_summary.json` (the latter is produced by the
separate, on-demand `just validation-random-effect-transforms` -- this script degrades
gracefully, plotting only the panels it has data for, when run as part of `just validation`
before that on-demand study has ever been run).

Output: validation/random_effect_transforms/assets/random-effect-transforms-dashboard.png (.svg)
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASE_DIR = ROOT / "validation" / "random_effect_transforms"
REPORTS_DIR = BASE_DIR / "reports"
ASSETS_DIR = BASE_DIR / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

GRID_REPORT_PATH = REPORTS_DIR / "random_effect_transforms_report.json"
if not GRID_REPORT_PATH.exists():
    print(f"Error: {GRID_REPORT_PATH} not found. Run the grid example first.", file=sys.stderr)
    sys.exit(1)
grid_report = json.loads(GRID_REPORT_PATH.read_text())

oracle_path = REPORTS_DIR / "scipy_oracle_comparison.json"
oracle_report = json.loads(oracle_path.read_text()) if oracle_path.exists() else None

truth_recovery_path = REPORTS_DIR / "truth_recovery_summary.json"
truth_recovery = json.loads(truth_recovery_path.read_text()) if truth_recovery_path.exists() else None

# Repository standard dark theme (matches validation/scripts/plot_bounded_variability.py).
plt.style.use("dark_background")
BG_PAGE = "#0b1020"
BG_CARD = "#111827"
BORDER_CARD = "#243047"
TEAL = "#2dd4bf"
ORANGE = "#fb923c"
PURPLE = "#a78bfa"
CYAN = "#38bdf8"
RED = "#f87171"
GREEN = "#4ade80"
YELLOW = "#facc15"
TEXT_LIGHT = "#f8fafc"
TEXT_MUTED = "#94a3b8"
GRID_COLOR = "#1e293b"

TRANSFORM_COLOR = {
    "shash": TEAL,
    "box_cox": ORANGE,
    "heavy_tail": PURPLE,
    "heavy_tail_t_dist": CYAN,
    "tukey_gh": YELLOW,
}


def style_axes(ax, title, xlabel, ylabel):
    ax.set_facecolor(BG_CARD)
    ax.set_title(title, color=TEXT_LIGHT, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=9)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(BORDER_CARD)
    ax.grid(True, color=GRID_COLOR, linewidth=0.5, alpha=0.6)


fig = plt.figure(figsize=(15, 11), facecolor=BG_PAGE)
fig.suptitle(
    "Issue #110: Random-Effect Transforms -- Validation Dashboard",
    color=TEXT_LIGHT,
    fontsize=15,
    fontweight="bold",
    y=0.98,
)

# --- Panel 1: forward-transform shapes, one representative parameter setting per transform. ---
ax1 = fig.add_subplot(2, 2, 1)
representative = {}
for row in grid_report["rows"]:
    transform = row["transform"]
    if transform not in representative:
        representative[transform] = []
    representative[transform].append(row)

# Pick a representative parameter setting per transform: the first `z` grid seen for each
# transform pins the parameter set (rows are grouped by parameter setting in generation order).
first_params_by_transform = {}
for row in grid_report["rows"]:
    key = row["transform"]
    if key not in first_params_by_transform:
        first_params_by_transform[key] = row["parameters"]

for transform, color in TRANSFORM_COLOR.items():
    rows = [
        r
        for r in representative[transform]
        if r["parameters"] == first_params_by_transform[transform]
    ]
    rows.sort(key=lambda r: r["z"])
    z_values = [r["z"] for r in rows]
    values = [r["transformed_value"] for r in rows]
    params_str = ", ".join(f"{k}={v:g}" for k, v in first_params_by_transform[transform].items())
    ax1.plot(
        z_values,
        values,
        color=color,
        linewidth=2,
        marker="o",
        markersize=4,
        label=f"{transform} ({params_str})",
    )
ax1.plot([-3, 3], [-3, 3], color=TEXT_MUTED, linewidth=1, linestyle="--", label="identity (z)")
style_axes(ax1, "Forward-map shapes (one setting per transform)", "raw latent z", "transformed eta")
ax1.legend(fontsize=7, facecolor=BG_CARD, edgecolor=BORDER_CARD, labelcolor=TEXT_LIGHT, loc="upper left")

# --- Panel 2: independent-oracle max absolute error by transform (log scale). ---
ax2 = fig.add_subplot(2, 2, 2)
if oracle_report is not None:
    transforms = list(oracle_report["max_abs_error_by_transform"].keys())
    errors = [max(oracle_report["max_abs_error_by_transform"][t], 1e-18) for t in transforms]
    colors = [TRANSFORM_COLOR[t] for t in transforms]
    ax2.bar(transforms, errors, color=colors, width=0.6)
    ax2.set_yscale("log")
    ax2.axhline(1e-9, color=RED, linewidth=1, linestyle="--", label="tolerance (1e-9)")
    style_axes(
        ax2,
        "Independent Python oracle: max |oracle - production|",
        "",
        "absolute error (log scale)",
    )
    ax2.tick_params(axis="x", labelrotation=20)
    ax2.legend(fontsize=8, facecolor=BG_CARD, edgecolor=BORDER_CARD, labelcolor=TEXT_LIGHT)
else:
    ax2.text(
        0.5,
        0.5,
        "Run verify_random_effect_transforms_oracle.py\nto populate this panel",
        color=TEXT_MUTED,
        ha="center",
        va="center",
        fontsize=10,
    )
    style_axes(ax2, "Independent Python oracle comparison", "", "")

# --- Panel 3: SHASH truth-recovery cross-check (issue #80 diagnostic on raw z), across all
# three shash-generated scenarios and every declared-fit kind that produced a diagnostic report
# (a kind whose fitted point failed `diagnostics --capture-failures` -- see the study's module
# docstring and issue #190 -- is a disclosed omission here, not silently backfilled).
ax3 = fig.add_subplot(2, 2, 3)
if truth_recovery is not None:
    labels, p_values, bar_colors = [], [], []
    for scenario_name, scenario in truth_recovery["scenarios"].items():
        short = scenario_name.replace("shash_", "")
        labels.append(f"{short}\nidentity")
        p_values.append(scenario["identity_model"]["shash_diagnostic"]["score_p_value"])
        bar_colors.append(RED)
        for kind, declared in scenario["declared_fits"].items():
            if "shash_diagnostic" not in declared:
                continue
            labels.append(f"{short}\n{kind}")
            p_values.append(declared["shash_diagnostic"]["score_p_value"])
            bar_colors.append(GREEN)
    bars = ax3.bar(labels, p_values, color=bar_colors, width=0.6)
    ax3.set_yscale("log")
    ax3.set_ylim(top=max(p_values) * 4.0)
    ax3.axhline(0.05, color=YELLOW, linewidth=1.5, linestyle="--", label="p=0.05 rejection threshold")
    for bar, p in zip(bars, p_values):
        ax3.annotate(
            f"{p:.1e}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            color=TEXT_LIGHT,
            fontsize=7,
        )
    ax3.tick_params(axis="x", labelrotation=45, labelsize=7)
    style_axes(
        ax3,
        "Issue #80 SHASH diagnostic on raw ETA_CL EBEs\n(red=identity, rejects; green=declared, absorbed)",
        "",
        "score-test p-value (log scale)",
    )
    ax3.legend(fontsize=7, facecolor=BG_CARD, edgecolor=BORDER_CARD, labelcolor=TEXT_LIGHT)
else:
    ax3.text(
        0.5,
        0.5,
        "Run `just validation-random-effect-transforms`\nto populate this panel",
        color=TEXT_MUTED,
        ha="center",
        va="center",
        fontsize=10,
    )
    style_axes(ax3, "SHASH truth-recovery cross-check", "", "")

# --- Panel 4: CL recovery relative error, by scenario/kind -- every scenario shares the same
# true CL (4.0), so this is comparable across all three scenarios and all five declared-fit
# kinds on one axis, unlike epsilon/delta/lambda/nu/etc. which live on incomparable per-kind
# scales. The one shash-declared kind additionally gets its identifiable "median CL" combination
# (CL*exp(sinh(epsilon/delta))) as a second, adjacent bar, since raw CL there is confounded with
# epsilon (see the README's identifiability discussion) and median CL is the honest number.
ax4 = fig.add_subplot(2, 2, 4)
if truth_recovery is not None:
    names, rel_errors = [], []
    for scenario_name, scenario in truth_recovery["scenarios"].items():
        short = scenario_name.replace("shash_", "")
        true_cl = scenario["truth_generator"].get("cl", 4.0)
        for kind, declared in scenario["declared_fits"].items():
            if "cl_fitted" not in declared:
                continue
            names.append(f"{short}\n{kind} (CL)")
            rel_errors.append(100.0 * (declared["cl_fitted"] - true_cl) / true_cl)
            if "median_cl" in declared:
                names.append(f"{short}\n{kind} (median CL)")
                rel_errors.append(
                    100.0
                    * declared["median_cl"]["relative_error"]
                    * np.sign(declared["median_cl"]["fitted"] - declared["median_cl"]["truth"])
                )
    colors = [GREEN if abs(e) < 10 else (YELLOW if abs(e) < 40 else RED) for e in rel_errors]
    bars = ax4.bar(names, rel_errors, color=colors, width=0.6)
    ax4.axhline(0, color=TEXT_MUTED, linewidth=1)
    for bar, e in zip(bars, rel_errors):
        ax4.annotate(
            f"{e:+.1f}%",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            textcoords="offset points",
            xytext=(0, 4 if e >= 0 else -12),
            ha="center",
            color=TEXT_LIGHT,
            fontsize=7,
        )
    ax4.set_xticks(range(len(names)))
    ax4.set_xticklabels(names, rotation=40, ha="right", fontsize=7)
    style_axes(
        ax4,
        "CL recovery: relative error (fitted vs. truth=4.0)",
        "",
        "relative error (%)",
    )
else:
    ax4.text(
        0.5,
        0.5,
        "Run `just validation-random-effect-transforms`\nto populate this panel",
        color=TEXT_MUTED,
        ha="center",
        va="center",
        fontsize=10,
    )
    style_axes(ax4, "Truth-recovery table", "", "")

fig.tight_layout(rect=[0, 0, 1, 0.95])
png_path = ASSETS_DIR / "random-effect-transforms-dashboard.png"
svg_path = ASSETS_DIR / "random-effect-transforms-dashboard.svg"
fig.savefig(png_path, dpi=150, facecolor=BG_PAGE)
fig.savefig(svg_path, facecolor=BG_PAGE)
print(f"Wrote {png_path}")
print(f"Wrote {svg_path}")
