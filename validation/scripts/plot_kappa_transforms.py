#!/usr/bin/env python3
"""Issue #191 kappa-transform truth-recovery dashboard.

Reads `validation/random_effect_transforms/kappa/reports/truth_recovery_summary.json` and the four
fit reports beside it (all written by `verify_kappa_transforms_truth_recovery.py`, run via
`just validation-kappa-transforms`). Exits 0 without plotting when they are absent, so it is safe
to run as part of `just validation` before that on-demand study has ever run.

Output: validation/random_effect_transforms/kappa/assets/kappa-transforms-dashboard.png (.svg)
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASE = ROOT / "validation" / "random_effect_transforms" / "kappa"
REPORTS = BASE / "reports"
ASSETS = BASE / "assets"
SUMMARY = REPORTS / "truth_recovery_summary.json"
if not SUMMARY.exists():
    print(f"{SUMMARY} not found; run `just validation-kappa-transforms` first. Skipping dashboard.")
    sys.exit(0)
ASSETS.mkdir(parents=True, exist_ok=True)
summary = json.loads(SUMMARY.read_text())
arms = summary["arms"]

# Repository dark theme (validation/scripts/plot_random_effect_transforms.py).
plt.style.use("dark_background")
BG_PAGE, BG_CARD, BORDER, GRID = "#0b1020", "#111827", "#243047", "#1e293b"
TEXT, MUTED = "#f8fafc", "#94a3b8"
COLOR = {
    "identity": "#f87171",
    "declared_shash": "#2dd4bf",
    "declared_tukey_g_h": "#facc15",
    "lumped_declared_shash": "#a78bfa",
}
LABEL = {
    "identity": "identity",
    "declared_shash": "shash (occasion)",
    "declared_tukey_g_h": "tukey_g_h (occasion)",
    "lumped_declared_shash": "shash (iov_lumped)",
}
REPORT_FILE = {
    "identity": "fit_occasion_identity.json",
    "declared_shash": "fit_occasion_declared_shash.json",
    "declared_tukey_g_h": "fit_occasion_declared_tukey_g_h.json",
    "lumped_declared_shash": "fit_lumped_declared_shash.json",
}


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(BG_CARD)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.6)


fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), facecolor=BG_PAGE)
fig.suptitle(
    "Issue #191: transforms on an occasion-level kappa -- truth-recovery dashboard",
    color=TEXT, fontsize=14, fontweight="bold", y=0.985,
)

# Panel 1: does the declared transform absorb the kappa shape?
ax = axes[0][0]
occasion_arms = ["identity", "declared_shash", "declared_tukey_g_h"]
floor = 1e-20
values = [max(arms[a]["kappa_shash_score_p_value"], floor) for a in occasion_arms]
bars = ax.bar([LABEL[a] for a in occasion_arms], values, color=[COLOR[a] for a in occasion_arms])
ax.axhline(0.05, color=MUTED, linestyle="--", linewidth=1)
ax.text(-0.45, 0.07, "p = 0.05", color=MUTED, fontsize=8, ha="left")
ax.set_yscale("log")
for bar, arm in zip(bars, occasion_arms):
    p = arms[arm]["kappa_shash_score_p_value"]
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.5, "p < 1e-20" if p < floor else (f"p = {p:.1e}" if p < 0.01 else f"p = {p:.2f}"),
            ha="center", color=TEXT, fontsize=8)
style(ax, "Raw kappa-EBE Gaussianity (SHASH score test)", "", "score-test p-value (log)")
ax.set_ylim(floor / 10, 10)

# Panel 2: objective improvement and convergence.
ax = axes[0][1]
names = ["declared_shash", "declared_tukey_g_h", "lumped_declared_shash"]
identity_objective = arms["identity"]["objective"]
improvement = [identity_objective - arms[a]["objective"] for a in names]
bars = ax.bar([LABEL[a] for a in names], improvement, color=[COLOR[a] for a in names])
for bar, arm in zip(bars, names):
    tag = "converged" if arms[arm]["converged"] else f"not converged\n(grad {arms[arm]['final_gradient_norm']:.3f})"
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, tag, ha="center", color=TEXT, fontsize=8)
style(ax, "Objective improvement over the identity fit", "", "identity objective - arm objective")
ax.set_ylim(0, max(improvement) * 1.2)

# Panel 3: median CL recovery (the identifiable quantity), with the 10% tolerance the verifier uses.
ax = axes[1][0]
names = ["identity", "declared_shash", "declared_tukey_g_h", "lumped_declared_shash"]
errors = [100.0 * arms[a]["median_cl_relative_error"] if "median_cl_relative_error" in arms[a]
          else 100.0 * (arms[a]["parameters"]["CL"] / summary["truth"]["median_cl"] - 1.0) for a in names]
bars = ax.bar([LABEL[a] for a in names], errors, color=[COLOR[a] for a in names])
ax.axhspan(-10, 10, color="#4ade80", alpha=0.08)
ax.axhline(0, color=MUTED, linewidth=0.8)
for bar, err in zip(bars, errors):
    ax.text(bar.get_x() + bar.get_width() / 2, err + (0.8 if err >= 0 else -1.8), f"{err:+.1f}%", ha="center", color=TEXT, fontsize=8)
style(ax, f"Population median CL vs generator's ({summary['truth']['median_cl']:.2f})", "", "relative error (%)")
ax.tick_params(axis="x", labelsize=7)

# Panel 4: outer-loop gradient norm -- the SHASH ridge is slow, not stalled.
ax = axes[1][1]
for arm in names:
    report = json.loads((REPORTS / REPORT_FILE[arm]).read_text())
    trace = report["iterations"]
    ax.plot([t["iteration"] for t in trace], [max(t["gradient_norm"], 1e-9) for t in trace],
            color=COLOR[arm], linewidth=1.4, label=LABEL[arm])
ax.set_yscale("log")
ax.axhline(1e-5, color=MUTED, linestyle="--", linewidth=1)
ax.text(ax.get_xlim()[1], 1.4e-5, "gradient tolerance 1e-5", color=MUTED, fontsize=8, ha="right")
ax.legend(fontsize=8, facecolor=BG_CARD, edgecolor=BORDER, labelcolor=TEXT)
style(ax, "Outer-loop gradient norm", "outer iteration", "Riemannian gradient norm (log)")

fig.tight_layout(rect=(0, 0, 1, 0.96))
for extension in ("png", "svg"):
    fig.savefig(ASSETS / f"kappa-transforms-dashboard.{extension}", dpi=140, facecolor=BG_PAGE)
print(f"Wrote {ASSETS / 'kappa-transforms-dashboard.png'}")
