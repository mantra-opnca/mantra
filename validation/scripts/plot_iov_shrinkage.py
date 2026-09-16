#!/usr/bin/env python3
"""Shrinkage/EBE diagnostic evidence for issue #52 Stage 3, toward Decision Gate 2.

Usage: plot_iov_shrinkage.py ROOT --mode smoke|full

Reads validation/iov/reports/shrinkage_{mode}.json.

Outputs (each .png and .svg) under validation/iov/assets/:
- shrinkage-threshold-sweep-{mode}.png   Pooled's provenance-filtered vs. naive unfiltered
                                          shrinkage across the screening threshold sweep
- shrinkage-placement-{mode}.png         posterior-variance shrinkage, coupled vs. decoupled
                                          kappa placement (issue #52 Stage 2 RQ3)
- shrinkage-recovery-{mode}.png          IOV-rich design: reported posterior variance against
                                          actual recovery error against the known kappa draws
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?", default=".")
parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
args = parser.parse_args()

ROOT = pathlib.Path(args.root).resolve()
IOV = ROOT / "validation" / "iov"
ASSETS = IOV / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
report = json.loads((IOV / "reports" / f"shrinkage_{args.mode}.json").read_text())
designs = report["designs"]

BG_PAGE = "#0b1020"
BG_CARD = "#111827"
GRID = "#243047"
TEXT = "#e5e7eb"
MUTED = "#9ca3af"
FILTERED = "#199e70"
NAIVE = "#e0559b"
COUPLED = "#3987e5"
DECOUPLED = "#f2a341"


def new_axes(figsize=(7.5, 5.0)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=BG_PAGE)
    ax.set_facecolor(BG_CARD)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(colors=TEXT)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    return fig, ax


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ASSETS / f"{name}.png", dpi=150, facecolor=BG_PAGE)
    fig.savefig(ASSETS / f"{name}.svg", facecolor=BG_PAGE)
    plt.close(fig)


# --- Threshold sweep -----------------------------------------------------------------------------

sweep = designs["threshold_sweep"]["sweep"]
thresholds = [row["threshold"] for row in sweep]
filtered = [row["filtered_sd_shrinkage_percent"] for row in sweep]
naive = [row["naive_unfiltered_sd_shrinkage_percent"] for row in sweep]

fig, ax = new_axes()
ax.plot(thresholds, filtered, "o-", color=FILTERED, label="Pooled (provenance-filtered)")
ax.plot(thresholds, naive, "s--", color=NAIVE, label="naive (unfiltered)")
ax.set_xscale("log")
ax.set_xlabel("RelativeInformation screening threshold")
ax.set_ylabel("SD shrinkage (%)")
ax.set_title("Threshold sweep: filtered vs. naive pooled shrinkage")
legend = ax.legend(facecolor=BG_CARD, edgecolor=GRID)
for text in legend.get_texts():
    text.set_color(TEXT)
save(fig, f"shrinkage-threshold-sweep-{args.mode}")

# --- Coupled vs. decoupled placement --------------------------------------------------------------

placements = designs["coupled_vs_decoupled"]["placements"]
coupled = placements["kappa_on_cl"]["candidates"]["posterior_variance"]["kappa_shrinkage"][0]
decoupled = placements["kappa_on_v"]["candidates"]["posterior_variance"]["kappa_shrinkage"][0]

fig, ax = new_axes(figsize=(5.5, 5.0))
values = [
    coupled["mean_individual_shrinkage_percent"],
    decoupled["mean_individual_shrinkage_percent"],
]
bars = ax.bar(["kappa on CL\n(coupled)", "kappa on V\n(decoupled)"], values, color=[COUPLED, DECOUPLED])
for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1.0,
        f"{value:.1f}%",
        ha="center",
        color=TEXT,
    )
ax.set_ylabel("Posterior-variance mean individual shrinkage (%)")
ax.set_title("Placement contrast (issue #52 Stage 2 RQ3)")
save(fig, f"shrinkage-placement-{args.mode}")

# --- IOV-rich recovery -----------------------------------------------------------------------------

recovery = designs["iov_rich"]["recovery"]
posterior_variance = [entry["posterior_variance"] for entry in recovery]
squared_error = [entry["squared_error"] for entry in recovery]

fig, ax = new_axes()
ax.scatter(posterior_variance, squared_error, color=FILTERED, alpha=0.6, s=18)
ax.set_xlabel("Reported posterior variance")
ax.set_ylabel("Actual squared recovery error")
ax.set_yscale("log")
ax.set_title(f"IOV-rich design: posterior variance vs. recovery error (n={len(recovery)})")
save(fig, f"shrinkage-recovery-{args.mode}")

print(f"wrote plots for mode={args.mode} under {ASSETS}")
