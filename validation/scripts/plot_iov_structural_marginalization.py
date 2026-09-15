#!/usr/bin/env python3
"""structural_marginalization figures for issue #52 Stage 2.

Reads validation/iov/reports/structural_marginalization_evidence.json.

Outputs:
- validation/iov/assets/structural-marginalization-accuracy.png (.svg)
- validation/iov/assets/structural-marginalization-cost.png (.svg)
- validation/iov/assets/structural-marginalization-recovery.png (.svg)
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
IOV = ROOT / "validation" / "iov"
REPORTS = IOV / "reports"
ASSETS = IOV / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

report = json.loads((REPORTS / "structural_marginalization_evidence.json").read_text())

BG_PAGE = "#0b1020"
BG_CARD = "#111827"
GRID = "#243047"
TEXT = "#e5e7eb"
MUTED = "#9ca3af"
ORACLE = "#3987e5"
JOINT = "#d95926"
TRUE_LINE = "#9ca3af"
RECOVERED = "#199e70"
FULL_DIM = "#d95926"
REDUCED_DIM = "#199e70"

plt.rcParams.update(
    {
        "figure.facecolor": BG_PAGE,
        "axes.facecolor": BG_CARD,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.size": 10,
        "grid.color": GRID,
    }
)


def save(fig, name):
    fig.savefig(ASSETS / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(ASSETS / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


# --- Figure 1: accuracy vs. sampling density, and agreement with joint_laplace --------------
sweep = report["accuracy_vs_sampling_density"]
observations = [entry["observations"] for entry in sweep]
oracle_error = [entry["relative_error"] for entry in sweep]
joint_agreement = [entry["joint_laplace_relative_agreement"] for entry in sweep]

fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(
    observations,
    oracle_error,
    marker="o",
    color=ORACLE,
    label="vs. independent 2D quadrature oracle",
    linewidth=2,
)
ax.plot(
    observations,
    joint_agreement,
    marker="s",
    color=JOINT,
    label="vs. joint_laplace (full, untruncated) laplace_nll",
    linewidth=2,
)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(observations)
ax.set_xticklabels([str(o) for o in observations])
ax.set_xlabel("observations on the informative occasion (fixed 9h window)")
ax.set_ylabel("relative error / agreement")
ax.set_title("structural_marginalization accuracy (RQ1, K=2, one group marginalized)")
ax.grid(True, alpha=0.35)
ax.legend(facecolor=BG_CARD, edgecolor=GRID, labelcolor=TEXT)
for x, y in zip(observations, oracle_error):
    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), fontsize=8, color=ORACLE, ha="center")
for x, y in zip(observations, joint_agreement):
    ax.annotate(
        f"{y:.1e}", (x, y), textcoords="offset points", xytext=(0, -14), fontsize=8, color=JOINT, ha="center"
    )
save(fig, "structural-marginalization-accuracy")

# --- Figure 2: dimensionality reduction as trailing non-informative groups grow --------------
cost = report["dimensionality_reduction_vs_trailing_groups"]
trailing = [entry["trailing_non_informative_occasions"] for entry in cost]
reduced_dim = [entry["reduced_latent_dimension"] for entry in cost]
full_dim = [entry["full_latent_dimension"] for entry in cost]

fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(trailing, full_dim, marker="s", color=FULL_DIM, label="joint_laplace latent width (q + Kr)", linewidth=2)
ax.plot(
    trailing,
    reduced_dim,
    marker="o",
    color=REDUCED_DIM,
    label="structural_marginalization latent width (q + K'r)",
    linewidth=2,
)
ax.set_xticks(trailing)
ax.set_xlabel("trailing non-informative occasions appended")
ax.set_ylabel("Newton search latent dimension")
ax.set_title("structural_marginalization's cost axis: dimensionality held flat")
ax.grid(True, alpha=0.35)
ax.legend(facecolor=BG_CARD, edgecolor=GRID, labelcolor=TEXT)
for x, y in zip(trailing, full_dim):
    ax.annotate(str(y), (x, y), textcoords="offset points", xytext=(0, 8), fontsize=8, color=FULL_DIM, ha="center")
for x, y in zip(trailing, reduced_dim):
    ax.annotate(str(y), (x, y), textcoords="offset points", xytext=(0, -14), fontsize=8, color=REDUCED_DIM, ha="center")
save(fig, "structural-marginalization-cost")

# --- Figure 3: K=4 recovery with two marginalized occasions -----------------------------------
recovery = report["multi_group_recovery"]
true_kappa = recovery["true_kappa"]
recovered_kappa = recovery["recovered_kappa"]
occasions = list(range(1, len(true_kappa) + 1))

fig, ax = plt.subplots(figsize=(6.2, 4.2))
width = 0.32
ax.bar([o - width / 2 for o in occasions], true_kappa, width=width, color=TRUE_LINE, label="true kappa (simulated)")
ax.bar(
    [o + width / 2 for o in occasions],
    recovered_kappa,
    width=width,
    color=RECOVERED,
    label="structural_marginalization recovered kappa",
)
ax.axhline(0.0, color=GRID, linewidth=1)
ax.set_xticks(occasions)
ax.set_xlabel("informative occasion")
ax.set_ylabel("kappa_CL")
marginalized = recovery["marginalized_group_labels"]
ax.set_title(
    f"K=4 recovery, occasions {marginalized} marginalized "
    f"(converged={recovery['converged']}, dim {recovery['reduced_latent_dimension']} of "
    f"{recovery['full_latent_dimension']})"
)
ax.grid(True, axis="y", alpha=0.35)
ax.legend(facecolor=BG_CARD, edgecolor=GRID, labelcolor=TEXT)
for o, (t, r) in enumerate(zip(true_kappa, recovered_kappa), start=1):
    shrink = 100 * (1 - abs(r) / abs(t))
    if t >= 0:
        y, va = max(t, r) + 0.012, "bottom"
    else:
        y, va = min(t, r) - 0.012, "top"
    ax.annotate(f"shrink {shrink:.0f}%", (o, y), ha="center", va=va, fontsize=8, color=MUTED)
ax.margins(y=0.18)
save(fig, "structural-marginalization-recovery")

print(
    f"wrote {ASSETS / 'structural-marginalization-accuracy.png'}, "
    f"{ASSETS / 'structural-marginalization-cost.png'}, and "
    f"{ASSETS / 'structural-marginalization-recovery.png'}"
)
