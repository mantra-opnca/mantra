#!/usr/bin/env python3
"""joint_laplace figures for issue #52 Stage 2.

Reads validation/iov/reports/joint_laplace_evidence.json.

Outputs:
- validation/iov/assets/joint-laplace-accuracy.png (.svg)
- validation/iov/assets/joint-laplace-recovery.png (.svg)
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

report = json.loads((REPORTS / "joint_laplace_evidence.json").read_text())

BG_PAGE = "#0b1020"
BG_CARD = "#111827"
GRID = "#243047"
TEXT = "#e5e7eb"
MUTED = "#9ca3af"
ANALYTIC = "#3987e5"
GENERIC_ODE = "#d95926"
TRUE_LINE = "#9ca3af"
RECOVERED = "#199e70"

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


# --- Figure 1: accuracy vs. sampling density, both kernels -----------------------------------
sweep = report["accuracy_vs_sampling_density"]
observations = [entry["observations"] for entry in sweep]
analytic_error = [entry["analytic"]["relative_error"] for entry in sweep]
ode_error = [entry["generic_ode"]["relative_error"] for entry in sweep]

fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.plot(
    observations,
    analytic_error,
    marker="o",
    color=ANALYTIC,
    label="one-compartment analytical",
    linewidth=2,
)
ax.plot(
    observations,
    ode_error,
    marker="s",
    color=GENERIC_ODE,
    label="generic_ode (diffsol BDF)",
    linewidth=2,
)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(observations)
ax.set_xticklabels([str(o) for o in observations])
ax.set_xlabel("observations per occasion (fixed 9h window)")
ax.set_ylabel("relative error vs. independent 2D quadrature oracle")
ax.set_title("joint_laplace accuracy as sampling density thins (RQ1, K=1)")
ax.grid(True, alpha=0.35)
ax.legend(facecolor=BG_CARD, edgecolor=GRID, labelcolor=TEXT)
for x, y in zip(observations, analytic_error):
    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), fontsize=8, color=ANALYTIC, ha="center")
for x, y in zip(observations, ode_error):
    ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, -14), fontsize=8, color=GENERIC_ODE, ha="center")
save(fig, "joint-laplace-accuracy")

# --- Figure 2: K=4 kappa recovery, analytical kernel ------------------------------------------
recovery = report["multi_occasion_recovery"]
true_kappa = recovery["true_kappa"]
recovered_kappa = recovery["recovered_kappa"]
occasions = list(range(1, len(true_kappa) + 1))

fig, ax = plt.subplots(figsize=(6.2, 4.2))
width = 0.32
ax.bar(
    [o - width / 2 for o in occasions],
    true_kappa,
    width=width,
    color=TRUE_LINE,
    label="true kappa (simulated)",
)
ax.bar(
    [o + width / 2 for o in occasions],
    recovered_kappa,
    width=width,
    color=RECOVERED,
    label="joint_laplace recovered kappa",
)
ax.axhline(0.0, color=GRID, linewidth=1)
ax.set_xticks(occasions)
ax.set_xlabel("occasion")
ax.set_ylabel("kappa_CL")
ax.set_title(
    f"joint_laplace K=4 occasion recovery (converged={recovery['converged']}, "
    f"7 obs/occasion)"
)
ax.grid(True, axis="y", alpha=0.35)
ax.legend(facecolor=BG_CARD, edgecolor=GRID, labelcolor=TEXT)
for o, (t, r) in enumerate(zip(true_kappa, recovered_kappa), start=1):
    shrink = 100 * (1 - abs(r) / abs(t))
    if t >= 0:
        y, va = max(t, r) + 0.012, "bottom"
    else:
        y, va = min(t, r) - 0.012, "top"
    ax.annotate(
        f"shrink {shrink:.0f}%",
        (o, y),
        ha="center",
        va=va,
        fontsize=8,
        color=MUTED,
    )
ax.margins(y=0.18)
save(fig, "joint-laplace-recovery")

print(f"wrote {ASSETS / 'joint-laplace-accuracy.png'} and {ASSETS / 'joint-laplace-recovery.png'}")
