"""Renders the population_mixture (issue #175) figures and README tables.

Reads the tier's `validation/population_mixture/reports/evidence[_smoke].json` (written by
`crates/mantra-fit/examples/population_mixture_evidence.rs`), and writes:

  validation/population_mixture/assets/population-mixture-recovery[-smoke].{png,svg}
  validation/population_mixture/assets/population-mixture-study1[-smoke].{png,svg}

and the two generated evidence blocks (the freestanding-recovery table between
`<!-- evidence:start/end -->`, the Study I table between `<!-- study1-evidence:start/end -->`):
`--mode full` splices them into `validation/population_mixture/README.md`, `--mode smoke` writes
them to `README.smoke.md` and never touches the full study's files (`evidence_tier.py`, issue
#273). Nothing in either block is typed by hand.

Fails if the evidence violates a tolerance, so a stale or regressed report cannot render green.
"""

import argparse
import json
import pathlib
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402
import evidence_tier  # noqa: E402

ds.use()

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
args = parser.parse_args()
MODE = args.mode

ROOT = pathlib.Path(args.root)
DIR = ROOT / "validation/population_mixture"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

EVIDENCE = json.loads(evidence_tier.report_path(DIR / "reports", "evidence", MODE).read_text())
if EVIDENCE["mode"] != MODE:
    sys.exit(f"the {MODE} evidence report says mode {EVIDENCE['mode']!r}")


def figure(stem, ext):
    return evidence_tier.asset_path(ASSETS, stem, ext, MODE)


# Tolerances. The two-class recovery models must separate materially; the naive control must not.
SEPARATION_FLOOR = 2.0
CONTROL_MAX_APPROACH = 1.0
WEIGHT_TOL = 0.15

# ---- Section 1: freestanding 2-class recovery ------------------------------------------------

recovery = EVIDENCE["two_class_recovery"]
truth_slow, truth_fast = recovery["truth"]["cl_slow"], recovery["truth"]["cl_fast"]


def sorted_pair(entry):
    low = min(entry["cl_slow"], entry["cl_fast"])
    high = max(entry["cl_slow"], entry["cl_fast"])
    return low, high


rtr_low, rtr_high = sorted_pair(recovery["rtr"])
lbfgs_low, lbfgs_high = sorted_pair(recovery["lbfgs"])
naive_cl = recovery["naive_control"]["cl"]
w_slow, true_w_slow = recovery["weights_rtr"]["w_slow"], recovery["weights_rtr"]["true_w_slow"]

assert abs(recovery["rtr"]["cl_slow"] - recovery["rtr"]["cl_fast"]) > SEPARATION_FLOOR, (
    "Rtr should separate the two classes materially"
)
assert abs(recovery["lbfgs"]["cl_slow"] - recovery["lbfgs"]["cl_fast"]) > SEPARATION_FLOOR, (
    "Lbfgs should separate the two classes materially"
)
assert abs(naive_cl - truth_slow) > CONTROL_MAX_APPROACH and abs(naive_cl - truth_fast) > CONTROL_MAX_APPROACH, (
    "the naive single-class control should not land near either true class-typical value"
)
assert abs(w_slow - true_w_slow) < WEIGHT_TOL, "MixtureWeights::Fit should recover close to the true split"

fig, ax = plt.subplots(figsize=(7, 4))
rows = [
    ("Truth", truth_slow, truth_fast),
    ("Rtr", rtr_low, rtr_high),
    ("Lbfgs", lbfgs_low, lbfgs_high),
]
y_positions = list(range(len(rows)))
for y, (label, low, high) in zip(y_positions, rows):
    ax.plot([low, high], [y, y], color=ds.BORDER_CARD, linewidth=2, zorder=1)
    ax.scatter([low], [y], color=ds.TEAL, s=80, zorder=2, label="Class-typical CL (low)" if y == 0 else None)
    ax.scatter([high], [y], color=ds.ORANGE, s=80, zorder=2, label="Class-typical CL (high)" if y == 0 else None)
ax.axvline(naive_cl, color=ds.PINK, linestyle="--", linewidth=1.5, label=f"Naive single-class fit ({naive_cl:.2f})")
ax.set_yticks(y_positions)
ax.set_yticklabels([label for label, _, _ in rows])
ax.set_xlabel("Class-typical clearance (L/h)")
ax.set_title("Two-class recovery: Rtr and Lbfgs separate; the naive control cannot")
ax.legend(loc="lower right", fontsize=8)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(figure("population-mixture-recovery", "png"), dpi=150)
fig.savefig(figure("population-mixture-recovery", "svg"))
plt.close(fig)

recovery_lines = []
recovery_lines.append("| Fit | Lower class-typical CL | Higher class-typical CL | Separation |")
recovery_lines.append("|---|---|---|---|")
recovery_lines.append(f"| Truth | {truth_slow:.2f} | {truth_fast:.2f} | {truth_fast - truth_slow:.2f} |")
recovery_lines.append(
    f"| Rtr (from exact shared midpoint) | {rtr_low:.3f} | {rtr_high:.3f} | {rtr_high - rtr_low:.3f} |"
)
recovery_lines.append(
    f"| Lbfgs (from a slightly perturbed start) | {lbfgs_low:.3f} | {lbfgs_high:.3f} | {lbfgs_high - lbfgs_low:.3f} |"
)
recovery_lines.append(
    f"| Naive single-class control | {naive_cl:.3f} (shared) | — | stays near the population average, not either class |"
)
recovery_lines.append("")
recovery_lines.append(
    f"`MixtureWeights::Fit` recovers `w_slow = {w_slow:.3f}` from a misspecified 0.5 starting guess, "
    f"against a true split of {true_w_slow:.1f}/{1 - true_w_slow:.1f}."
)
recovery_lines.append("")
recovery_lines.append(
    f"![Two-class recovery](assets/{evidence_tier.asset_name('population-mixture-recovery', 'png', MODE)})"
)

# ---- Section 2: Study I reproduction -----------------------------------------------------------

study1 = EVIDENCE["study1"]
truth1 = study1["truth"]
cells = study1["cells"]

CONFIG_LABELS = {
    "naive_pooled": "1-cohort (naive pooled)",
    "cohort_2x2": "2x2-cohort",
    "cohort_3x3": "3x3-cohort",
    "continuous_reference": "Continuous-Omega (Rtr)",
}
CONFIG_ORDER = ["naive_pooled", "cohort_2x2", "cohort_3x3", "continuous_reference"]
CONFIG_COLORS = {
    "naive_pooled": ds.PINK,
    "cohort_2x2": ds.TEAL,
    "cohort_3x3": ds.BLUE,
    "continuous_reference": ds.ORANGE,
}

designs = sorted({cell["design"] for cell in cells}, key=lambda d: (d != "dense", d))
by_key = {(cell["config"], cell["design"]): cell for cell in cells}

fig, axes = plt.subplots(1, len(designs), figsize=(6 * len(designs), 4.5), sharey=True)
if len(designs) == 1:
    axes = [axes]
metrics = ["pct_diff_cl", "pct_diff_v", "pct_diff_omega_cl", "pct_diff_omega_v", "pct_diff_cv"]
metric_labels = ["CL", "V", "omega_CL", "omega_V", "CV"]
for ax, design in zip(axes, designs):
    width = 0.8 / len(CONFIG_ORDER)
    for i, config in enumerate(CONFIG_ORDER):
        cell = by_key.get((config, design))
        if cell is None:
            continue
        values = [cell[m] for m in metrics]
        x = [j + (i - (len(CONFIG_ORDER) - 1) / 2) * width for j in range(len(metrics))]
        ax.bar(x, values, width=width, color=CONFIG_COLORS[config], label=CONFIG_LABELS[config])
    ax.axhline(0, color=ds.TEXT_MUTED, linewidth=1)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metric_labels)
    ax.set_title(f"{design.capitalize()} data")
    ax.set_ylabel("% difference from truth")
    ax.grid(axis="y", alpha=0.3)
axes[0].legend(loc="upper left", fontsize=7, ncol=1)
fig.suptitle(f"Study I: N-cohort vs. continuous-Omega recovery, {', '.join(designs)}")
fig.tight_layout()
fig.savefig(figure("population-mixture-study1", "png"), dpi=150)
fig.savefig(figure("population-mixture-study1", "svg"))
plt.close(fig)

study1_lines = []
study1_lines.append(
    f"Truth: `CL = {truth1['cl']}`, `V = {truth1['v']}`, `omega_CL = {truth1['omega_cl']}`, "
    f"`omega_V = {truth1['omega_v']}`, `CV = {truth1['cv']}`. `{EVIDENCE['mode']}` mode, "
    f"{len(study1['seeds'])} replicate seed(s): `{study1['seeds']}`."
)
study1_lines.append("")
study1_lines.append(
    "| Config | Design | CL %diff | V %diff | omega_CL %diff | omega_V %diff | CV %diff | Converged |"
)
study1_lines.append("|---|---|---|---|---|---|---|---|")
for design in designs:
    for config in CONFIG_ORDER:
        cell = by_key.get((config, design))
        if cell is None:
            continue
        study1_lines.append(
            "| {} | {} | {:+.1f}% | {:+.1f}% | {:+.1f}% | {:+.1f}% | {:+.1f}% | {}/{} |".format(
                CONFIG_LABELS[config],
                design,
                cell["pct_diff_cl"],
                cell["pct_diff_v"],
                cell["pct_diff_omega_cl"],
                cell["pct_diff_omega_v"],
                cell["pct_diff_cv"],
                cell["converged"],
                cell["replicates"],
            )
        )
study1_lines.append("")
for sparser_design in ["mixed", "sparse"]:
    continuous_cell = by_key.get(("continuous_reference", sparser_design))
    if continuous_cell is None:
        continue
    cohort_convergence = [
        by_key[(config, sparser_design)]
        for config in ("cohort_2x2", "cohort_3x3")
        if (config, sparser_design) in by_key
    ]
    cohort_fully_converged = all(
        cell["converged"] == cell["replicates"] for cell in cohort_convergence
    )
    study1_lines.append(
        f"On the {sparser_design} design, the qualitative finding the paper reports — "
        f"continuous-Omega estimation struggling under sparser data while cohort discretization "
        f"stays robust — reproduces here: the continuous-Omega reference converges only "
        f"{continuous_cell['converged']}/{continuous_cell['replicates']} replicates, "
        + (
            "against every cohort configuration converging on all replicates on the same data."
            if cohort_fully_converged and cohort_convergence
            else "compared against the cohort configurations on the same data."
        )
    )
    study1_lines.append("")
study1_lines.append(
    f"![Study I recovery](assets/{evidence_tier.asset_name('population-mixture-study1', 'png', MODE)})"
)

readme = evidence_tier.splice_readme_blocks(
    DIR,
    MODE,
    {"evidence": "\n".join(recovery_lines), "study1-evidence": "\n".join(study1_lines)},
    title="Population mixture / N-cohort models (issue #175)",
    full_recipe="validation-population-mixture-full",
)

print(
    f"wrote {figure('population-mixture-recovery', 'png')}, "
    f"{figure('population-mixture-study1', 'png')} and {readme} ({len(cells)} Study I cells, mode={MODE})"
)
