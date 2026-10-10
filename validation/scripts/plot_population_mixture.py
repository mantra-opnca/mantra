"""Renders the population_mixture (issue #175) figures and README tables.

Reads the tier's `validation/population_mixture/reports/evidence[_smoke].json` (written by
`crates/mantra-fit/examples/population_mixture_evidence.rs`) and the recorded history of the naive
control, `reports/issue272_bisect.json` (`validation/scripts/issue272_bisect.sh`), and writes:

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


# Tolerances, declared before the run. The two-class recovery models must separate materially.
SEPARATION_FLOOR = 2.0
WEIGHT_TOL = 0.15
# The naive control (issue #272) must do what one log-normal clearance over two balanced classes
# does: converge on the default optimizer, at the classes' geometric mean, with the class gap in
# the ETA_CL variance. "Not near either class" alone is satisfied by a fit that never leaves its
# start (5.0) and by the two points this control stalled at before the fix (4.47, 4.87); 0.1 around
# the geometric mean excludes all three. The same numbers are in the heavy test's support module.
CONTROL_CL_TOLERANCE = 0.1
CONTROL_OMEGA_CL_RELATIVE_TOLERANCE = 0.1
# The two-class fit must explain the data better than the control by far more than one parameter.
CONTROL_OBJECTIVE_MARGIN = 1.0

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
assert abs(w_slow - true_w_slow) < WEIGHT_TOL, "MixtureWeights::Fit should recover close to the true split"

control = recovery["naive_control"]
control_fit = control["fit"]
assert (control["cl_tolerance"], control["omega_cl_relative_tolerance"]) == (
    CONTROL_CL_TOLERANCE,
    CONTROL_OMEGA_CL_RELATIVE_TOLERANCE,
), "the control's tolerances here and in tests/support/population_mixture.rs must be the same numbers"
control_problems = []
if not control["converged"]:
    control_problems.append(f"the control did not converge ({control_fit['termination']})")
if abs(naive_cl - control["expected_cl"]) >= CONTROL_CL_TOLERANCE:
    control_problems.append(f"control CL {naive_cl:.3f} is not within {CONTROL_CL_TOLERANCE} of {control['expected_cl']}")
if abs(control_fit["omega_cl"] / control["expected_omega_cl"] - 1) >= CONTROL_OMEGA_CL_RELATIVE_TOLERANCE:
    control_problems.append(
        f"control ETA_CL variance {control_fit['omega_cl']:.3f} is not within "
        f"{CONTROL_OMEGA_CL_RELATIVE_TOLERANCE:.0%} of {control['expected_omega_cl']:.3f}"
    )
if not recovery["rtr"]["fit"]["objective"] < control_fit["objective"] - CONTROL_OBJECTIVE_MARGIN:
    control_problems.append("the two-class Rtr fit's objective is not below the control's")
if not any("Omega is near-singular" in line for line in control_fit["boundary_diagnostics"]):
    control_problems.append("the control's result no longer reports its nearly singular Omega")

fig, ax = plt.subplots(figsize=(7, 4.6))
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
ax.axvline(control["expected_cl"], color=ds.TEXT_MUTED, linestyle=":", linewidth=1.2, label=f"Geometric mean of the classes ({control['expected_cl']:.2f})")
# Below the axes: inside them a four-entry legend covers a row's point.
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)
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
    f"| Naive single-class control | {naive_cl:.3f} (shared) | — | none: one clearance, at the classes' "
    f"geometric mean ({control['expected_cl']:.2f}) |"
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

# How each of those fits ended (issue #272): read off the fit result, never asserted to be converged.
TERMINATION = {
    "gradient_tolerance": "gradient tolerance",
    "objective_plateau": "objective plateau",
    "objective_resolution": "objective resolution",
    "trust_region_collapsed": "trust region collapsed",
    "iteration_budget": "iteration budget",
    "stopped": "stopped",
}
ENDINGS = [
    ("Rtr, two-class", recovery["rtr"]["fit"]),
    ("Lbfgs, two-class", recovery["lbfgs"]["fit"]),
    ("Rtr, fitted weights", recovery["weights_rtr"]["fit"]),
    ("Rtr, naive single-class control", control_fit),
]
recovery_lines.append("")
recovery_lines.append(
    "| Fit | Converged | Ended on | Iterations | Rejected steps | Objective | Final gradient norm | "
    "Smallest Omega eigenvalue |"
)
recovery_lines.append("|---|---|---|---:|---:|---:|---:|---:|")
for label, fit in ENDINGS:
    recovery_lines.append(
        f"| {label} | {'yes' if fit['converged'] else 'no'} | {TERMINATION[fit['termination']]} | "
        f"{fit['iterations']} of {fit['max_iterations']} | {fit['rejected_steps']} | {fit['objective']:.3f} | "
        f"{fit['final_gradient_norm']:.1e} | {fit['omega_min_eigenvalue']:.1e} |"
    )
recovery_lines.append("")
recovery_lines.append(
    f"Declared in the script before the run, for the control: it converges on the default `Rtr`; its `CL` is "
    f"within `{CONTROL_CL_TOLERANCE}` of the classes' geometric mean `{control['expected_cl']:.2f}` (its start, "
    f"`{control['start_cl']:.1f}`, is not); its `ETA_CL` variance is within "
    f"`{CONTROL_OMEGA_CL_RELATIVE_TOLERANCE:.0%}` of `(ln 2)^2 = {control['expected_omega_cl']:.3f}`; the "
    f"two-class `Rtr` fit's objective is more than `{CONTROL_OBJECTIVE_MARGIN:g}` below the control's; and the "
    f"control's result reports its nearly singular Omega."
)
recovery_lines.append("")
recovery_lines.append(
    f"Result: **{'passed' if not control_problems else 'FAILED'}**"
    + ("" if not control_problems else ": " + "; ".join(control_problems))
    + f" (control `CL = {naive_cl:.3f}`, `ETA_CL` variance `{control_fit['omega_cl']:.3f}`, objective "
    f"`{control_fit['objective']:.3f}` against the two-class fit's `{recovery['rtr']['fit']['objective']:.3f}`)."
)

# The control's recorded history (issue #272): which commits changed its outcome.
BISECT = json.loads((DIR / "reports" / "issue272_bisect.json").read_text())
recovery_lines.append("")
recovery_lines.append("| Commit | Date | Commits after the first | Control CL | Converged | Iterations | Objective |")
recovery_lines.append("|---|---|---:|---:|---|---:|---:|")
for row in BISECT["commits"]:
    recovery_lines.append(
        f"| `{row['commit']}` | {row['date']} | {row['commits_after_first']} | {row['cl']:.4f} | "
        f"{'yes' if row['converged'] else 'no'} | {row['iterations']} | {row['objective']:.4f} |"
    )
recovery_lines.append(
    f"| working tree | | | {naive_cl:.4f} | {'yes' if control['converged'] else 'no'} | "
    f"{control_fit['iterations']} | {control_fit['objective']:.4f} |"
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
if control_problems:
    sys.exit("naive control gate FAILED: " + "; ".join(control_problems))
