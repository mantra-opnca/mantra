"""Renders the issue #81 Stage 2a phase 6 figure and README tables.

Usage: plot_nested_period_recovery.py ROOT --mode smoke|full

Reads `validation/nested_random_effects/reports/period_recovery_evidence_{mode}.json` (written by
`crates/mantra-fit/examples/nested_period_recovery_evidence.rs --mode {mode}`) and, in `--mode
full` only, writes:

  validation/nested_random_effects/assets/period-recovery.{png,svg}

and splices the generated evidence block into `validation/nested_random_effects/README.md`.
Nothing in that block is typed by hand. `--mode smoke` (the default, and what `just validation`
runs inline) only checks basic sanity on the fast smoke slice — it never touches the figure or the
README, so the every-commit smoke run can never clobber the canonical evidence `just
nested-period-recovery-full` produces, mirroring `plot_iov_variance_components.py`'s own per-mode
file convention.

Fails if the evidence violates a tolerance, so a stale or regressed report cannot render green.
"""

import argparse
import json
import pathlib
import re

import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("root", nargs="?", default=".")
parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
args = parser.parse_args()

import sys  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dashboard_style as ds  # noqa: E402

ds.use()

ROOT = pathlib.Path(args.root)
DIR = ROOT / "validation/nested_random_effects"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

EVIDENCE = json.loads((DIR / f"reports/period_recovery_evidence_{args.mode}.json").read_text())

# Tolerances. The true model must recover; the naive 2-tier-collapsed control must be more biased
# on the same data. The exact-linear control must agree with the independent dense Gaussian
# marginal near floating-point precision, and the design matrix it is built from must match the
# kernel. The 3D oracle gap is Laplace's own documented bias (issue #52), not zero.
RECOVERY_TOL = 0.30
EXACT_NLL_TOL = 1e-4
EXACT_DESIGN_TOL = 1e-6
ORACLE_GAP_TOL = 1.0


def pct(value):
    return f"{100.0 * value:+.1f}%"


def sci(value):
    return "0" if value == 0 else f"{value:.1e}"


# ---- checks ------------------------------------------------------------------------------------

recovery = EVIDENCE["recovery"]
truth_row, naive_row = recovery[0], recovery[1]
assert not truth_row["control"] and naive_row["control"], "recovery[0] must be the true model, recovery[1] the naive control"
for row in recovery:
    assert row["converged"] == row["fits"], (
        f"{row['label']}: only {row['converged']}/{row['fits']} fits converged"
    )
assert abs(truth_row["sigma_relative_error"]) < RECOVERY_TOL, (
    f"true model: sigma recovered to {pct(truth_row['sigma_relative_error'])}, outside {RECOVERY_TOL:.0%}"
)
assert abs(truth_row["sigma_relative_error"]) < abs(naive_row["sigma_relative_error"]), (
    "the true 3-tier model must be closer to the truth than the naive 2-tier-collapsed control on "
    "the same data, but true="
    f"{pct(truth_row['sigma_relative_error'])} naive={pct(naive_row['sigma_relative_error'])}"
)

exact = EVIDENCE["exact_control"]
assert exact["max_design_matrix_mismatch"] < EXACT_DESIGN_TOL, (
    f"exact-control design matrix vs kernel: {exact['max_design_matrix_mismatch']}"
)
assert exact["max_abs_difference"] < EXACT_NLL_TOL, (
    f"joint_laplace vs the exact dense Gaussian marginal on a model linear in eta/kappa/rho: "
    f"{exact['max_abs_difference']} nats"
)

oracle = EVIDENCE["oracle_3d"]
worst_gap = max(abs(row["laplace_minus_oracle"]) for row in oracle["rows"])
assert worst_gap < ORACLE_GAP_TOL, f"joint_laplace vs the 3D quadrature oracle: {worst_gap} nats"

if args.mode != "full":
    print(
        f"smoke slice sane ({len(recovery)} recovery rows, "
        f"exact-control {sci(exact['max_abs_difference'])} nats, oracle gap {sci(worst_gap)} nats); "
        "figure and README untouched (run --mode full to render those)"
    )
    raise SystemExit(0)

# ---- figure: recovery scatter + oracle gap ------------------------------------------------------

fig, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.2))

truth_sigma = EVIDENCE["truth"]["sigma_add"]
labels = [row["label"] for row in recovery]
for index, row in enumerate(recovery):
    colour = ds.PINK if row["control"] else ds.TEAL
    estimates = row["sigma_estimates"]
    left.scatter(estimates, [index] * len(estimates), s=48, color=colour, alpha=0.8, zorder=3, edgecolors="none")
    left.scatter([row["sigma_median"]], [index], s=160, marker="|", color=colour, linewidths=2.4, zorder=4)
    left.annotate(
        pct(row["sigma_relative_error"]),
        (row["sigma_median"], index),
        textcoords="offset points",
        xytext=(0, 13),
        ha="center",
        fontsize=9,
        color=colour,
    )
left.axvline(truth_sigma, color=ds.ORANGE, lw=1.6, ls="--", label=f"truth = {truth_sigma:g}")
left.set_yticks(list(range(len(recovery))))
left.set_yticklabels(labels, fontsize=9)
left.set_ylim(len(recovery) - 0.5, -0.85)
left.set_xlabel(r"estimated residual SD  $\sigma_{\mathrm{add}}$")
left.set_title("Recovery: true 3-tier model vs.\nnaive 2-tier-collapsed control", fontsize=10)
left.legend(loc="lower right", fontsize=8)
left.grid(True, axis="x", alpha=0.3)

rows = oracle["rows"]
positions = range(len(rows))
gaps = [row["laplace_minus_oracle"] for row in rows]
tick_labels = [f"ω={row['omega']:g}\nπ={row['pi']:g}\nρ={row['rho']:g}" for row in rows]
colours = [ds.TEAL if gap >= 0 else ds.BLUE for gap in gaps]
right.bar(positions, gaps, color=colours, width=0.55, zorder=3)
right.axhline(0.0, color=ds.TEXT_MUTED, lw=1.0)
right.set_xticks(list(positions))
right.set_xticklabels(tick_labels, fontsize=7.5)
right.set_ylabel("joint_laplace − 3D oracle (nats)")
right.set_title(
    "3D oracle gap: one eta, K=1 occasion,\nM=1 nested period group", fontsize=10
)
right.grid(True, axis="y", alpha=0.3)

fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"period-recovery.{ext}", dpi=140)
plt.close(fig)

# ---- the README block ---------------------------------------------------------------------------

lines = []
lines.append("### Phase 6: recovery, independent oracle, naive 2-tier-collapsed control")
lines.append("")
lines.append(
    "A genuine 3-tier model (`CL_i = CL * exp(ETA_CL + KAPPA_CL + KAPPA_PERIOD)`, `every_nth: 2` "
    "occasion boundaries nesting an every-dose period block, matching `occasion_fit.rs`'s own "
    "`period_iov_plan`/`PERIOD_TRUTH` fixture) is simulated through the real production kernel and "
    f"fitted through `fit_trust_region_occasion_experimental` — the sole production entry point "
    f"for occasion/period-level fitting — from a start off on every parameter. The naive control "
    "is the same likelihood a modeller reaches for having only ever declared `Omega`/`Pi`: the "
    "`KAPPA_PERIOD` random effect and its `period`-level block removed entirely, fitted to the "
    "*same* data."
)
lines.append("")
lines.append("| model | $CL$ (truth {:g}) | rel. err | $\\sigma$ (truth {:g}) | rel. err | converged | max ‖grad‖ |".format(
    EVIDENCE["truth"]["cl"], truth_sigma
))
lines.append("|---|--:|--:|--:|--:|:-:|--:|")
for row in recovery:
    name = f"**{row['label']}**" if row["control"] else f"`{row['label']}`"
    lines.append(
        "| {} | {:.3f} | {} | {:.4f} | {} | {}/{} | {} |".format(
            name,
            row["cl_median"],
            pct(row["cl_relative_error"]),
            row["sigma_median"],
            pct(row["sigma_relative_error"]),
            row["converged"],
            row["fits"],
            sci(row["max_final_gradient_norm"]),
        )
    )
lines.append("")
lines.append(
    "The naive 2-tier-collapsed model has nowhere for the period tier's variance to go but the "
    "shared residual `SIGMA_ADD`, and it is measurably more biased there than the true model on "
    "*exactly the same simulated cohort* — the operational point of a naive control, not merely "
    "that the true model runs."
)
lines.append("")
lines.append("![Recovery and 3D oracle gap](assets/period-recovery.png)")
lines.append("")
lines.append("### The exact control: a model linear in eta, kappa and rho")
lines.append("")
lines.append(
    "`dA/dt = RATE + ETA_RATE + KAPPA_RATE + KAPPA_PERIOD` (a `generic_ode` ramp, additive error, "
    "the direct sibling of issue #52's own `linear_ramp_plan`/`linear_control`, one tier deeper) "
    "makes the marginal likelihood exactly Gaussian regardless of dimension, so `joint_laplace` "
    "must equal the independent dense Gaussian marginal "
    "(`mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik`, factored by "
    "Gaussian elimination with partial pivoting, algorithmically independent of the production "
    "Cholesky-based Laplace path). Over "
    f"{len(exact['points'])} `(omega, pi, rho)` points the production value matches to "
    f"{sci(exact['max_abs_difference'])} nats, and the hand-built design matrix used to build the "
    f"oracle's `Z`/`G` inputs matches the kernel's own sensitivities to "
    f"{sci(exact['max_design_matrix_mismatch'])}."
)
lines.append("")
lines.append("### The 3D quadrature oracle: one eta, K=1 occasion, M=1 nested period group")
lines.append("")
lines.append(
    "The smallest genuinely-3-scalar nonlinear case (a single subject, one dose, so `every_nth: 2` "
    "never opens a second occasion and the period's own every-dose trigger produces exactly one "
    "period group coinciding with it) is the direct analogue of issue #52's own K=2 \"smallest "
    "oracle that covers one eta plus two kappa\" section "
    "(`reference_marginal_loglik_3d`), one tier deeper: this is a value-agreement check on whether "
    "the production period-aware Laplace kernel marginalizes the third tier correctly, not an "
    "identifiability check (the richer, non-coincident recovery design above is what tests that). "
    f"Over {len(rows)} `(omega, pi, rho)` points, `joint_laplace` sits above the exact marginal by "
    f"up to {sci(worst_gap)} nats — the same direction and rough scale as issue #52's own "
    "documented Laplace variance-component bias, one tier deeper, not a defect."
)
lines.append("")

block = "<!-- evidence:start -->\n" + "\n".join(lines) + "\n<!-- evidence:end -->"
readme = DIR / "README.md"
text = readme.read_text()
if "<!-- evidence:start -->" in text:
    text = re.sub(r"<!-- evidence:start -->.*<!-- evidence:end -->", lambda _m: block, text, flags=re.S)
else:
    text = text.rstrip() + "\n\n" + block + "\n"
readme.write_bytes(text.encode())

print(
    f"wrote figure and README evidence ({len(recovery)} recovery rows, "
    f"exact-control {sci(exact['max_abs_difference'])} nats, oracle gap {sci(worst_gap)} nats)"
)
