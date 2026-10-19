"""Renders the issue #81 axis 1 item C, phase C-xii figure and README table.

Usage: plot_group_occasion_recovery.py ROOT --mode smoke|full

Reads `validation/nested_random_effects/reports/group_occasion_recovery_evidence_{mode}.json`
(written by `crates/mantra-fit/examples/group_occasion_recovery_evidence.rs --mode {mode}`).

Both `exact_control` and `recovery` are checked in both modes; `--mode full` additionally uses a
larger cohort and more seeds (see the Rust example's own module doc) and writes:

  validation/nested_random_effects/assets/group-occasion-recovery.{png,svg}

and splices the generated evidence block into `validation/nested_random_effects/README.md`, under
a marker pair distinct from every other axis-1 evidence block
(`group-occasion-evidence:start`/`group-occasion-evidence:end`).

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

EVIDENCE = json.loads(
    (DIR / f"reports/group_occasion_recovery_evidence_{args.mode}.json").read_text()
)

EXACT_NLL_TOL = 1e-4
EXACT_DESIGN_TOL = 1e-6


def pct(value):
    return f"{100.0 * value:+.1f}%"


def sci(value):
    return "0" if value == 0 else f"{value:.1e}"


# ---- checks (both modes) --------------------------------------------------------------------

exact = EVIDENCE["exact_control"]
assert exact["max_design_matrix_mismatch"] < EXACT_DESIGN_TOL, (
    f"exact-control design matrix vs kernel: {exact['max_design_matrix_mismatch']}"
)
assert exact["max_abs_difference"] < EXACT_NLL_TOL, (
    "joint_laplace vs the exact dense Gaussian marginal on a model linear in "
    f"eta/kappa_occasion/kappa_group: {exact['max_abs_difference']} nats"
)

# Issue #81 axis 1 item C, phase C-xiv: the genuine group+occasion+period triple exact control.
exact_period = EVIDENCE["exact_control_period"]
assert exact_period["max_design_matrix_mismatch"] < EXACT_DESIGN_TOL, (
    f"exact-control (triple) design matrix vs kernel: {exact_period['max_design_matrix_mismatch']}"
)
assert exact_period["max_abs_difference"] < EXACT_NLL_TOL, (
    "joint_laplace vs the exact dense Gaussian marginal on a model linear in "
    f"eta/kappa_occasion/kappa_period/kappa_group: {exact_period['max_abs_difference']} nats"
)

recovery = EVIDENCE["recovery"]
assert recovery["converged"] == recovery["fits"], (
    f"group+occasion recovery: only {recovery['converged']}/{recovery['fits']} fits converged"
)
# The naive control has nowhere for the group-level variance to go but the subject-level one, so
# it must be measurably more biased there than fit-group-occasion on the *same* data.
group_subject_error = abs(recovery["fit_group_occasion"]["subject_variance_relative_error"])
naive_subject_error = abs(recovery["naive_control"]["subject_variance_relative_error"])
assert group_subject_error < naive_subject_error, (
    "fit-group-occasion's subject variance error "
    f"({pct(recovery['fit_group_occasion']['subject_variance_relative_error'])}) must be smaller "
    f"than the naive control's ({pct(recovery['naive_control']['subject_variance_relative_error'])}) "
    "on the same data"
)

# Issue #81 axis 1, phase C-xvi: the deferred recovery evidence for the group+occasion+period
# triple, beyond phase C-xiv's own value-agreement-only exact control above.
recovery_period = EVIDENCE["recovery_period"]
assert recovery_period["converged"] == recovery_period["fits"], (
    "group+occasion+period recovery: only "
    f"{recovery_period['converged']}/{recovery_period['fits']} fits converged"
)
# Naive #1 (no group block) has nowhere for the group-level variance to go but the subject tier;
# naive #2 (no period block) has nowhere for the period-level variance to go but the occasion tier.
truth_subject_var = recovery_period["fit_group_occasion_period"]["subject_variance_median"]
naive1_subject_var = recovery_period["naive_occasion_period_control"]["subject_variance_median"]
assert naive1_subject_var > truth_subject_var, (
    f"naive #1's subject variance ({naive1_subject_var}) should exceed the truth fit's own "
    f"({truth_subject_var}) -- the group-level variance has nowhere else to go"
)
truth_occasion_var = recovery_period["fit_group_occasion_period"]["occasion_variance_median"]
naive2_occasion_var = recovery_period["naive_group_occasion_control"]["occasion_variance_median"]
assert naive2_occasion_var > truth_occasion_var, (
    f"naive #2's occasion variance ({naive2_occasion_var}) should exceed the truth fit's own "
    f"({truth_occasion_var}) -- the period-level variance has nowhere else to go"
)

if args.mode != "full":
    print(
        f"smoke slice sane (exact-control {sci(exact['max_abs_difference'])} nats; recovery "
        f"subject variance error {pct(recovery['fit_group_occasion']['subject_variance_relative_error'])} "
        f"vs. naive {pct(recovery['naive_control']['subject_variance_relative_error'])}; triple "
        f"recovery subject variance {truth_subject_var:.4f} vs. naive #1 {naive1_subject_var:.4f}, "
        f"occasion variance {truth_occasion_var:.4f} vs. naive #2 {naive2_occasion_var:.4f}); "
        "figure and README untouched (run --mode full to render those)"
    )
    raise SystemExit(0)

RECOVERY_TOL = 0.30
assert abs(recovery["fit_group_occasion"]["cl_relative_error"]) < RECOVERY_TOL, (
    f"recovery: CL recovered to {pct(recovery['fit_group_occasion']['cl_relative_error'])}, "
    f"outside {RECOVERY_TOL:.0%}"
)

# ---- figure: variance-component recovery, fit-group-occasion vs. the naive control -----------

fig, ax = plt.subplots(figsize=(7.0, 4.2))

groups = [
    "subject variance\n(fit-group-occasion)",
    "subject variance\n(naive)",
    "occasion variance\n(fit-group-occasion)",
    "occasion variance\n(naive)",
    "group variance\n(fit-group-occasion)",
]
values = [
    recovery["fit_group_occasion"]["subject_variance_median"],
    recovery["naive_control"]["subject_variance_median"],
    recovery["fit_group_occasion"]["occasion_variance_median"],
    recovery["naive_control"]["occasion_variance_median"],
    recovery["fit_group_occasion"]["group_variance_median"],
]
truths = [
    recovery["truth"]["subject_variance"],
    recovery["truth"]["subject_variance"],
    recovery["truth"]["occasion_variance"],
    recovery["truth"]["occasion_variance"],
    recovery["truth"]["group_variance"],
]
colours = [ds.TEAL, ds.PINK, ds.TEAL, ds.PINK, ds.TEAL]
ax.bar(range(len(values)), values, color=colours, width=0.55, zorder=3)
for index, truth_value in enumerate(truths):
    ax.hlines(truth_value, index - 0.3, index + 0.3, color=ds.ORANGE, lw=2.0, zorder=4)
ax.set_xticks(range(len(values)))
ax.set_xticklabels(groups, fontsize=8)
ax.set_title(
    "Group+occasion recovery vs. the naive occasion-only control\n"
    f"({recovery['n_groups']} groups x {recovery['subjects_per_group']} subjects, "
    f"{recovery['fits']} seeds)",
    fontsize=10,
)
ax.grid(True, axis="y", alpha=0.3)

fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"group-occasion-recovery.{ext}", dpi=140)
plt.close(fig)

# ---- figure: the triple's own recovery vs. its two naive controls -----------------------------

fig2, ax2 = plt.subplots(figsize=(8.0, 4.2))

triple = recovery_period["fit_group_occasion_period"]
groups2 = [
    "subject variance\n(truth fit)",
    "subject variance\n(naive #1, no group)",
    "occasion variance\n(truth fit)",
    "occasion variance\n(naive #2, no period)",
    "period variance\n(truth fit)",
    "group variance\n(truth fit)",
]
values2 = [
    triple["subject_variance_median"],
    recovery_period["naive_occasion_period_control"]["subject_variance_median"],
    triple["occasion_variance_median"],
    recovery_period["naive_group_occasion_control"]["occasion_variance_median"],
    triple["period_variance_median"],
    triple["group_variance_median"],
]
truths2 = [
    recovery_period["truth"]["subject_variance"],
    recovery_period["truth"]["subject_variance"],
    recovery_period["truth"]["occasion_variance"],
    recovery_period["truth"]["occasion_variance"],
    recovery_period["truth"]["period_variance"],
    recovery_period["truth"]["group_variance"],
]
colours2 = [ds.TEAL, ds.PINK, ds.TEAL, ds.PINK, ds.TEAL, ds.TEAL]
ax2.bar(range(len(values2)), values2, color=colours2, width=0.55, zorder=3)
for index, truth_value in enumerate(truths2):
    ax2.hlines(truth_value, index - 0.3, index + 0.3, color=ds.ORANGE, lw=2.0, zorder=4)
ax2.set_xticks(range(len(values2)))
ax2.set_xticklabels(groups2, fontsize=8)
ax2.set_title(
    "Group+occasion+period recovery vs. two naive controls\n"
    f"({recovery_period['n_groups']} groups x {recovery_period['subjects_per_group']} subjects, "
    f"{recovery_period['fits']} seeds)",
    fontsize=10,
)
ax2.grid(True, axis="y", alpha=0.3)

fig2.tight_layout()
for ext in ("png", "svg"):
    fig2.savefig(ASSETS / f"group-occasion-period-recovery.{ext}", dpi=140)
plt.close(fig2)

# ---- the README block --------------------------------------------------------------------------

lines = []
lines.append("### Phase C-xii evidence: group+occasion recovery, the naive control, and the exact control")
lines.append("")
lines.append(
    "On "
    f"{recovery['fits']} independently-seeded cohorts ({recovery['n_groups']} groups x "
    f"{recovery['subjects_per_group']} subjects, 2 occasions per subject, closed-form "
    "one-compartment kernel), `fit_trust_region_group_occasion_experimental` is fit against the "
    "naive occasion-only control (`fit_trust_region_occasion_experimental`, no group block at "
    "all) on the *same* data."
)
lines.append("")
lines.append(
    "| | CL (truth {:g}) | subject var. (truth {:g}) | occasion var. (truth {:g}) | group var. "
    "(truth {:g}) | residual SD (truth {:g}) | converged |".format(
        recovery["truth"]["cl"],
        recovery["truth"]["subject_variance"],
        recovery["truth"]["occasion_variance"],
        recovery["truth"]["group_variance"],
        recovery["truth"]["residual_sd"],
    )
)
lines.append("|---|--:|--:|--:|--:|--:|:-:|")
lines.append(
    "| **fit-group-occasion** | {:.3f} ({}) | {:.4f} ({}) | {:.4f} ({}) | {:.4f} ({}) | {:.4f} ({}) | {}/{} |".format(
        recovery["fit_group_occasion"]["cl_median"],
        pct(recovery["fit_group_occasion"]["cl_relative_error"]),
        recovery["fit_group_occasion"]["subject_variance_median"],
        pct(recovery["fit_group_occasion"]["subject_variance_relative_error"]),
        recovery["fit_group_occasion"]["occasion_variance_median"],
        pct(recovery["fit_group_occasion"]["occasion_variance_relative_error"]),
        recovery["fit_group_occasion"]["group_variance_median"],
        pct(recovery["fit_group_occasion"]["group_variance_relative_error"]),
        recovery["fit_group_occasion"]["residual_sd_median"],
        pct(recovery["fit_group_occasion"]["residual_sd_relative_error"]),
        recovery["converged"],
        recovery["fits"],
    )
)
lines.append(
    "| naive occasion-only control | {:.3f} ({}) | {:.4f} ({}) | {:.4f} ({}) | n/a (no group block) | {:.4f} ({}) | {}/{} |".format(
        recovery["naive_control"]["cl_median"],
        pct(recovery["naive_control"]["cl_relative_error"]),
        recovery["naive_control"]["subject_variance_median"],
        pct(recovery["naive_control"]["subject_variance_relative_error"]),
        recovery["naive_control"]["occasion_variance_median"],
        pct(recovery["naive_control"]["occasion_variance_relative_error"]),
        recovery["naive_control"]["residual_sd_median"],
        pct(recovery["naive_control"]["residual_sd_relative_error"]),
        recovery["converged"],
        recovery["fits"],
    )
)
lines.append("")
lines.append(
    "The naive control has nowhere for the group-level variance to go but the subject-level one, "
    "and it is measurably more biased there than `fit-group-occasion` on *exactly the same "
    "simulated cohorts* — the operational point of a naive control, not merely that the "
    "group+occasion fitter runs."
)
lines.append("")
lines.append("![Group+occasion recovery vs. the naive control](assets/group-occasion-recovery.png)")
lines.append("")
lines.append("### The exact control: a model linear in eta, kappa_occasion, and kappa_group")
lines.append("")
lines.append(
    "`dA/dt = RATE + ETA_RATE + KAPPA_OCC + KAPPA_GROUP` (a `generic_ode` ramp, additive error, "
    "the group+occasion sibling of `support/group_hub_recovery.rs`'s own `group_linear_ramp_plan`, "
    "one random-effect tier deeper) makes the marginal likelihood exactly Gaussian regardless of "
    "dimension, so the production group+occasion population value "
    "(`population_group_occasion_laplace_nll_closure`) must equal the independent dense Gaussian "
    "marginal (`mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik`, "
    "factored by Gaussian elimination with partial pivoting, algorithmically independent of the "
    "production Cholesky-based Laplace path). Over "
    f"{len(exact['points'])} `(omega, pi, sigma_group)` points the production value matches to "
    f"{sci(exact['max_abs_difference'])} nats, and the hand-built `eta`/`kappa_group` design-"
    f"matrix columns match the kernel's own sensitivities to "
    f"{sci(exact['max_design_matrix_mismatch'])}."
)
lines.append("")
lines.append(
    "### Phase C-xiv evidence: the group+occasion+period *triple* exact control"
)
lines.append("")
lines.append(
    "`dA/dt = RATE + ETA_RATE + KAPPA_OCC + KAPPA_PERIOD + KAPPA_GROUP` (a `generic_ode` ramp, "
    "additive error, a `Period` block nested inside the `Occasion` block, "
    "`nested_period_recovery.rs`'s own convention) extends the exact control one random-effect "
    "tier deeper still, resolving the gap `group_occasion_information.rs`'s own module doc used "
    "to name (the `Rho`/period-tier sandwich previously exercised by dimension only, never a "
    f"real three-tier scenario). Over {len(exact_period['points'])} `(omega, pi, rho, "
    "sigma_group)` points the production value matches to "
    f"{sci(exact_period['max_abs_difference'])} nats, and the hand-built design-matrix columns "
    f"(including the new period ones) match the kernel's own sensitivities to "
    f"{sci(exact_period['max_design_matrix_mismatch'])}."
)
lines.append("")
lines.append(
    "### Phase C-xvi evidence: the group+occasion+period triple's own recovery, beyond the exact control"
)
lines.append("")
lines.append(
    "Phase C-xiv's own triple exact control above checks value agreement only, on a model "
    "genuinely linear in every random effect; it is not a recovery check. On "
    f"{recovery_period['fits']} independently-seeded cohorts ({recovery_period['n_groups']} "
    f"groups x {recovery_period['subjects_per_group']} subjects, 2 occasions of 2 periods each "
    "per subject, closed-form one-compartment kernel), `fit_trust_region_group_occasion_"
    "experimental` (now fit to a period-bearing model) is compared against two naive controls on "
    "the *same* data: naive #1 drops the group block (fit via `fit_trust_region_occasion_"
    "experimental`, already period-capable per axis-2 phase 4); naive #2 drops the period block "
    "(fit via the same group+occasion fitter, just given a period-less start model)."
)
lines.append("")
lines.append(
    "| | subject var. (truth {:g}) | occasion var. (truth {:g}) | period var. (truth {:g}) | "
    "group var. (truth {:g}) | converged |".format(
        recovery_period["truth"]["subject_variance"],
        recovery_period["truth"]["occasion_variance"],
        recovery_period["truth"]["period_variance"],
        recovery_period["truth"]["group_variance"],
    )
)
lines.append("|---|--:|--:|--:|--:|:-:|")
lines.append(
    "| **truth fit (group+occasion+period)** | {:.4f} ({}) | {:.4f} ({}) | {:.4f} ({}) | {:.4f} ({}) | {}/{} |".format(
        recovery_period["fit_group_occasion_period"]["subject_variance_median"],
        pct(recovery_period["fit_group_occasion_period"]["subject_variance_relative_error"]),
        recovery_period["fit_group_occasion_period"]["occasion_variance_median"],
        pct(recovery_period["fit_group_occasion_period"]["occasion_variance_relative_error"]),
        recovery_period["fit_group_occasion_period"]["period_variance_median"],
        pct(recovery_period["fit_group_occasion_period"]["period_variance_relative_error"]),
        recovery_period["fit_group_occasion_period"]["group_variance_median"],
        pct(recovery_period["fit_group_occasion_period"]["group_variance_relative_error"]),
        recovery_period["converged"],
        recovery_period["fits"],
    )
)
lines.append(
    "| naive #1 (occasion+period only, no group) | {:.4f} ({}) | n/a | n/a | n/a (no group block) | {}/{} |".format(
        recovery_period["naive_occasion_period_control"]["subject_variance_median"],
        pct(recovery_period["naive_occasion_period_control"]["subject_variance_relative_error"]),
        recovery_period["converged"],
        recovery_period["fits"],
    )
)
lines.append(
    "| naive #2 (group+occasion only, no period) | n/a | {:.4f} ({}) | n/a (no period block) | n/a | {}/{} |".format(
        recovery_period["naive_group_occasion_control"]["occasion_variance_median"],
        pct(recovery_period["naive_group_occasion_control"]["occasion_variance_relative_error"]),
        recovery_period["converged"],
        recovery_period["fits"],
    )
)
lines.append("")
lines.append(
    "Each naive control's missing tier has nowhere else to go: naive #1's subject variance and "
    "naive #2's occasion variance are both measurably more biased than the truth fit's own, on "
    "*exactly the same simulated cohorts* — the same operational point phase C-xii's pair "
    "evidence makes, one random-effect tier deeper."
)
lines.append("")
lines.append(
    "![Group+occasion+period recovery vs. two naive controls](assets/group-occasion-period-recovery.png)"
)
lines.append("")

block = (
    "<!-- group-occasion-evidence:start -->\n"
    + "\n".join(lines)
    + "\n<!-- group-occasion-evidence:end -->"
)
readme = DIR / "README.md"
text = readme.read_text()
if "<!-- group-occasion-evidence:start -->" in text:
    text = re.sub(
        r"<!-- group-occasion-evidence:start -->.*<!-- group-occasion-evidence:end -->",
        lambda _m: block,
        text,
        flags=re.S,
    )
else:
    text = text.rstrip() + "\n\n" + block + "\n"
readme.write_bytes(text.encode())

print(
    f"wrote figure and README evidence (exact-control {sci(exact['max_abs_difference'])} nats; "
    f"recovery subject variance {pct(recovery['fit_group_occasion']['subject_variance_relative_error'])} "
    f"vs. naive {pct(recovery['naive_control']['subject_variance_relative_error'])})"
)
