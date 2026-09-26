"""Renders the issue #81 axis 1 phase 4b-ii-G figure and README table.

Usage: plot_group_hub_mbma_recovery.py ROOT --mode smoke|full

Reads `validation/nested_random_effects/reports/group_hub_mbma_recovery_evidence_{mode}.json`
(written by `crates/mantra-fit/examples/group_hub_mbma_recovery_evidence.rs --mode {mode}`).

`exact_control` and `individual_recovery` (the **primary** evidence -- individual-level
`study > individual` recovery, cheap) are checked in both modes. `trial_nested_recovery` (the real
MBMA aggregate-data worked example -- **secondary** evidence, a genuinely harder identifiability
case) is only present in `--mode full`, and is reported honestly rather than asserted to converge
(see the Rust example's own module doc for why). `--mode full` also writes:

  validation/nested_random_effects/assets/group-hub-mbma-recovery.{png,svg}

and splices the generated evidence block into `validation/nested_random_effects/README.md`, under a
marker pair distinct from axis 2 phase 6's own (`evidence:start`/`evidence:end`) so this axis's own
evidence never clobbers it.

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
    (DIR / f"reports/group_hub_mbma_recovery_evidence_{args.mode}.json").read_text()
)

EXACT_NLL_TOL = 1e-4
EXACT_DESIGN_TOL = 1e-6


def pct(value):
    return f"{100.0 * value:+.1f}%"


def sci(value):
    return "0" if value == 0 else f"{value:.1e}"


# ---- checks (both modes) ------------------------------------------------------------------------

exact = EVIDENCE["exact_control"]
assert exact["max_design_matrix_mismatch"] < EXACT_DESIGN_TOL, (
    f"exact-control design matrix vs kernel: {exact['max_design_matrix_mismatch']}"
)
assert exact["max_abs_difference"] < EXACT_NLL_TOL, (
    f"joint_laplace vs the exact dense Gaussian marginal on a model linear in eta/kappa_group: "
    f"{exact['max_abs_difference']} nats"
)

individual = EVIDENCE["individual_recovery"]
assert individual["converged"] == individual["fits"], (
    f"individual-level recovery: only {individual['converged']}/{individual['fits']} fits converged"
)
# The naive control has nowhere for the group-level variance to go but the subject-level one, so it
# must be measurably more biased there than fit-group on the *same* data -- the directional claim
# holds even at the 2-seed smoke slice; the quantitative tolerance below is reserved for the
# 6-seed full median.
group_subject_error = abs(individual["fit_group"]["subject_variance_relative_error"])
naive_subject_error = abs(individual["naive_control"]["subject_variance_relative_error"])
assert group_subject_error < naive_subject_error, (
    f"fit-group's subject variance error ({pct(individual['fit_group']['subject_variance_relative_error'])}) "
    f"must be smaller than the naive control's ({pct(individual['naive_control']['subject_variance_relative_error'])}) "
    "on the same data"
)

if args.mode != "full":
    print(
        f"smoke slice sane (exact-control {sci(exact['max_abs_difference'])} nats; individual "
        f"recovery subject variance error {pct(individual['fit_group']['subject_variance_relative_error'])} "
        f"vs. naive {pct(individual['naive_control']['subject_variance_relative_error'])}); "
        "real-fixture recovery, figure and README untouched (run --mode full to render those)"
    )
    raise SystemExit(0)

RECOVERY_TOL = 0.30
assert abs(individual["fit_group"]["cl_relative_error"]) < RECOVERY_TOL, (
    f"individual recovery: CL recovered to {pct(individual['fit_group']['cl_relative_error'])}, "
    f"outside {RECOVERY_TOL:.0%}"
)
assert abs(individual["fit_group"]["subject_variance_relative_error"]) < RECOVERY_TOL, (
    f"individual recovery: subject variance recovered to "
    f"{pct(individual['fit_group']['subject_variance_relative_error'])}, outside {RECOVERY_TOL:.0%}"
)

recovery = EVIDENCE["trial_nested_recovery"]
truth = recovery["truth"]
group_fit, naive_fit = recovery["fits"][0], recovery["fits"][1]
# Neither fit is asserted to converge here -- see this section's own README text: the aggregate
# likelihood on this dataset is slow to converge regardless of the group machinery (the naive fit,
# with no group-hub cost at all, still needed more than its own iteration budget in practice).

# ---- figure: individual-level recovery (primary) + real MBMA aggregate progress (secondary) ------

fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.2))

groups = ["subject variance\n(fit-group)", "subject variance\n(naive)", "group variance\n(fit-group)"]
values = [
    individual["fit_group"]["subject_variance_median"],
    individual["naive_control"]["subject_variance_median"],
    individual["fit_group"]["group_variance_median"],
]
truths = [
    individual["truth"]["subject_variance"],
    individual["truth"]["subject_variance"],
    individual["truth"]["group_variance"],
]
colours = [ds.TEAL, ds.PINK, ds.TEAL]
left.bar(range(len(values)), values, color=colours, width=0.55, zorder=3)
for index, truth_value in enumerate(truths):
    left.hlines(truth_value, index - 0.3, index + 0.3, color=ds.ORANGE, lw=2.0, zorder=4)
left.set_xticks(range(len(values)))
left.set_xticklabels(groups, fontsize=8)
left.set_title("Individual-level recovery (primary):\nfit-group vs. naive control", fontsize=10)
left.grid(True, axis="y", alpha=0.3)

labels = [fit["label"].split(" (")[0] for fit in recovery["fits"]]
r0_values = [fit["r0"] for fit in recovery["fits"]]
right.bar(range(len(r0_values)), r0_values, color=[ds.TEAL, ds.PINK], width=0.55, zorder=3)
right.axhline(truth["r0"], color=ds.ORANGE, lw=1.6, ls="--", label=f"truth = {truth['r0']:g}")
right.set_xticks(range(len(r0_values)))
right.set_xticklabels(labels, fontsize=8)
right.set_title("Real MBMA aggregate case (secondary):\n$R_0$, bounded iterations", fontsize=10)
right.legend(loc="best", fontsize=7)
right.grid(True, axis="y", alpha=0.3)

fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"group-hub-mbma-recovery.{ext}", dpi=140)
plt.close(fig)

# ---- the README block ----------------------------------------------------------------------------

lines = []
lines.append("### Phase 4b-ii-G evidence: individual-level recovery, the exact control, and the real MBMA aggregate case")
lines.append("")
lines.append(
    "**Primary evidence.** `RandomEffectLevel::Group` is designed for a `<covariate> > individual` "
    "nesting on individual data -- study, site, patient-type, or any other declared categorical "
    "covariate -- not only the aggregate-data MBMA scenario below. On "
    f"{individual['fits']} independently-seeded `study > individual` cohorts (16 groups x 4 "
    "subjects, closed-form one-compartment kernel), `fit_trust_region_group_experimental` is fit "
    "against a naive control with no group block at all, on the *same* data."
)
lines.append("")
lines.append(
    "| | subject variance (truth {:g}) | rel. err | group variance (truth {:g}) | rel. err | converged |".format(
        individual["truth"]["subject_variance"], individual["truth"]["group_variance"]
    )
)
lines.append("|---|--:|--:|--:|--:|:-:|")
lines.append(
    "| **fit-group** | {:.4f} | {} | {:.4f} | {} | {}/{} |".format(
        individual["fit_group"]["subject_variance_median"],
        pct(individual["fit_group"]["subject_variance_relative_error"]),
        individual["fit_group"]["group_variance_median"],
        pct(individual["fit_group"]["group_variance_relative_error"]),
        individual["converged"],
        individual["fits"],
    )
)
lines.append(
    "| naive control | {:.4f} | {} | n/a (no group block) | | {}/{} |".format(
        individual["naive_control"]["subject_variance_median"],
        pct(individual["naive_control"]["subject_variance_relative_error"]),
        individual["converged"],
        individual["fits"],
    )
)
lines.append("")
lines.append(
    "The naive control has nowhere for the group-level variance to go but the subject-level one, "
    "and it is measurably more biased there than `fit-group` on *exactly the same simulated "
    "cohorts* -- the operational point of a naive control, not merely that the group-hub fitter "
    "runs."
)
lines.append("")
lines.append("![Individual-level recovery and the real MBMA aggregate case](assets/group-hub-mbma-recovery.png)")
lines.append("")
lines.append("### The exact control: a model linear in eta and kappa_group")
lines.append("")
lines.append(
    "`dA/dt = RATE + ETA_RATE + KAPPA_GROUP` (a `generic_ode` ramp, additive error, the group-hub "
    "sibling of issue #52/axis 2's own `linear_control`/`linear_ramp_period_plan`) makes the "
    "marginal likelihood exactly Gaussian regardless of dimension, so the production group-hub "
    "population value (`population_group_laplace_nll_closure`) must equal the independent dense "
    "Gaussian marginal (`mantra_reference::marginal_likelihood::reference_gaussian_marginal_loglik`, "
    "factored by Gaussian elimination with partial pivoting, algorithmically independent of the "
    "production Cholesky-based Laplace path). Over "
    f"{len(exact['points'])} `(omega, sigma_group)` points the production value matches to "
    f"{sci(exact['max_abs_difference'])} nats, and the hand-built design matrix used to build the "
    f"oracle's `Z`/`G` inputs matches the kernel's own sensitivities to "
    f"{sci(exact['max_design_matrix_mismatch'])}."
)
lines.append("")
lines.append(
    "### Secondary evidence: the real MBMA trial-nested aggregate-data case (not run to convergence)"
)
lines.append("")
lines.append(
    "The real MBMA trial-nested worked example (`biomarker_meta_analysis.trial_nested.*`, 4 trials "
    "x 5 arms, nonlinear `generic_ode` + `aggregate_likelihood` on *aggregate* arm-level summaries "
    "-- reported means and quartiles, not individual observations) is a genuinely harder "
    "identifiability case than the individual-level scenario above: separating subject-level IIV "
    "from trial-level variance from arm-level summaries carries far less information than "
    "individual observations do. Bounded at 10 trust-region iterations (not run to the default "
    "gradient tolerance -- phase 4b-ii-F's own verification got the gradient norm from ~1200 to "
    "0.82 in 8 iterations/~9.5 minutes without fully converging), reported honestly rather than "
    "forced to convergence:"
)
lines.append("")
lines.append(
    "| model | $R_0$ (truth {:g}) | rel. err | $\\sigma_{{add}}$ (truth {:g}) | rel. err | "
    "$\\omega_{{trial}}$ | converged | final ‖grad‖ |".format(truth["r0"], truth["sigma_add"])
)
lines.append("|---|--:|--:|--:|--:|--:|:-:|--:|")
for fit in recovery["fits"]:
    omega_trial = fit["omega_trial_variance"]
    omega_trial_str = f"{omega_trial ** 0.5:.3f}" if omega_trial is not None else "n/a (no group block)"
    lines.append(
        "| `{}` | {:.2f} | {} | {:.3f} | {} | {} | {} | {:.3f} |".format(
            fit["label"],
            fit["r0"],
            pct(fit["r0_relative_error"]),
            fit["sigma_add"],
            pct(fit["sigma_add_relative_error"]),
            omega_trial_str,
            "yes" if fit["converged"] else "no",
            fit["final_gradient_norm"],
        )
    )
lines.append("")

block = "<!-- group-hub-evidence:start -->\n" + "\n".join(lines) + "\n<!-- group-hub-evidence:end -->"
readme = DIR / "README.md"
text = readme.read_text()
if "<!-- group-hub-evidence:start -->" in text:
    text = re.sub(
        r"<!-- group-hub-evidence:start -->.*<!-- group-hub-evidence:end -->",
        lambda _m: block,
        text,
        flags=re.S,
    )
else:
    text = text.rstrip() + "\n\n" + block + "\n"
readme.write_text(text)

print(
    f"wrote figure and README evidence (exact-control {sci(exact['max_abs_difference'])} nats; "
    f"individual recovery subject variance {pct(individual['fit_group']['subject_variance_relative_error'])} "
    f"vs. naive {pct(individual['naive_control']['subject_variance_relative_error'])}; "
    f"MBMA aggregate case: {'converged' if group_fit['converged'] else 'did not converge'} at "
    f"final grad norm {group_fit['final_gradient_norm']:.3f})"
)
