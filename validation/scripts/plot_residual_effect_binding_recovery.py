"""Renders the issue #81 axis 3 phase 11 figure and README table.

Usage: plot_residual_effect_binding_recovery.py ROOT --mode smoke|full

Reads `validation/nested_random_effects/reports/residual_effect_binding_recovery_evidence_
{mode}.json` (written by `crates/mantra-fit/examples/residual_effect_binding_recovery_evidence.rs
--mode {mode}`).

Both variants (A -- dual-purpose `ETA_CL`; B -- independent `ETA_SIGMA`, phase 11) are checked in
both modes: the binding-aware fit's `SIGMA_PROP` bias must be smaller than its naive control's on
the same data, and Variant B's own falsifiable prediction -- its naive control must not meaningfully
bias `OMEGA_CL`, since `ETA_CL`/`ETA_SIGMA` are genuinely independent there -- unlike Variant A's
naive control, which shares one latent coordinate between the structural and residual roles.
`--mode full` also writes:

  validation/nested_random_effects/assets/residual-effect-binding-recovery.{png,svg}

and splices the generated evidence block into `validation/nested_random_effects/README.md`, under
its own marker pair.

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
    (DIR / f"reports/residual_effect_binding_recovery_evidence_{args.mode}.json").read_text()
)


def pct(value):
    return f"{value:+.2f}%"


def find(rows, name):
    return next(r for r in rows if r["parameter"] == name)


# ---- checks (both modes) --------------------------------------------------------------------

variant_a = EVIDENCE["variant_a"]
variant_b = EVIDENCE["variant_b"]

a_binding_sigma = find(variant_a["binding_aware"]["rows"], "SIGMA_PROP")
a_naive_sigma = find(variant_a["naive_control"]["rows"], "SIGMA_PROP")
assert abs(a_binding_sigma["bias_pct"]) < abs(a_naive_sigma["bias_pct"]), (
    f"variant A: binding-aware SIGMA_PROP bias ({pct(a_binding_sigma['bias_pct'])}) must be "
    f"smaller than the naive control's ({pct(a_naive_sigma['bias_pct'])})"
)

b_binding_sigma = find(variant_b["binding_aware"]["rows"], "SIGMA_PROP")
b_naive_sigma = find(variant_b["naive_control"]["rows"], "SIGMA_PROP")
assert abs(b_binding_sigma["bias_pct"]) < abs(b_naive_sigma["bias_pct"]), (
    f"variant B: binding-aware SIGMA_PROP bias ({pct(b_binding_sigma['bias_pct'])}) must be "
    f"smaller than the naive control's ({pct(b_naive_sigma['bias_pct'])})"
)

# Variant B's own falsifiable prediction: an independent process must not meaningfully bias the
# naive control's OMEGA_CL, unlike variant A's naive control (which shares one latent coordinate
# between the structural and residual roles).
b_naive_omega_cl = find(variant_b["naive_control"]["rows"], "OMEGA_CL")
NAIVE_OMEGA_CL_TOL = 10.0
assert abs(b_naive_omega_cl["bias_pct"]) < NAIVE_OMEGA_CL_TOL, (
    f"variant B: naive control's OMEGA_CL bias ({pct(b_naive_omega_cl['bias_pct'])}) should stay "
    f"small since ETA_CL and ETA_SIGMA are independent, exceeded {NAIVE_OMEGA_CL_TOL:.0f}%"
)

if args.mode != "full":
    print(
        f"smoke slice sane (variant A SIGMA_PROP: binding {pct(a_binding_sigma['bias_pct'])} vs "
        f"naive {pct(a_naive_sigma['bias_pct'])}; variant B SIGMA_PROP: binding "
        f"{pct(b_binding_sigma['bias_pct'])} vs naive {pct(b_naive_sigma['bias_pct'])}, naive "
        f"OMEGA_CL {pct(b_naive_omega_cl['bias_pct'])}); figure and README untouched (run "
        "--mode full to render those)"
    )
    raise SystemExit(0)

# ---- figure: SIGMA_PROP bias (both variants) + variant B's independence check -----------------

fig, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.2))

groups = ["A: binding-aware", "A: naive", "B: binding-aware", "B: naive"]
values = [
    a_binding_sigma["bias_pct"],
    a_naive_sigma["bias_pct"],
    b_binding_sigma["bias_pct"],
    b_naive_sigma["bias_pct"],
]
colours = [ds.TEAL, ds.PINK, ds.TEAL, ds.PINK]
left.bar(range(len(values)), values, color=colours, width=0.55, zorder=3)
left.axhline(0.0, color="black", lw=0.8)
left.set_xticks(range(len(values)))
left.set_xticklabels(groups, fontsize=8)
left.set_ylabel("SIGMA_PROP bias (%)")
left.set_title("Binding-aware vs. naive SIGMA_PROP bias,\nboth variants", fontsize=10)
left.grid(True, axis="y", alpha=0.3)

omega_labels = ["A: naive\nOMEGA_CL", "B: naive\nOMEGA_CL\n(independent)"]
a_naive_omega_cl = find(variant_a["naive_control"]["rows"], "OMEGA_CL")
omega_values = [a_naive_omega_cl["bias_pct"], b_naive_omega_cl["bias_pct"]]
right.bar(range(len(omega_values)), omega_values, color=[ds.PINK, ds.TEAL], width=0.5, zorder=3)
right.axhline(0.0, color="black", lw=0.8)
right.set_xticks(range(len(omega_values)))
right.set_xticklabels(omega_labels, fontsize=8)
right.set_ylabel("OMEGA_CL bias (%)")
right.set_title(
    "Naive control's OMEGA_CL bias:\nshared coordinate (A) vs. independent (B)", fontsize=10
)
right.grid(True, axis="y", alpha=0.3)

fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(ASSETS / f"residual-effect-binding-recovery.{ext}", dpi=140)
plt.close(fig)

# ---- the README block -------------------------------------------------------------------------


def table(variant, label):
    lines = []
    n_subjects = variant["n_subjects"]
    n_replicates = variant["n_replicates"]
    for group, group_label in [("binding_aware", "binding-aware fit"), ("naive_control", "naive control")]:
        block = variant[group]
        lines.append(
            f"**{label} -- {group_label}** ({block['converged']}/{n_replicates} replicates "
            f"converged, {n_subjects} subjects each):"
        )
        lines.append("")
        lines.append("| Parameter | True | Mean estimate | Bias | RMSE |")
        lines.append("|---|--:|--:|--:|--:|")
        for row in block["rows"]:
            bold = group == "naive_control"
            bias_str = f"**{pct(row['bias_pct'])}**" if bold else pct(row["bias_pct"])
            lines.append(
                "| `{}` | {:.4f} | {:.4f} | {} | {:.4f} |".format(
                    row["parameter"], row["truth"], row["mean_estimate"], bias_str, row["rmse"]
                )
            )
        lines.append("")
    return lines


lines = []
lines.append("### Phase 4b/11 parameter-recovery evidence")
lines.append("")
lines.append(
    "Ground truth: one-compartment IV bolus, `CL = 4.0`, `V = 20.0`, `SIGMA_PROP = 0.15`, "
    "`OMEGA_CL = 0.25` (**Variant A**, `sigma_prop_i = SIGMA_PROP * exp(ETA_CL)`, `ETA_CL` "
    "structural *and* bound) or `OMEGA_SIGMA = 0.2` (**Variant B**, phase 11, "
    "`sigma_prop_i = SIGMA_PROP * exp(ETA_SIGMA)`, a separate, uncorrelated, purely "
    "residual-facing `ETA_SIGMA`). "
    f"{variant_a['n_replicates']} independently-seeded replicates per variant "
    f"({variant_a['n_subjects']} subjects for A, {variant_b['n_subjects']} for B -- Variant B's "
    "free, possibly-correlated 2x2 `ETA_CL`/`ETA_SIGMA` covariance needs more subjects to "
    "identify the uncorrelated truth's cross term cleanly; see the note below), fit via default "
    "`Rtr` from a perturbed start (`CL`x1.3, `V`x0.8, `SIGMA_PROP`x1.5, `OMEGA`x1.5). "
    "`crates/mantra-fit/examples/residual_effect_binding_recovery_evidence.rs` produces both "
    "variants' numbers in one report; `crates/mantra-fit/tests/residual_effect_binding_recovery.rs` "
    "asserts the same bias-tolerance claims every commit at reduced scale."
)
lines.append("")
lines.extend(table(variant_a, "Variant A"))
lines.extend(table(variant_b, "Variant B"))
lines.append(
    "Both variants' binding-aware fits recover `CL`/`V`/`SIGMA_PROP` within a few percent mean "
    "bias; each naive fit -- what an analyst unaware of the heterogeneity would run on the same "
    "data -- is systematically and substantially biased in `SIGMA_PROP`, mirroring this project's "
    "own precedent for what \"primary evidence\" looks like (issue #206's \"+181%\", axis 3 phase "
    "3's own \"13.8x\" simulation-side finding). **Variant B's own falsifiable prediction holds**: "
    "because `ETA_CL` and `ETA_SIGMA` are genuinely independent, its naive control's `OMEGA_CL` "
    f"bias ({pct(b_naive_omega_cl['bias_pct'])}) stays negligible -- unlike Variant A's naive "
    "control, which shares one latent coordinate between the structural and residual roles and so "
    f"biases `OMEGA_CL` by {pct(a_naive_omega_cl['bias_pct'])}."
)
lines.append("")
lines.append(
    "![Binding-aware vs. naive SIGMA_PROP bias and the independence check](assets/residual-effect-binding-recovery.png)"
)
lines.append("")
lines.append("**A real `Rtr` bug found and fixed while building Variant B.** The binding-aware fit "
    "initially froze: `CL`/`V`/`SIGMA_PROP`/`OMEGA_CL` stayed locked at their exact starting values "
    "while only the `OMEGA_SIGMA`/correlation entries moved. `Lbfgs` on the identical model/gradient "
    "recovered all four normally, ruling out the shared gradient code. Root cause: `ETA_SIGMA` has "
    "zero mean sensitivity by design, so `omega_expected_information_metric`'s mean-sensitivity "
    "sandwich (`J * dOmega * J^T`) was exactly zero for the `OMEGA_SIGMA`/correlation coordinates -- "
    "the identical degenerate-block pathology `residual_expected_information_metric` already "
    "detects and routes around for a shape-independent residual family (issue #200), just never "
    "extended to the Omega block, because no prior scenario had a Subject-level effect with zero "
    "mean sensitivity. The metric ridge then turned that exact zero into a near-zero divisor, and "
    "the resulting enormous `grad_riemann` component swallowed the entire trust-region step "
    "budget. Fixed with the same degenerate-block detection and empirical-score-outer-product "
    "fallback the residual block already had (`expected_information_metric_is_degenerate`/"
    "`empirical_score_omega_metric`, `crates/mantra-fit/src/lib.rs`) -- this also fixes "
    "`NaturalGradient`/`Fisher`'s identical shared metric, not just `Rtr`. A separate, milder and "
    "genuinely expected effect remains after that fix: the executable subset has no \"declared "
    "diagonal-only\" structural constraint, so Variant B's free 2x2 covariance still weakly "
    "identifies its own (truly zero) cross term, mildly contaminating the marginal `OMEGA_SIGMA` "
    f"recovery ({pct(find(variant_b['binding_aware']['rows'], 'OMEGA_SIGMA')['bias_pct'])} above) "
    "even at " + str(variant_b["n_subjects"]) + " subjects -- a real, expected identifiability "
    "property of fitting a free covariance where the truth has none, not a residual-effect-binding "
    "defect."
)
lines.append("")

block = (
    "<!-- residual-effect-binding-evidence:start -->\n"
    + "\n".join(lines)
    + "<!-- residual-effect-binding-evidence:end -->"
)
readme = DIR / "README.md"
text = readme.read_text()
if "<!-- residual-effect-binding-evidence:start -->" in text:
    text = re.sub(
        r"<!-- residual-effect-binding-evidence:start -->.*<!-- residual-effect-binding-evidence:end -->",
        lambda _m: block,
        text,
        flags=re.S,
    )
else:
    text = text.rstrip() + "\n\n" + block + "\n"
readme.write_bytes(text.encode())

print(
    f"wrote figure and README evidence (variant A SIGMA_PROP: binding "
    f"{pct(a_binding_sigma['bias_pct'])} vs naive {pct(a_naive_sigma['bias_pct'])}; variant B "
    f"SIGMA_PROP: binding {pct(b_binding_sigma['bias_pct'])} vs naive "
    f"{pct(b_naive_sigma['bias_pct'])}, naive OMEGA_CL {pct(b_naive_omega_cl['bias_pct'])})"
)
