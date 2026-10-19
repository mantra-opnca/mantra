#!/usr/bin/env python3
"""Population-level check for issue #93: fit a multi-subject cohort dosed via `GenericOdeDosing::
Transit` and confirm the generating parameters -- especially `KTR` and `N`, the two quantities
this issue's capability actually adds -- are recovered by the default `Rtr` optimizer.

Inputs (written by `just validation`): the truth model and the cohort from
generate_transit_population.py, the `mantra fit`/`mantra uncertainty` reports for the correct
model, and a control fit of a naive model (`N` fixed at 1 -- plain first-order absorption, ignoring
the true Savic-shaped delay) on the same cohort.

Checks, exiting nonzero on failure:
- the fit converged, with no more than 10% of subjects failing to converge in their own inner loop
  (an occasional extreme-eta subject needs more than its per-subject budget; the project's own
  convention -- see AGENTS.md -- is that a failure stays in the denominator, not silently dropped,
  so this is reported, not hidden, and bounded rather than required to be exactly zero);
- K, KTR, N lie within 3 standard errors (delta-method SE from the uncertainty report) and 20% of
  truth (KTR/N get the wider structural-parameter tolerance the project uses for kinetic rate
  constants, not the tighter 15% `initial_state`'s simpler linear model affords); the residual
  scales within 3 SE; the Omega diagonal within a factor of 2 of truth (30 subjects identify a
  covariance only loosely);
- discrimination: the naive control (N fixed at 1) is worse in objective by a material margin, so
  recovering the true Savic shape is not something a first-order-absorption model also achieves.

Writes reports/population_recovery.json and rewrites the fit-recovery region of README.md.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASE = ROOT / "validation" / "transit_absorption"
load = lambda path: json.loads((BASE / path).read_text())

truth_model = load("fixtures/transit_population_truth.model.json")["scientific_model"]
truth = {p["id"]: p["value"] for p in truth_model["parameters"]}
truth_omega = truth_model["random_effects"][0]["covariance"]
eta_ids = truth_model["random_effects"][0]["effects"]
fit = load("reports/population_fit.json")
control = load("reports/population_control_fit.json")
uncertainty = load("reports/population_uncertainty.json")

estimate = {p["id"]: p["value"] for p in fit["model"]["parameters"]}
se = {s["descriptor"]["parameter"]: s["natural"]["standard_deviation"] for s in uncertainty["parameter_summaries"]}
failures = []

evaluation = fit["population_evaluation"]
if not fit["converged"]:
    failures.append("the fit did not converge")
failure_budget = max(1, evaluation["total_subjects"] // 10)
if evaluation["failed_subjects"] > failure_budget:
    failures.append(
        f"{evaluation['failed_subjects']} of {evaluation['total_subjects']} subjects failed to converge (budget: at most {failure_budget})"
    )
if evaluation["evaluated_subjects"] != evaluation["total_subjects"]:
    failures.append(
        f"only {evaluation['evaluated_subjects']} of {evaluation['total_subjects']} subjects were evaluated"
    )

rows = []
for parameter in ["K", "KTR", "N", "SIGMA_ADD", "SIGMA_PROP"]:
    t, e, s = truth[parameter], estimate[parameter], se[parameter]
    z = (e - t) / s
    relative = (e - t) / t
    rows.append({"parameter": parameter, "truth": t, "estimate": e, "se": s, "z": z, "relative_error": relative})
    if abs(z) > 3:
        failures.append(f"{parameter}: {abs(z):.2f} SE from truth")
    if parameter in ("K", "KTR", "N") and abs(relative) > 0.20:
        failures.append(f"{parameter}: relative error {relative:+.1%}")

omega = fit["model"]["random_effects"][0]["covariance"]
omega_rows = []
for i, name in enumerate(eta_ids):
    ratio = omega[i][i] / truth_omega[i][i]
    omega_rows.append({"eta": name, "truth": truth_omega[i][i], "estimate": omega[i][i], "ratio": ratio})
    if not 0.5 <= ratio <= 2.0:
        failures.append(f"Omega[{name}] is {ratio:.2f}x truth")

delta_objective = control["objective"] - fit["objective"]
if delta_objective < 50:
    failures.append(f"naive control (N fixed at 1) objective only {delta_objective:.1f} worse than the fit")

report = {
    "subjects": evaluation["total_subjects"],
    "failed_subjects": evaluation["failed_subjects"],
    "converged": fit["converged"],
    "iterations": len(fit["iterations"]),
    "objective": fit["objective"],
    "parameters": rows,
    "omega_diagonal": omega_rows,
    "control": {
        "description": "naive control: N fixed at 1 (plain first-order absorption), same cohort",
        "converged": control["converged"],
        "objective": control["objective"],
        "delta_objective": delta_objective,
    },
}
(BASE / "reports" / "population_recovery.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())

fmt = lambda x: f"{x:.4g}"
lines = [
    f"{evaluation['total_subjects']} subjects, each receiving three 100 mg extravascular doses "
    "(t = 0, 12, 24 h) absorbed via continuous Savic transit (population `KTR`/`N`, no IIV on "
    "either -- pooling every subject's absorption-phase data onto one estimate), disposed by a "
    "one-compartment `generic_ode` elimination with IIV on the elimination rate `K`; concentrations simulated from "
    "an independent adaptive-quadrature convolution (`scipy.integrate.quad`, sharing no code with "
    f"either mantra-engine's diffsol solve or its own closed-form series kernel) with combined "
    f"residual noise. The fit starts from displaced values, converged in {len(fit['iterations'])} "
    f"iterations ({evaluation['failed_subjects']} of {evaluation['total_subjects']} subjects short "
    "of their own inner-loop budget), and lands within 3 standard errors of truth:",
    "",
    "| Parameter | Truth | Estimate | SE | z = (est − truth)/SE | Relative error |",
    "|---|---:|---:|---:|---:|---:|",
]
for r in rows:
    lines.append(
        f"| {r['parameter']} | {fmt(r['truth'])} | {fmt(r['estimate'])} | {fmt(r['se'])} | {r['z']:+.2f} | {r['relative_error']:+.1%} |"
    )
lines += [
    "",
    "Omega diagonal (truth → estimate): "
    + ", ".join(f"{o['eta']} {o['truth']:.3g} → {o['estimate']:.3g}" for o in omega_rows)
    + ". Thirty subjects identify a covariance only loosely, so the check is a factor of 2, not a calibration claim.",
    "",
    f"Control: a naive model with `N` fixed at 1 (plain first-order absorption, ignoring the true "
    f"Savic-shaped delay) fit to the same cohort reaches objective {control['objective']:.1f} "
    f"against {fit['objective']:.1f} ({delta_objective:.0f} worse), so recovering `KTR`/`N` is a "
    "property of the transit capability actually fitting the data's absorption shape, not something "
    "a shape-blind model also achieves.",
    "",
    "Standard errors are the default delta-method natural-scale SE from `mantra uncertainty` (dense "
    "observed Hessian, no draws). This is a single-cohort regression fixture, not an "
    "estimator-calibration study.",
]
readme = BASE / "README.md"
text = readme.read_text()
start, end = "<!-- fit-recovery:start -->", "<!-- fit-recovery:end -->"
if start not in text:
    failures.append("README.md lacks the fit-recovery markers")
else:
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    readme.write_bytes((head + start + "\n" + "\n".join(lines) + "\n" + end + tail).encode())

if failures:
    print("transit population fit recovery FAILED:")
    for f in failures:
        print("  -", f)
    sys.exit(1)
print(
    "transit population fit recovery ok:",
    ", ".join(f"{r['parameter']} z={r['z']:+.2f}" for r in rows),
    f"| control delta_OFV={delta_objective:.0f}",
)
