#!/usr/bin/env python3
"""Population-level check for issue #105: fit a multi-subject cohort that has a parameter-valued
baseline and a reset, and confirm the generating parameters are recovered.

Inputs (written by `just validation`): the truth model and the cohort from
generate_initial_state_population.py, the `mantra fit` result and `mantra uncertainty` report for the
correct model/events, and a control fit of the same model on the same cohort with the `reset` records
removed (the model then ignores a reset the data contain).

Checks, exiting nonzero on failure:
- the fit converged with no conditional-mode failures;
- CL, V and A0 lie within 3 standard errors (delta-method SE from the uncertainty report) and 15% of truth;
  the residual scales within 3 SE; each Omega diagonal within a factor of 2 of truth (24 subjects
  identify a covariance only loosely);
- discrimination: the control fit is worse in objective by at least 100 and puts at least one of
  CL, V, A0 more than 3 SE from truth, so recovery is not something a reset-blind model also achieves.

Writes reports/population_recovery.json and rewrites the fit-recovery region of README.md.
"""

import json
import math
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
BASE = ROOT / "validation" / "initial_state"
load = lambda path: json.loads((BASE / path).read_text())

truth_model = load("fixtures/initial_state_truth.model.json")["scientific_model"]
truth = {p["id"]: p["value"] for p in truth_model["parameters"]}
truth_omega = truth_model["random_effects"][0]["covariance"]
eta_ids = truth_model["random_effects"][0]["effects"]
fit = load("reports/population_fit.json")
control = load("reports/population_fit_no_reset.json")
uncertainty = load("reports/population_uncertainty.json")

estimate = {p["id"]: p["value"] for p in fit["model"]["parameters"]}
control_estimate = {p["id"]: p["value"] for p in control["model"]["parameters"]}
se = {s["descriptor"]["parameter"]: s["natural"]["standard_deviation"] for s in uncertainty["parameter_summaries"]}
failures = []

evaluation = fit["population_evaluation"]
if not fit["converged"]:
    failures.append("the fit did not converge")
if evaluation["failed_subjects"] != 0 or evaluation["evaluated_subjects"] != evaluation["total_subjects"]:
    failures.append(f"conditional-mode failures: {evaluation['failed_subjects']} of {evaluation['total_subjects']}")

rows = []
for parameter in ["CL", "V", "A0", "SIGMA_ADD", "SIGMA_PROP"]:
    t, e, s = truth[parameter], estimate[parameter], se[parameter]
    z = (e - t) / s
    relative = (e - t) / t
    rows.append({"parameter": parameter, "truth": t, "estimate": e, "se": s, "z": z, "relative_error": relative,
                 "control_estimate": control_estimate[parameter],
                 "control_z": (control_estimate[parameter] - t) / s})
    if abs(z) > 3:
        failures.append(f"{parameter}: {abs(z):.2f} SE from truth")
    if parameter in ("CL", "V", "A0") and abs(relative) > 0.15:
        failures.append(f"{parameter}: relative error {relative:+.1%}")
omega = fit["model"]["random_effects"][0]["covariance"]
omega_rows = []
for i, name in enumerate(eta_ids):
    ratio = omega[i][i] / truth_omega[i][i]
    omega_rows.append({"eta": name, "truth": truth_omega[i][i], "estimate": omega[i][i], "ratio": ratio})
    if not 0.5 <= ratio <= 2.0:
        failures.append(f"Omega[{name}] is {ratio:.2f}x truth")

delta_objective = control["objective"] - fit["objective"]
control_far = max(abs(r["control_z"]) for r in rows if r["parameter"] in ("CL", "V", "A0"))
if delta_objective < 100:
    failures.append(f"control objective only {delta_objective:.1f} worse than the fit")
if control_far <= 3:
    failures.append(f"control puts CL/V/A0 at most {control_far:.2f} SE from truth")

report = {"subjects": evaluation["total_subjects"], "converged": fit["converged"],
          "iterations": len(fit["iterations"]), "objective": fit["objective"],
          "parameters": rows, "omega_diagonal": omega_rows,
          "control": {"description": "same model, same cohort, reset records removed",
                      "converged": control["converged"], "iterations": len(control["iterations"]),
                      "objective": control["objective"], "delta_objective": delta_objective}}
(BASE / "reports" / "population_recovery.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())

fmt = lambda x: f"{x:.4g}"
lines = [
    f"{evaluation['total_subjects']} subjects, each with a parameter-valued baseline `A0 * exp(eta_A0)`, a 50 mg IV bolus at "
    "4 h and a reset to baseline at 10 h; concentrations simulated from an independent Python closed form "
    "(fixed seed) with combined residual noise. The fit starts from displaced values "
    f"(CL 4.8, V 16, A0 48, larger Omega and residual scales), converged in {len(fit['iterations'])} iterations with "
    f"no conditional-mode failures, and lands within 3 standard errors of truth:",
    "",
    "| Parameter | Truth | Estimate | SE | z = (est − truth)/SE | Reset-blind control estimate |",
    "|---|---:|---:|---:|---:|---:|",
]
for r in rows:
    lines.append(f"| {r['parameter']} | {fmt(r['truth'])} | {fmt(r['estimate'])} | {fmt(r['se'])} | {r['z']:+.2f} | "
                 f"{fmt(r['control_estimate'])} ({r['control_z']:+.0f} SE) |")
lines += [
    "",
    "Omega diagonal (truth → estimate): " + ", ".join(
        f"{o['eta']} {o['truth']:.3g} → {o['estimate']:.3g}" for o in omega_rows)
    + ". Twenty-four subjects identify a covariance only loosely, so the check is a factor of 2, not a calibration claim.",
    "",
    f"Control: the same model and cohort with the `reset` records removed (the model ignores a reset the data "
    f"contain) reaches objective {control['objective']:.1f} against {fit['objective']:.1f} "
    f"({delta_objective:.0f} worse), {'converges' if control['converged'] else 'does not converge'} within its iteration "
    f"budget, and inflates `SIGMA_PROP` to {control_estimate['SIGMA_PROP']:.3g} (truth {truth['SIGMA_PROP']:.3g}) "
    "to absorb the misfit, so recovery is a property of honoring the baseline and reset, not of a forgiving model.",
    "",
    "Standard errors are the default delta-method natural-scale SE from `mantra uncertainty` (dense observed "
    "Hessian, no draws). This is a single-cohort regression fixture, not an estimator-calibration study.",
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
    print("initial_state fit recovery FAILED:")
    for f in failures:
        print("  -", f)
    sys.exit(1)
print("initial_state fit recovery ok:", ", ".join(f"{r['parameter']} z={r['z']:+.2f}" for r in rows),
      f"| control ΔOFV={delta_objective:.0f}")
