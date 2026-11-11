#!/usr/bin/env python3
"""Recovery of a model-computed rescue time (issue #194, stage 2).

The recovered model is `dA/dt = -k A` with a dose of 10 at 0 and a rescue dose of 5 at the
model-computed time `tau = TRES exp(ETA_T)` after the state start (`validation/model_events/
fixtures/rescue.model.json` with a model rule), `k = K exp(ETA_K)`. This script simulates
populations from the closed form with NumPy (no MANTRA code), fits each with `mantra fit` (the
default `rtr` under `LaplaceContinuous`) from a perturbed start, and fits the first replicate also
with a control that has no rescue rule. Observations are away from `tau`: every subject's `tau` lies
between the observations at 4 h and 8 h, so no subject's conditional mode can sit where `tau`
crosses an observation time (there the objective is discontinuous: a dose before an observation is
in it, a dose after is not, and a mode there is a discontinuity of the objective, not a stationary
point; the README says so).

It writes the starting and control models under `validation/model_events/fixtures/`, the summary
under `validation/model_events/reports/recovery.json` and the README's recovery table, and fails if
an estimate is further than its stated bound from the truth, a fit did not converge, an uncertainty
report is not qualified or the control fits as well.

`--check` writes nothing: it fails if the README is not what the committed report renders to.

Usage: model_events_recovery.py [ROOT] [--check] [--replicates N]
"""

import argparse
import copy
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/model_events")
MODEL = LAYER / "fixtures" / "rescue.model.json"
START = LAYER / "fixtures" / "recovery_start.model.json"
CONTROL = LAYER / "fixtures" / "recovery_control.model.json"
SUMMARY = LAYER / "reports" / "recovery.json"

SEED = 194
SUBJECTS = 40
REPLICATES = 8
TIMES = [0.5, 1.0, 2.0, 3.0, 4.0, 8.0, 9.0, 10.0, 12.0, 16.0, 20.0, 24.0]
TRUTH = {"K": 0.3, "TRES": 6.0, "SIGMA_PROP": 0.1, "omega_ETA_K": 0.09, "omega_ETA_T": 0.0025}
START_VALUES = {"K": 0.24, "TRES": 5.0, "SIGMA_PROP": 0.15, "omega_ETA_K": 0.15,
                "omega_ETA_T": 0.01}
# An estimate must lie within this many of its standard errors of the truth, and the mean relative
# error over the replicates within these bounds (the README states both).
Z_BOUND = 3.0
BIAS_BOUND = {"K": 0.03, "TRES": 0.02}
# The control without the rescue rule must have an objective at least this much larger.
CONTROL_GAP = 50.0
# At least this share of the uncertainty reports must be qualified (the README states why not all).
MIN_QUALIFIED_SHARE = 0.5


def amount(t, k, tau):
    a = 10.0 * math.exp(-k * t)
    if t > tau:
        a += 5.0 * math.exp(-k * (t - tau))
    return a


def simulate(seed):
    rng = np.random.default_rng(seed)
    records, row = [], 0
    for subject in range(1, SUBJECTS + 1):
        eta_k = rng.normal(0.0, math.sqrt(TRUTH["omega_ETA_K"]))
        eta_t = rng.normal(0.0, math.sqrt(TRUTH["omega_ETA_T"]))
        k = TRUTH["K"] * math.exp(eta_k)
        tau = TRUTH["TRES"] * math.exp(eta_t)
        assert 4.0 < tau < 8.0, "a subject's tau must lie between the observations at 4 h and 8 h"
        records.append({"subject": str(subject), "time": 0.0, "order": 0, "source_row": row,
                        "kind": "dose", "administration": "iv", "amount": 10.0})
        row += 1
        for t in TIMES:
            value = amount(t, k, tau) * (1.0 + TRUTH["SIGMA_PROP"] * rng.normal())
            records.append({"subject": str(subject), "time": t, "order": 1, "source_row": row,
                            "kind": "observation", "value": round(value, 10)})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}


def starting_models(root):
    model = json.loads((root / MODEL).read_text())
    science = model["scientific_model"]
    science["id"] = "model-events-recovery-start"
    for parameter in science["parameters"]:
        parameter["value"] = START_VALUES[parameter["id"]]
    science["random_effects"][0]["covariance"] = [[START_VALUES["omega_ETA_K"], 0.0],
                                                  [0.0, START_VALUES["omega_ETA_T"]]]
    control = copy.deepcopy(model)
    control["scientific_model"]["id"] = "model-events-recovery-control"
    control["scientific_model"].pop("model_events")
    # Without the rule the rescue time and its random effect inform nothing.
    science_control = control["scientific_model"]
    science_control["random_effects"][0]["effects"] = ["ETA_K"]
    science_control["random_effects"][0]["covariance"] = [[START_VALUES["omega_ETA_K"]]]
    science_control["parameters"] = [p for p in science_control["parameters"] if p["id"] != "TRES"]
    science_control["individual_parameters"] = [
        p for p in science_control["individual_parameters"] if p["id"] != "TRES_i"]
    return model, control


def fit(root, model_path, events_path, output):
    binary = root / "target" / "release" / "mantra"
    subprocess.run([str(binary), "fit", str(model_path), str(events_path), "--optimizer", "rtr",
                    "--max-iterations", "100", "--output", str(output)],
                   check=True, cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return json.loads(output.read_text())


def estimates(result):
    out = {}
    for entry in result["uncertainty"]["parameter_summaries"]:
        natural = entry["natural"]
        out[entry["descriptor"]["parameter"]] = (natural["estimate"], natural["standard_deviation"])
    return out


def run(root, replicates):
    start, control = starting_models(root)
    (root / START).write_bytes((json.dumps(start, indent=2) + "\n").encode())
    (root / CONTROL).write_bytes((json.dumps(control, indent=2) + "\n").encode())
    rows, control_row = [], None
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        for index in range(replicates):
            seed = SEED + index
            events = scratch / f"events_{index}.json"
            events.write_bytes(json.dumps(simulate(seed)).encode())
            result = fit(root, root / START, events, scratch / f"fit_{index}.json")
            found = estimates(result)
            row = {
                "seed": seed,
                "converged": bool(result["converged"]),
                "qualified": bool(result["uncertainty"]["qualification"]["qualified"]),
                "objective": result["objective"],
                "iterations": len(result["iterations"]) if "iterations" in result else None,
            }
            for name in ("K", "TRES"):
                estimate, sd = found[name]
                row[name] = {"estimate": estimate, "sd": sd,
                             "z": (estimate - TRUTH[name]) / sd,
                             "relative_error": (estimate - TRUTH[name]) / TRUTH[name]}
            row["omega_ETA_T"] = found["omega_variance[ETA_T]"][0]
            rows.append(row)
            if index == 0:
                result = fit(root, root / CONTROL, events, scratch / "control.json")
                control_row = {"seed": seed, "objective": result["objective"],
                               "converged": bool(result["converged"])}
    return {"truth": TRUTH, "start": START_VALUES, "subjects": SUBJECTS, "times": TIMES,
            "replicates": rows, "control": control_row}


def summarize(report):
    rows = report["replicates"]
    out = {}
    for name in ("K", "TRES"):
        errors = [r[name]["relative_error"] for r in rows]
        out[name] = {
            "mean_relative_error": sum(errors) / len(errors),
            "max_abs_z": max(abs(r[name]["z"]) for r in rows),
            "inside_95": sum(abs(r[name]["z"]) <= 1.96 for r in rows),
        }
    out["all_converged"] = all(r["converged"] for r in rows)
    out["qualified"] = sum(r["qualified"] for r in rows)
    out["replicates"] = len(rows)
    first = rows[0]
    out["control_gap"] = report["control"]["objective"] - first["objective"]
    return out


def verify(report, summary):
    problems = []
    if not summary["all_converged"]:
        problems.append("a fit did not converge")
    # An integrator fit is resolved only to the solver's tolerance: a fit may stop at the plateau
    # with its gradient above the tolerance, and its report is then (rightly) unqualified.
    if summary["qualified"] < MIN_QUALIFIED_SHARE * summary["replicates"]:
        problems.append(f"only {summary['qualified']} of {summary['replicates']} uncertainty "
                        "reports are qualified")
    for name in ("K", "TRES"):
        if summary[name]["max_abs_z"] > Z_BOUND:
            problems.append(f"{name}: an estimate is {summary[name]['max_abs_z']:.2f} standard "
                            f"errors from the truth (bound {Z_BOUND})")
        if abs(summary[name]["mean_relative_error"]) > BIAS_BOUND[name]:
            problems.append(f"{name}: the mean relative error "
                            f"{summary[name]['mean_relative_error']:.3%} breaks {BIAS_BOUND[name]:.0%}")
    if summary["control_gap"] < CONTROL_GAP:
        problems.append(f"the control without the rule fits within {summary['control_gap']:.1f} of it")
    if problems:
        raise SystemExit("; ".join(problems))


def block(report):
    summary = summarize(report)
    rows = []
    for name in ("K", "TRES"):
        rows.append([name, f"{TRUTH[name]:g}", f"{START_VALUES[name]:g}",
                     f"{summary[name]['mean_relative_error']:+.2%}",
                     f"{summary[name]['max_abs_z']:.2f}",
                     f"{summary[name]['inside_95']} / {len(report['replicates'])}"])
    text = table(["parameter", "truth", "start", "mean relative error",
                  "max |z|", "inside the 95% interval"],
                 ["---", "---:", "---:", "---:", "---:", "---:"], rows)
    text += (
        f"\n\n{len(report['replicates'])} replicates of {report['subjects']} subjects. "
        f"Every fit converged: {summary['all_converged']}; uncertainty reports qualified: "
        f"{summary['qualified']} of {len(report['replicates'])} (the others stopped at the trust "
        "region's plateau with the gradient above its tolerance, which a fit resolved only to an "
        "integrator's tolerance can do, and are unqualified by name). The control without the "
        "rescue rule has an objective "
        f"{summary['control_gap']:.1f} higher on the first replicate's data. Bounds: |z| at most "
        f"{Z_BOUND:g}, mean relative error at most {BIAS_BOUND['K']:.0%} (K) and "
        f"{BIAS_BOUND['TRES']:.0%} (TRES), control gap at least {CONTROL_GAP:g}."
    )
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    args = parser.parse_args()
    root = Path(args.root)
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    if args.check:
        report = json.loads((root / SUMMARY).read_text())
        verify(report, summarize(report))
        rendered = replace_block(text, "model-events-recovery", block(report), readme)
        if rendered != text:
            raise SystemExit(f"{readme} is not what {SUMMARY} renders to; run model_events_recovery.py")
        return
    report = run(root, args.replicates)
    verify(report, summarize(report))
    (root / SUMMARY).write_bytes((json.dumps(report, indent=2) + "\n").encode())
    readme.write_bytes(replace_block(text, "model-events-recovery", block(report),
                                     readme).encode())


if __name__ == "__main__":
    main()
