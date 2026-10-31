#!/usr/bin/env python3
"""Recovery of a switch instant that moves with the parameters (issue #303, Stage 5).

The recovered model is the kink `dA/dt = (R / TLAG) relu(t - T) - k A` with `T = TLAG exp(ETA_T)`
and `k = K exp(ETA_K)`, a dose of 10 at 0 (`validation/clocks/fixtures/moving_switch.model.json`
with the kink input). This script simulates a population from the closed form with NumPy (no
MANTRA code), fits it with `mantra fit` (the default optimizer) from a perturbed start, and fits
the same data with a control model whose lag has no random effect. It writes the data and the two
starting models under `validation/clocks/fixtures/`, the fits under `validation/clocks/reports/`,
the recovery table into the README, and fails if an estimate is further than its stated bound from
the truth or the control fits as well.

It also measures the jump `dA/dt = H(t - T) R exp(c t) - k A` on data simulated the same way: a
right-hand side that jumps at a moving instant gives each sample's prediction a kink in `T` where
`T` crosses the sample's time, so a subject's conditional mode can sit on one. The table reports
how many subjects' modes do at the truth, and whether the fit runs.

`--check` writes nothing: it fails if the README is not what the committed reports render to.

Usage: clocks_switch_recovery.py [ROOT] [--check]
"""

import argparse
import copy
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_parallel_readmes import replace_block, table  # noqa: E402

LAYER = Path("validation/clocks")
MODEL = LAYER / "fixtures" / "moving_switch.model.json"
EVENTS = LAYER / "fixtures" / "switch_recovery.events.json"
JUMP_EVENTS = LAYER / "fixtures" / "switch_recovery_jump.events.json"
JUMP_START = LAYER / "fixtures" / "switch_recovery_jump_start.model.json"
JUMP_TRUTH = LAYER / "fixtures" / "switch_recovery_jump_truth.model.json"
JUMP_EVALUATION = LAYER / "reports" / "switch_recovery_jump_evaluation.json"
SMOOTHED_START = LAYER / "fixtures" / "switch_recovery_jump_smoothed_start.model.json"
SMOOTHED_FIT = LAYER / "reports" / "switch_recovery_jump_smoothed_fit.json"
# The owner's smoothing of the jump (Stage 5), as the README states it.
SMOOTHING_WIDTH = 0.5
START = LAYER / "fixtures" / "switch_recovery_start.model.json"
CONTROL = LAYER / "fixtures" / "switch_recovery_no_eta_t.model.json"
FIT = LAYER / "reports" / "switch_recovery_fit.json"
CONTROL_FIT = LAYER / "reports" / "switch_recovery_control_fit.json"
SUMMARY = LAYER / "reports" / "switch_recovery.json"

SEED = 303
SUBJECTS = 40
TIMES = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0, 12.0, 16.0, 20.0,
         24.0]
TRUTH = {"K": 0.3, "R": 5.0, "C": 0.05, "TLAG": 6.0, "SIGMA_PROP": 0.1,
         "omega_ETA_K": 0.09, "omega_ETA_T": 0.04}
START_VALUES = {"K": 0.24, "R": 4.0, "C": 0.04, "TLAG": 5.2, "SIGMA_PROP": 0.15,
                "omega_ETA_K": 0.15, "omega_ETA_T": 0.08}
# An estimate must lie within this many of its standard errors of the truth (and the README says so).
BOUND = 3.0


def jump_amount(t, k, tau, r=TRUTH["R"], c=TRUTH["C"]):
    a = 10.0 * math.exp(-k * t)
    if t >= tau:
        a += r / (k + c) * (math.exp(c * t) - math.exp((k + c) * tau - k * t))
    return a


def kink_amount(t, k, tau):
    a = 10.0 * math.exp(-k * t)
    if t > tau:
        u = t - tau
        a += TRUTH["R"] / TRUTH["TLAG"] * (u / k - (1.0 - math.exp(-k * u)) / k ** 2)
    return a


def simulate(amount, seed=SEED):
    rng = np.random.default_rng(seed)
    records = []
    row = 0
    for subject in range(1, SUBJECTS + 1):
        eta_k = rng.normal(0.0, math.sqrt(TRUTH["omega_ETA_K"]))
        eta_t = rng.normal(0.0, math.sqrt(TRUTH["omega_ETA_T"]))
        k = TRUTH["K"] * math.exp(eta_k)
        tau = TRUTH["TLAG"] * math.exp(eta_t)
        records.append({"subject": str(subject), "time": 0.0, "order": 0, "source_row": row,
                        "kind": "dose", "administration": "iv", "amount": 10.0})
        row += 1
        for t in TIMES:
            value = amount(t, k, tau) * (1.0 + TRUTH["SIGMA_PROP"] * rng.normal())
            records.append({"subject": str(subject), "time": t, "order": 1, "source_row": row,
                            "kind": "observation", "value": round(value, 10)})
            row += 1
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
            "records": records}


def starting_models(root):
    model = kink_model(root)
    science = model["scientific_model"]
    for parameter in science["parameters"]:
        parameter["value"] = START_VALUES[parameter["id"]]
    science["random_effects"][0]["covariance"] = [[START_VALUES["omega_ETA_K"], 0.0],
                                                  [0.0, START_VALUES["omega_ETA_T"]]]
    control = copy.deepcopy(model)
    science = control["scientific_model"]
    science["id"] = "clocks-moving-switch-no-eta-t"
    science["random_effects"][0]["effects"] = ["ETA_K"]
    science["random_effects"][0]["covariance"] = [[START_VALUES["omega_ETA_K"]]]
    for parameter in science["individual_parameters"]:
        if parameter["id"] == "TLAG_i":
            parameter["expression"] = {"op": "fixed", "id": "TLAG"}
    return model, control


def kink_model(root):
    model = json.loads((root / MODEL).read_text())
    time = {"op": "time", "unit": {"symbol": "h"}}
    model["scientific_model"]["components"][0]["derivatives"][0]["left"] = {
        "op": "divide",
        "numerator": {"op": "multiply", "args": [
            {"op": "fixed", "id": "R"},
            {"op": "relu", "arg": {"op": "subtract", "left": time,
                                    "right": {"op": "individual", "id": "TLAG_i"}}}]},
        "denominator": {"op": "fixed", "id": "TLAG"}}
    # The kink reads no `C`: an unread parameter would carry no information.
    model["scientific_model"]["parameters"] = [
        p for p in model["scientific_model"]["parameters"] if p["id"] != "C"]
    return model


def jump_models(root):
    truth = json.loads((root / MODEL).read_text())
    start = copy.deepcopy(truth)
    science = start["scientific_model"]
    for parameter in science["parameters"]:
        parameter["value"] = START_VALUES[parameter["id"]]
    science["random_effects"][0]["covariance"] = [[START_VALUES["omega_ETA_K"], 0.0],
                                                  [0.0, START_VALUES["omega_ETA_T"]]]
    smoothed = copy.deepcopy(start)
    smoothed["scientific_model"]["components"][0]["derivatives"][0]["left"]["smoothing"] = {
        "width": SMOOTHING_WIDTH, "unit": {"symbol": "h"}}
    return truth, start, smoothed


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=1) + "\n").encode())


def fit(root, model, output, events=EVENTS, check=True, extra=()):
    completed = subprocess.run(["./target/release/mantra", "fit", str(model), str(events),
                                "--output", str(output), *extra], cwd=root, check=check,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return completed.returncode, completed.stderr.strip()


def jump_study(root):
    """The jump on its own data: where each subject's conditional mode puts `T` at the truth,
    and whether a fit from the perturbed start runs."""
    evaluation = subprocess.run(
        ["./target/release/mantra", "evaluate-population", str(JUMP_TRUTH), str(JUMP_EVENTS),
         "--capture-failures"], cwd=root, check=True, capture_output=True, text=True).stdout
    write_json(root / JUMP_EVALUATION, json.loads(evaluation))
    code, message = fit(root, JUMP_START, LAYER / "reports" / "switch_recovery_jump_fit.json",
                        JUMP_EVENTS, check=False)
    return {"fit_exit_code": code, "fit_message": message.splitlines()[-1] if message else ""}


def jump_summary(root, run):
    evaluation = json.loads((root / JUMP_EVALUATION).read_text())
    at_sample = []
    for subject in evaluation["subjects"]:
        tau = TRUTH["TLAG"] * math.exp(subject["eta"][1])
        if any(abs(tau - t) < 1e-6 for t in TIMES):
            at_sample.append({"subject": subject["subject"], "T": tau,
                              "gradient_norm": subject["gradient_norm"]})
    return {"subjects": evaluation["total_subjects"],
            "failed_subjects": evaluation["failed_subjects"],
            "modes_at_a_sample_time": at_sample, **run}


def recovered(result, skip=()):
    summaries = {row["descriptor"]["parameter"]: row["natural"]
                 for row in result["uncertainty"]["parameter_summaries"]}
    rows = []
    for name, truth in TRUTH.items():
        if name in skip:
            continue
        if name.startswith("omega_"):
            effect = name.removeprefix("omega_")
            block = result["model"]["random_effects"][0]
            index = block["effects"].index(effect)
            estimate = block["covariance"][index][index]
            key = f"omega_variance[{effect}]"
        else:
            estimate = next(p["value"] for p in result["model"]["parameters"] if p["id"] == name)
            key = name
        error = summaries[key]["standard_deviation"] if key in summaries else None
        rows.append({"parameter": name, "truth": truth, "start": START_VALUES[name],
                     "estimate": estimate, "standard_error": error,
                     "z": None if error is None else (estimate - truth) / error})
    return rows


def summarize(root, jump):
    result = json.loads((root / FIT).read_text())
    control = json.loads((root / CONTROL_FIT).read_text())
    rows = recovered(result, skip=("C",))
    smoothed = json.loads((root / SMOOTHED_FIT).read_text())
    jump["smoothed"] = {
        "width": SMOOTHING_WIDTH, "converged": smoothed["converged"],
        "objective": smoothed["objective"],
        "qualified": smoothed["uncertainty"]["qualification"]["qualified"],
        "rows": recovered(smoothed),
    }
    return {
        "subjects": SUBJECTS, "seed": SEED, "times": TIMES,
        "fit": {"converged": result["converged"], "objective": result["objective"],
                "iterations": result["iterations"],
                "qualified": result["uncertainty"]["qualification"]["qualified"]},
        "control": {"converged": control["converged"], "objective": control["objective"],
                    "omega_ETA_K": control["model"]["random_effects"][0]["covariance"][0][0]},
        "rows": rows,
        "jump": jump,
    }


def verify(summary):
    failures = []
    if not summary["fit"]["converged"]:
        failures.append("the fit did not converge")
    if not summary["fit"]["qualified"]:
        failures.append("the fit's uncertainty is not qualified")
    for row in summary["rows"]:
        if row["z"] is None:
            failures.append(f"{row['parameter']} has no standard error")
        elif abs(row["z"]) > BOUND:
            failures.append(f"{row['parameter']} is {row['z']:.2f} standard errors from the truth")
    # Without ETA_T the control cannot place each subject's switch: its objective is worse by far.
    if summary["control"]["objective"] - summary["fit"]["objective"] < 10.0:
        failures.append("the control without ETA_T fits nearly as well")
    # The smoothed jump on the jump's own data recovers, as the README states.
    smoothed = summary["jump"]["smoothed"]
    if not (smoothed["converged"] and smoothed["qualified"]):
        failures.append("the smoothed jump's fit did not converge with a qualified report")
    for row in smoothed["rows"]:
        if row["z"] is None or abs(row["z"]) > BOUND:
            failures.append(f"smoothed jump: {row['parameter']} is not within {BOUND} SE of the truth")
    # The jump's finding, as the README states it: some subject's mode sits on a sample time.
    if not summary["jump"]["modes_at_a_sample_time"]:
        failures.append("no jump subject's conditional mode sits at a sample time")
    if failures:
        raise SystemExit("validation/clocks switch recovery:\n  " + "\n  ".join(failures))


def recovery_block(summary):
    rows = [[f"`{row['parameter']}`", f"{row['truth']:g}", f"{row['start']:g}",
             f"{row['estimate']:.4g}",
             "—" if row["standard_error"] is None else f"{row['standard_error']:.2g}",
             "—" if row["z"] is None else f"{row['z']:+.2f}"]
            for row in summary["rows"]]
    fit, control = summary["fit"], summary["control"]
    rows.append(["objective", "", "", f"{fit['objective']:.2f}", "", ""])
    rows.append([f"control without `ETA_T`: objective (`omega_ETA_K` {control['omega_ETA_K']:.3g})",
                 "", "", f"{control['objective']:.2f}", "", ""])
    return table(["Parameter", "Truth", "Start", "Estimate", "Standard error",
                  "(estimate - truth) / SE"],
                 ["---", "---:", "---:", "---:", "---:", "---:"], rows)


def jump_block(summary):
    jump = summary["jump"]
    modes = jump["modes_at_a_sample_time"]
    return table(
        ["Jump, on its own data", "Result"],
        ["---", "---"],
        [["subjects whose conditional mode at the truth puts `T` on a sample time",
          f"{len(modes)} of {jump['subjects']}: "
          + ", ".join(f"{m['subject']} (T = {m['T']:.6g}, gradient {m['gradient_norm']:.2g})"
                      for m in modes)],
         ["subjects that failed at the truth", str(jump["failed_subjects"])],
         ["fit from the perturbed start",
          "converged" if jump["fit_exit_code"] == 0
          else "refused: " + jump["fit_message"].replace("|", "\\|")]])


def smoothed_block(summary):
    smoothed = summary["jump"]["smoothed"]
    rows = [[f"`{row['parameter']}`", f"{row['truth']:g}", f"{row['estimate']:.4g}",
             f"{row['standard_error']:.2g}", f"{row['z']:+.2f}"]
            for row in smoothed["rows"]]
    rows.append(["objective", "", f"{smoothed['objective']:.2f}", "", ""])
    return table([f"Jump data, smoothed model (width {smoothed['width']:g} h)", "Truth",
                  "Estimate", "Standard error", "(estimate - truth) / SE"],
                 ["---", "---:", "---:", "---:", "---:"], rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    readme = root / LAYER / "README.md"
    text = readme.read_text()
    if args.check:
        summary = json.loads((root / SUMMARY).read_text())
        verify(summary)
        rendered = replace_block(text, "clocks-switch-recovery", recovery_block(summary), readme)
        rendered = replace_block(rendered, "clocks-switch-jump", jump_block(summary), readme)
        rendered = replace_block(rendered, "clocks-switch-smoothed", smoothed_block(summary),
                                 readme)
        if rendered != text:
            raise SystemExit(f"{readme} is not what its reports render to; run "
                             "clocks_switch_recovery.py")
        return
    write_json(root / EVENTS, simulate(kink_amount))
    write_json(root / JUMP_EVENTS, simulate(jump_amount))
    model, control = starting_models(root)
    write_json(root / START, model)
    write_json(root / CONTROL, control)
    truth, start, smoothed = jump_models(root)
    write_json(root / JUMP_TRUTH, truth)
    write_json(root / JUMP_START, start)
    write_json(root / SMOOTHED_START, smoothed)
    fit(root, SMOOTHED_START, SMOOTHED_FIT, JUMP_EVENTS)
    fit(root, START, FIT)
    fit(root, CONTROL, CONTROL_FIT)
    summary = summarize(root, jump_summary(root, jump_study(root)))
    write_json(root / SUMMARY, summary)
    rendered = replace_block(text, "clocks-switch-recovery", recovery_block(summary), readme)
    rendered = replace_block(rendered, "clocks-switch-jump", jump_block(summary), readme)
    rendered = replace_block(rendered, "clocks-switch-smoothed", smoothed_block(summary), readme)
    readme.write_bytes(rendered.encode())
    verify(summary)


if __name__ == "__main__":
    main()
