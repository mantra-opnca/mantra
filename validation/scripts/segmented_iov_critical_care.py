#!/usr/bin/env python3
"""A critical-care-style synthetic clearance example for segmented IOV (issue #293).

A method fixture, not a clinical dosing claim, and not a reproduction of any published patient
data. Each patient of a vancomycin-like one-compartment model receives intermittent infusions at
irregular times (a nominal 12 h interval jittered by up to 2.5 h, some doses held, some infused over
2 h instead of 1 h) and is sampled by sparse trough and peak monitoring. The patient's clearance
changes abruptly at up to two times that are not observed and fall between doses, never on a
candidate cut:

    CL(t) = CL * RF(t)^0.75 * exp(eta + kappa_segment(t))

At each change the renal function `RF` moves by a random factor and the occasion effect `kappa` is
redrawn. The renal function is measured each morning as `RFN`, lagging it by 12 h and with 10%
measurement error: informative about a change, but not a label of its time.

The simulation is this script's own (the one-compartment infusion solution interval by interval,
numpy's RNG). Each replicate is fitted by the `mantra` binary with `RFN` as a time-varying
covariate, `CL_i = CL RFN^THETA_CR exp(...)`, in four arms:

- `covariate_only`: no occasion block;
- `daily_occasions`: the ordinary occasion model with a boundary at each morning's measurement, a
  common practice when the change times are unknown;
- `segmented_fixed_law`: `SegmentedIovMixtureLaplace`, cuts before doses, `Kmax = 2`, the count law
  fixed at the truth's;
- `segmented_fitted_law`: the same, the count law fitted from uniform.

It reports each arm's estimates against the truth, and for the segmented arms, per patient, the
posterior on a change and where the inclusion mass lies against the true change times. Writes
`validation/segmented_iov/reports/critical_care[_smoke].json`.

    python3 validation/scripts/segmented_iov_critical_care.py [ROOT] --mode smoke|full
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_tier import add_mode_argument, report_path  # noqa: E402

LAYER = "validation/segmented_iov"
TRUTH = {"CL": 4.0, "V": 50.0, "THETA_CR": 0.75, "SIGMA_ADD": 1.0, "omega2": 0.09, "pi2": 0.16,
         "count": [0.4, 0.4, 0.2], "renal_shift_sd": 0.35, "renal_baseline_sd": 0.25,
         "lab_error_sd": 0.1, "lab_lag": 12.0}
START = {"CL": 3.0, "V": 40.0, "THETA_CR": 0.5, "SIGMA_ADD": 1.5, "omega2": 0.05, "pi2": 0.05}
UNIFORM_LAW = [1 / 3, 1 / 3, 1 / 3]
HORIZON = 96.0
LABS = [0.0, 24.0, 48.0, 72.0]
TIERS = {"smoke": {"replicates": 1, "patients": 16},
         "full": {"replicates": 20, "patients": 30}}
REQUEST = {
    "schema_version": "mantra.segmentation-request/v1alpha1",
    "support": {"candidates": {"kind": "before_records", "kinds": ["dose"]},
                "min_records_per_segment": 2, "min_included_observations_per_segment": 1,
                "max_configurations": 200},
    "analysis": {"kind": "mixture"},
}
DAILY_LEVEL = {"occasion": {"trigger": {"kind": "series_change", "series": "day"},
                            "sharing": {"mode": "independent"},
                            "before_first_boundary": "join_first"}}


def model(values, level):
    random_effects = [{"id": "IIV", "effects": ["ETA_CL"], "covariance": [[values["omega2"]]]}]
    exponent = {"op": "random_effect", "id": "ETA_CL"}
    if level is not None:
        random_effects.append({"id": "IOV", "effects": ["KAPPA_CL"],
                               "covariance": [[values["pi2"]]], "level": level})
        exponent = {"op": "add", "args": [exponent, {"op": "random_effect", "id": "KAPPA_CL"}]}
    clearance = {"op": "multiply", "args": [
        {"op": "fixed", "id": "CL"},
        {"op": "pow", "base": {"op": "covariate", "id": "RFN"},
         "exponent": {"op": "fixed", "id": "THETA_CR"}},
        {"op": "exp", "arg": exponent}]}
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "segmented-iov-critical-care",
            "parameters": [
                {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "THETA_CR", "value": values["THETA_CR"], "unit": {"symbol": "1"}, "domain": "real", "role": "structural"},
                {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": random_effects,
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": clearance},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "fixed", "id": "V"}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i",
                            "volume": "V_i", "routes": {"iv": {}}}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
        },
        "data_bindings": [],
        "capability_requirements": [],
        "extensions": {},
    }


def segmented_level(count, fitted):
    law = ({"kind": "truncated_categorical", "initial": count} if fitted
           else {"kind": "fixed", "probabilities": count})
    return {"inferred_occasion": {
        "max_breakpoints": len(count) - 1, "count_law": law,
        "location_law": {"kind": "uniform_over_admissible_cut_sets"},
        # A held dose can leave a patient too few doses for two cuts: the count law is renormalized
        # over the counts the patient's design admits (under `error` such a patient is refused).
        "inadmissible_count": "renormalize"}}


# ------------------------------------------------------------------------------------------------
# Simulation
# ------------------------------------------------------------------------------------------------


def change_times(rng, count):
    """`count` change times uniform in (10, 86) h, at least 18 h apart (by rejection)."""
    while True:
        times = sorted(rng.uniform(10.0, 86.0, size=count))
        if all(b - a >= 18.0 for a, b in zip(times, times[1:])):
            return [float(t) for t in times]


def regimen(rng):
    """Infusion starts and durations: a nominal 12 h interval jittered by up to 2.5 h, a held dose
    (the interval doubled) with probability 0.15, a 2 h infusion with probability 0.3."""
    doses, time = [], 0.0
    while time < HORIZON - 6.0:
        doses.append((time, 2.0 if rng.uniform() < 0.3 else 1.0))
        interval = 12.0 + rng.uniform(-2.5, 2.5)
        if rng.uniform() < 0.15:
            interval *= 2.0
        time += interval
    return doses


def sampling(rng, doses):
    """Troughs 0.5 h before a later dose (probability 0.7), a peak 1 h after every third infusion
    ends, and at least one record more than 2 h after the first infusion."""
    times = []
    for index, (start, duration) in enumerate(doses):
        if index > 0 and rng.uniform() < 0.7:
            times.append(start - 0.5)
        if index % 3 == 0:
            times.append(start + duration + 1.0)
    return sorted(times)


def concentration_path(patient, times):
    """The concentration at each time in `times`: the one-compartment solution with every rate and
    infusion constant between consecutive event times."""
    breaks = sorted({0.0, *times, *patient["changes"],
                     *(s for s, _ in patient["doses"]), *(s + d for s, d in patient["doses"])})
    values, amount, last = {}, 0.0, 0.0
    for t in breaks:
        dt = t - last
        if dt > 0.0:
            middle = 0.5 * (last + t)
            k = clearance(patient, middle) / TRUTH["V"]
            rate = sum(1000.0 / d for s, d in patient["doses"] if s <= middle < s + d)
            decay = math.exp(-k * dt)
            amount = amount * decay + rate / k * (1.0 - decay)
        last = t
        values[t] = amount / TRUTH["V"]
    return [values[t] for t in times]


def segment_at(patient, time):
    return sum(1 for c in patient["changes"] if c <= time)


def renal_function(patient, time):
    return patient["renal"][segment_at(patient, time)]


def clearance(patient, time):
    return (TRUTH["CL"] * renal_function(patient, time) ** TRUTH["THETA_CR"]
            * math.exp(patient["eta"] + patient["kappa"][segment_at(patient, time)]))


def simulate(seed, patients):
    """The events with measured labs, the same events with error-free labs (the control), the truth,
    and each patient's generative state (for the true concentration curves)."""
    rng = np.random.default_rng(seed)
    records, truth, row, states = [], [], 0, []
    for p in range(patients):
        count = int(rng.choice(3, p=TRUTH["count"]))
        changes = change_times(rng, count)
        renal = [math.exp(rng.normal(0.0, TRUTH["renal_baseline_sd"]))]
        for _ in changes:
            renal.append(renal[-1] * math.exp(rng.normal(0.0, TRUTH["renal_shift_sd"])))
        patient = {"changes": changes, "renal": renal,
                   "eta": rng.normal(0.0, math.sqrt(TRUTH["omega2"])),
                   "kappa": list(rng.normal(0.0, math.sqrt(TRUTH["pi2"]), size=count + 1)),
                   "doses": regimen(rng)}
        times = sampling(rng, patient["doses"])
        name = f"p{p:03d}"
        rows = []
        for day, lab in enumerate(LABS):
            when = lab if day == 0 else lab + rng.uniform(-1.0, 1.0)
            exact = renal_function(patient, max(when - TRUTH["lab_lag"], 0.0))
            measured = exact * math.exp(rng.normal(0.0, TRUTH["lab_error_sd"]))
            rows.append({"subject": name, "time": when, "order": -2, "kind": "series_event",
                         "series": "RFN", "value": round(float(measured), 6),
                         "exact": round(float(exact), 6)})
            rows.append({"subject": name, "time": when, "order": -1, "kind": "series_event",
                         "series": "day", "value": str(day)})
        for start, duration in patient["doses"]:
            rows.append({"subject": name, "time": start, "order": 0, "kind": "dose",
                         "administration": "iv", "amount": 1000.0, "rate": 1000.0 / duration,
                         "duration": duration})
        for t, c in zip(times, concentration_path(patient, times)):
            rows.append({"subject": name, "time": t, "order": 1, "kind": "observation",
                         "value": round(c + TRUTH["SIGMA_ADD"] * rng.normal(), 6)})
        rows.sort(key=lambda r: (r["time"], r["order"]))
        for r in rows:
            r["source_row"] = row
            row += 1
        records.extend(rows)
        truth.append({"subject": name, "count": count, "changes": changes,
                      "doses": [s for s, _ in patient["doses"]], "renal": renal})
        states.append(patient)
    exact_records = []
    for r in records:
        r = dict(r)
        if "exact" in r:
            r["value"] = r.pop("exact")
        exact_records.append(r)
    records = [{k: v for k, v in r.items() if k != "exact"} for r in records]
    events = {"schema_version": "mantra.events/v1alpha5",
              "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
              "series": [{"id": "RFN", "value": {"type": "numeric", "unit": "1", "lower": 0.0},
                          "missingness": {"policy": "forbidden"}},
                         {"id": "day", "value": {"type": "categorical", "levels": ["0", "1", "2", "3"]},
                          "missingness": {"policy": "forbidden"}}],
              "records": records}
    exact_events = {**events, "records": exact_records}
    return events, exact_events, truth, states


# ------------------------------------------------------------------------------------------------
# Fitting
# ------------------------------------------------------------------------------------------------


def fit(root, directory, name, package, events, request=None):
    paths = {key: directory / f"{name}.{key}.json" for key in ("model", "events", "request", "fit")}
    paths["model"].write_bytes(json.dumps(package).encode())
    paths["events"].write_bytes(json.dumps(events).encode())
    command = [str(root / "target/release/mantra"), "fit", str(paths["model"]), str(paths["events"]),
               "--max-iterations", "200", "--output", str(paths["fit"])]
    if request is not None:
        paths["request"].write_bytes(json.dumps(request).encode())
        command += ["--segmentation-request", str(paths["request"])]
    completed = subprocess.run(command, capture_output=True, text=True, cwd=root)
    if completed.returncode != 0:
        return {"failed": completed.stderr.strip().splitlines()[-1] if completed.stderr else "failed"}
    return json.loads(paths["fit"].read_text())


def estimates(result):
    if "failed" in result:
        return {"failed": result["failed"]}
    model = result["model"]
    values = {p["id"]: p["value"] for p in model["parameters"]}
    blocks = {b["id"]: b for b in model["random_effects"]}
    out = {"objective": result["objective"], "converged": result["converged"],
           **{key: values[key] for key in ("CL", "V", "THETA_CR", "SIGMA_ADD")},
           "omega2": blocks["IIV"]["covariance"][0][0]}
    if "IOV" in blocks:
        out["pi2"] = blocks["IOV"]["covariance"][0][0]
        level = blocks["IOV"]["level"]
        if "inferred_occasion" in level:
            out["count"] = level["inferred_occasion"]["count_law"].get("initial")
    return out


def subject_rows(result, truth):
    """Per patient: the posterior on a change and where the inclusion mass lies. A true change's
    own candidate is the first dose at or after it, where the occasion effect can first switch."""
    if "report" not in result:
        return []
    by_subject = {s["subject"]: s for s in result["report"]["subjects"]}
    rows = []
    for t in truth:
        s = by_subject[t["subject"]]
        inclusion = [(c["time"], c["posterior"]) for c in s["inclusion"]]
        own = []
        for change in t["changes"]:
            after = [time for time, _ in inclusion if time >= change]
            own.append(min(after) if after else None)
        rows.append({
            "subject": t["subject"], "true_count": t["count"], "true_changes": t["changes"],
            "prior_by_count": s["prior_by_count"], "posterior_by_count": s["posterior_by_count"],
            "inclusion": inclusion,
            "mass_at_own_candidate": sum(p for time, p in inclusion if time in own),
            "mass_elsewhere": sum(p for time, p in inclusion if time not in own),
            "series_events": [[e["time"], e["series"], e.get("cut_at_first_candidate_after")]
                              for e in s.get("series_events", []) if e["series"] == "RFN"],
        })
    return rows


def run(root, mode):
    tier = TIERS[mode]
    replicates = []
    with tempfile.TemporaryDirectory(prefix="segmented-iov-critical-care-") as scratch:
        directory = Path(scratch)
        for replicate in range(tier["replicates"]):
            seed = 20261204 + replicate
            events, exact_events, truth, states = simulate(seed, tier["patients"])
            name = f"r{replicate}"
            covariate = fit(root, directory, f"{name}-cov", model(START, None), events)
            daily = fit(root, directory, f"{name}-daily", model(START, DAILY_LEVEL), events)
            arms = {
                "covariate_only": estimates(covariate),
                # The control: the same patients with error-free labs.
                "covariate_only_exact_labs": estimates(fit(root, directory, f"{name}-exact",
                                                           model(START, None), exact_events)),
                "daily_occasions": estimates(daily),
            }
            fixed = fit(root, directory, f"{name}-fixed",
                        model(START, segmented_level(TRUTH["count"], False)), events, REQUEST)
            fitted = fit(root, directory, f"{name}-fitted",
                         model(START, segmented_level(UNIFORM_LAW, True)), events, REQUEST)
            arms["segmented_fixed_law"] = estimates(fixed)
            arms["segmented_fitted_law"] = estimates(fitted)
            replicates.append({"replicate": replicate, "seed": seed, "arms": arms, "truth": truth,
                               "subjects_fixed_law": subject_rows(fixed, truth),
                               "subjects_fitted_law": subject_rows(fitted, truth)})
            if replicate == 0:
                example = profiles(root, directory, events, truth, states,
                                   {"covariate_only": covariate, "daily_occasions": daily,
                                    "segmented_fitted_law": fitted})
            print(f"replicate {replicate}: " + ", ".join(
                f"{arm}={'failed' if 'failed' in e else round(e['CL'], 3)}"
                for arm, e in arms.items()), flush=True)
    return {"schema": "mantra.validation.segmented-iov-critical-care/v1", "issue": 293, "mode": mode,
            "truth": TRUTH, "start": START, "request": REQUEST, "labs": LABS, "horizon": HORIZON,
            **tier, "replicates": replicates, "summary": summarize(replicates),
            "profiles": example}


TRACE_REQUEST = {
    "schema_version": "mantra.output-trace-request/v1alpha1",
    "context": {"kind": "conditional_modes", "source": "population_evaluation"},
    "schedule": {"kind": "grid", "start": 0.0, "end": HORIZON, "step": 0.5, "event_side": "after"},
    "row_quantities": [{"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}},
                       {"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL_i"}}],
}


def traces(root, directory, name, scientific_model, events):
    """The individual concentration and clearance on the half-hour grid under `scientific_model` at
    the patient's conditional modes (`mantra evaluate-population`, then `mantra outputs`)."""
    package = {"schema_version": "mantra.model-package/v1alpha5", "scientific_model": scientific_model,
               "data_bindings": [], "capability_requirements": [], "extensions": {}}
    paths = {key: directory / f"{name}.{key}.json"
             for key in ("model", "events", "request", "evaluation")}
    paths["model"].write_bytes(json.dumps(package).encode())
    paths["events"].write_bytes(json.dumps(events).encode())
    paths["request"].write_bytes(json.dumps(TRACE_REQUEST).encode())
    binary = str(root / "target/release/mantra")
    evaluation = subprocess.run([binary, "evaluate-population", str(paths["model"]),
                                 str(paths["events"])], capture_output=True, text=True, cwd=root)
    if evaluation.returncode != 0:
        return {"failed": evaluation.stderr.strip().splitlines()[-1]}
    paths["evaluation"].write_bytes(evaluation.stdout.encode())
    done = subprocess.run([binary, "outputs", str(paths["model"]), str(paths["events"]),
                           str(paths["request"]), "--evaluation", str(paths["evaluation"])],
                          capture_output=True, text=True, cwd=root)
    if done.returncode != 0:
        return {"failed": done.stderr.strip().splitlines()[-1]}
    rows = json.loads(done.stdout)["rows"]
    value = {q: [next((v["value"] for v in r["values"] if v["id"] == q and v["status"] == "ok"), None)
                 for r in rows] for q in ("conc", "cl")}
    return {"concentration": value["conc"], "clearance": value["cl"]}


def profiles(root, directory, events, truth, states, fits):
    """The first patient of replicate 0 with no, one and two true changes: observations, the true
    concentration and clearance, and each arm's individual prediction of both on a half-hour grid
    (output traces at the arm's conditional modes). The segmented arm's is under each patient's MAP
    segmentation, its cuts written as an observed occasion series, with every candidate's posterior
    inclusion probability beside it."""
    chosen = []
    for count in range(3):
        chosen += [t["subject"] for t in truth if t["count"] == count][:1]
    grid = [0.5 * i for i in range(int(2 * HORIZON) + 1)]
    out = []
    for subject in chosen:
        index = next(i for i, t in enumerate(truth) if t["subject"] == subject)
        records = [dict(r) for r in events["records"] if r["subject"] == subject]
        document = {**events, "records": records}
        predictions = {}
        for arm in ("covariate_only", "daily_occasions"):
            if "failed" not in fits[arm]:
                predictions[arm] = traces(root, directory, f"profile-{subject}-{arm}",
                                          fits[arm]["model"], document)
        segmented = fits["segmented_fitted_law"]
        map_cuts, inclusion = [], []
        if "failed" not in segmented:
            report = next(s for s in segmented["report"]["subjects"] if s["subject"] == subject)
            time_of = {r["source_row"]: r["time"] for r in records}
            map_cuts = sorted(time_of[c] for c in report["map"]["cuts"])
            inclusion = [[c["time"], c["posterior"]] for c in report["inclusion"]]
            scientific = json.loads(json.dumps(segmented["model"]))
            for block in scientific["random_effects"]:
                if block["id"] == "IOV":
                    block["level"] = {"occasion": {
                        "trigger": {"kind": "series_change", "series": "segment"},
                        "sharing": {"mode": "independent"}, "before_first_boundary": "join_first"}}
            marks = [{"subject": subject, "time": t, "order": -3, "kind": "series_event",
                      "series": "segment", "value": str(k), "source_row": 20_000_000 + k}
                     for k, t in enumerate([0.0] + map_cuts)]
            map_document = {**document,
                            "series": document["series"] + [{
                                "id": "segment",
                                "value": {"type": "categorical", "levels": ["0", "1", "2"]},
                                "missingness": {"policy": "forbidden"}}],
                            "records": sorted(records + marks, key=lambda r: (r["time"], r["order"]))}
            predictions["segmented_fitted_law"] = traces(
                root, directory, f"profile-{subject}-segmented", scientific, map_document)
        out.append({
            "subject": subject, "true_count": truth[index]["count"],
            "true_changes": truth[index]["changes"], "doses": truth[index]["doses"],
            "labs": [[r["time"], r["value"]] for r in records
                     if r["kind"] == "series_event" and r["series"] == "RFN"],
            "observations": [[r["time"], r["value"]] for r in records if r["kind"] == "observation"],
            "grid": grid, "true_concentration": concentration_path(states[index], grid),
            "true_clearance": [clearance(states[index], t) for t in grid],
            "predictions": predictions, "map_cuts": map_cuts, "inclusion": inclusion,
        })
    return out


BAYES_FACTOR_THRESHOLD = 3.0


def change_bayes_factor(subject):
    prior, posterior = subject["prior_by_count"][0], subject["posterior_by_count"][0]
    if prior <= 0.0 or prior >= 1.0:
        return None
    if posterior <= 0.0:
        return math.inf
    return ((1.0 - posterior) / posterior) / ((1.0 - prior) / prior)


def detection(subjects):
    changed = [s for s in subjects if s["true_count"] > 0]
    unchanged = [s for s in subjects if s["true_count"] == 0]

    def change(s):
        return 1.0 - s["posterior_by_count"][0]

    def detected(s):
        factor = change_bayes_factor(s)
        return factor is not None and factor >= BAYES_FACTOR_THRESHOLD

    decidable = [s for s in subjects if change_bayes_factor(s) is not None]
    return {
        "subjects": len(subjects), "changed": len(changed), "unchanged": len(unchanged),
        "decidable": len(decidable),
        "mean_posterior_change_when_changed": float(np.mean([change(s) for s in changed])) if changed else None,
        "mean_posterior_change_when_unchanged": float(np.mean([change(s) for s in unchanged])) if unchanged else None,
        "detected_when_changed": (sum(detected(s) for s in changed if s in decidable)
                                  / max(1, sum(1 for s in changed if s in decidable))),
        "detected_when_unchanged": (sum(detected(s) for s in unchanged if s in decidable)
                                    / max(1, sum(1 for s in unchanged if s in decidable))),
        # Of the inclusion mass a changed patient's posterior puts on any cut, the share on the
        # candidates where a true change could first take effect.
        "share_of_cut_mass_at_true_candidates": (
            float(sum(s["mass_at_own_candidate"] for s in changed)
                  / max(1e-300, sum(s["mass_at_own_candidate"] + s["mass_elsewhere"] for s in changed)))
            if changed else None),
        "bayes_factor_threshold": BAYES_FACTOR_THRESHOLD,
    }


def summarize(replicates):
    summary = {"arms": {}}
    for arm in replicates[0]["arms"]:
        fits = [r["arms"][arm] for r in replicates if "failed" not in r["arms"][arm]]
        row = {"fits": len(fits), "failed": len(replicates) - len(fits),
               "converged": sum(1 for f in fits if f["converged"])}
        for key in ("CL", "V", "THETA_CR", "SIGMA_ADD", "omega2", "pi2"):
            values = [f[key] for f in fits if key in f]
            if values:
                row[f"{key}_relative_bias"] = float(np.mean(
                    [(v - TRUTH[key]) / TRUTH[key] for v in values]))
        objectives = [f["objective"] for f in fits]
        if objectives:
            row["mean_objective"] = float(np.mean(objectives))
        summary["arms"][arm] = row
    summary["detection_fixed_law"] = detection([s for r in replicates for s in r["subjects_fixed_law"]])
    summary["detection_fitted_law"] = detection([s for r in replicates for s in r["subjects_fitted_law"]])
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    report = run(root, arguments.mode)
    path = report_path(root / LAYER / "reports", "critical_care", arguments.mode)
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps(report["summary"], indent=1))


if __name__ == "__main__":
    main()
