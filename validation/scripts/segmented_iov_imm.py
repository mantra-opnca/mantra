#!/usr/bin/env python3
"""The retrospective segmented mixture against the sequential IMM (issue #293, `docs/segmented-iov.md`
RQ4), on a variable-renal-function analogue motivated by Macdonald et al. (2008): vancomycin-like
patients after cardiothoracic surgery whose clearance changes abruptly, at unobserved times, during
monitoring. A method fixture: no patient-level result of that study is reproduced or claimed.

Patients are simulated here (the critical-care example's regimen and monitoring, numpy's RNG):
`CL(t) = CL exp(eta_CL + kappa_segment(t))`, `V = V exp(eta_V)`, up to two changes between doses.

- **Engine against reference.** `mantra imm` against `imm_reference.py` (its own closed form and
  filter) on the test cohort at every `p_jump`: the filtered probabilities, the one-step-ahead
  predictive densities and the predictive means.
- **Supports.** NPAG (`mantra fit --optimizer npag`) on a stable training cohort, as Bayard and
  Jelliffe build one from population data, and on the test cohort itself (richer data, its
  post-change states included).
- **Arms, each under its own information set.**
  - IMM at `p_jump` 0 (the sequential multiple-model filter), 0.02, 0.05, 0.1 and 0.2, on each
    support: filtered, the records up to each update;
  - the segmented mixture (`SegmentedIovMixtureLaplace`, the count law fitted, cuts before doses):
    its one-step-ahead predictive density of a record is the drop in a prefix's mixture term when
    the record is added, at the fitted estimates, so it too sees only the records before;
  - the no-change model (`LaplaceContinuous`, no occasion block), scored the same way.
- **Scores.** The one-step-ahead predictive log score of every record after each patient's first;
  the clearance trajectory error, `log CL` against the truth at the records (IMM filtered,
  segmented smoothed under its MAP segmentation, stated as different information sets); detection
  delay and false switching (declared rules below).

Writes `validation/segmented_iov/reports/imm[_smoke].json`.

    python3 validation/scripts/segmented_iov_imm.py [ROOT] --mode smoke|full
"""

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import segmented_iov_critical_care as care  # noqa: E402
from evidence_tier import add_mode_argument, report_path  # noqa: E402
from imm_reference import filter_subject  # noqa: E402

LAYER = "validation/segmented_iov"
TRUTH = {"CL": 4.0, "V": 50.0, "SIGMA_ADD": 1.0, "omega2_cl": 0.09, "omega2_v": 0.04, "pi2": 0.16,
         "count": [0.4, 0.4, 0.2]}
TIERS = {"smoke": {"training": 16, "test": 8, "p_jumps": [0.0, 0.05], "initial_points": 128},
         "full": {"training": 60, "test": 30, "p_jumps": [0.0, 0.02, 0.05, 0.1, 0.2],
                  "initial_points": 512}}
NPAG_BOX = {"lower": [-1.8, -1.0], "upper": [1.8, 1.0]}
SEGMENTATION_REQUEST = care.REQUEST
# A switch is detected at the first update at or after a true change where the filtered log CL has
# moved at least half the true change from where it stood before it; a false switch is a move of
# more than SWITCH_STEP in log CL between consecutive updates of a patient with no change.
SWITCH_STEP = 0.2


def base_model(values, level=None):
    random_effects = [{"id": "IIV", "effects": ["ETA_CL", "ETA_V"],
                       "covariance": [[values["omega2_cl"], 0.0], [0.0, values["omega2_v"]]]}]
    exponent = {"op": "random_effect", "id": "ETA_CL"}
    if level is not None:
        random_effects.append({"id": "IOV", "effects": ["KAPPA_CL"], "covariance": [[values["pi2"]]],
                               "level": level})
        exponent = {"op": "add", "args": [exponent, {"op": "random_effect", "id": "KAPPA_CL"}]}
    return {
        "schema_version": "mantra.model-package/v1alpha5",
        "scientific_model": {
            "id": "segmented-iov-imm",
            "parameters": [
                {"id": "CL", "value": values["CL"], "unit": {"symbol": "L/h"}, "domain": "positive", "role": "structural"},
                {"id": "V", "value": values["V"], "unit": {"symbol": "L"}, "domain": "positive", "role": "structural"},
                {"id": "SIGMA_ADD", "value": values["SIGMA_ADD"], "unit": {"symbol": "mg/L"}, "domain": "nonnegative", "role": "residual"},
            ],
            "random_effects": random_effects,
            "individual_parameters": [
                {"id": "CL_i", "unit": {"symbol": "L/h"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "CL"}, {"op": "exp", "arg": exponent}]}},
                {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
                    {"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}},
            ],
            "components": [{"kind": "one_compartment_linear", "id": "PK", "clearance": "CL_i",
                            "volume": "V_i", "routes": {"iv": {}}}],
            "endpoints": [{"id": "DV", "component": "PK", "prediction": "central_concentration",
                           "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_ADD"}}],
        },
        "data_bindings": [], "capability_requirements": [], "extensions": {},
    }


SEGMENTED_LEVEL = {"inferred_occasion": {
    "max_breakpoints": 2, "count_law": {"kind": "truncated_categorical", "initial": [1 / 3] * 3},
    "location_law": {"kind": "uniform_over_admissible_cut_sets"},
    "inadmissible_count": "renormalize"}}


# ------------------------------------------------------------------------------------------------
# Simulation: the critical-care regimen and monitoring, clearance changes without a covariate
# ------------------------------------------------------------------------------------------------


def clearance(patient, time):
    segment = sum(1 for c in patient["changes"] if c <= time)
    return TRUTH["CL"] * math.exp(patient["eta"][0] + patient["kappa"][segment])


def concentrations(patient, times):
    breaks = sorted({0.0, *times, *patient["changes"],
                     *(s for s, _ in patient["doses"]), *(s + d for s, d in patient["doses"])})
    volume = TRUTH["V"] * math.exp(patient["eta"][1])
    values, amount, last = {}, 0.0, 0.0
    for t in breaks:
        if t > last:
            middle = 0.5 * (last + t)
            k = clearance(patient, middle) / volume
            rate = sum(1000.0 / d for s, d in patient["doses"] if s <= middle < s + d)
            decay = math.exp(-k * (t - last))
            amount = amount * decay + rate / k * (1.0 - decay)
        last = t
        values[t] = amount / volume
    return [values[t] for t in times]


def simulate(seed, patients, count, prefix):
    rng = np.random.default_rng(seed)
    records, truth, row = [], [], 0
    for p in range(patients):
        k = int(rng.choice(3, p=count))
        changes = care.change_times(rng, k)
        patient = {"changes": changes,
                   "eta": [rng.normal(0.0, math.sqrt(TRUTH["omega2_cl"])),
                           rng.normal(0.0, math.sqrt(TRUTH["omega2_v"]))],
                   "kappa": list(rng.normal(0.0, math.sqrt(TRUTH["pi2"]), size=k + 1)),
                   "doses": care.regimen(rng)}
        times = care.sampling(rng, patient["doses"])
        name = f"{prefix}{p:03d}"
        rows = [{"subject": name, "time": s, "order": 0, "kind": "dose", "administration": "iv",
                 "amount": 1000.0, "rate": 1000.0 / d, "duration": d} for s, d in patient["doses"]]
        rows += [{"subject": name, "time": t, "order": 1, "kind": "observation",
                  "value": round(c + TRUTH["SIGMA_ADD"] * rng.normal(), 6)}
                 for t, c in zip(times, concentrations(patient, times))]
        rows.sort(key=lambda r: (r["time"], r["order"]))
        for r in rows:
            r["source_row"] = row
            row += 1
        records.extend(rows)
        truth.append({"subject": name, "count": k, "changes": changes, "patient": patient,
                      "observation_times": times})
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}, truth


# ------------------------------------------------------------------------------------------------
# The binary
# ------------------------------------------------------------------------------------------------


def mantra(root, *args):
    done = subprocess.run([str(root / "target/release/mantra"), *map(str, args)], capture_output=True,
                          text=True, cwd=root)
    if done.returncode != 0:
        raise RuntimeError(f"mantra {args[0]}: {done.stderr.strip().splitlines()[-1]}")
    return done.stdout


def write(path, document):
    path.write_bytes(json.dumps(document).encode())
    return path


def npag(root, directory, name, events):
    model = write(directory / f"{name}.model.json", base_model(TRUTH))
    data = write(directory / f"{name}.events.json", events)
    request = write(directory / f"{name}.support-request.json",
                    {"box": NPAG_BOX, "initial_points": TIER["initial_points"], "seed": 293})
    stage = mantra(root, "fit", model, data, "--optimizer", "npag", "--population-objective",
                   "discrete-mixing-continuous", "--support-request", request)
    path = directory / f"{name}.stage.json"
    path.write_bytes(stage.encode())
    # The stage result's payload is the support distribution.
    return path, json.loads(stage)["payload"]["result"]


def imm(root, directory, name, stage_path, events, p_jump, grid="each_observation"):
    digest = "sha256:" + hashlib.sha256(stage_path.read_bytes()).hexdigest()
    request = write(directory / f"{name}.imm-request.json", {
        "schema_version": "mantra.imm-request/v1alpha1", "support_digest": digest,
        "update_grid": grid, "transition": {"kind": "stay_or_jump", "p_jump": p_jump}})
    model = write(directory / f"{name}.model.json", base_model(TRUTH))
    data = write(directory / f"{name}.events.json", events)
    return json.loads(mantra(root, "imm", model, data, "--imm-request", request,
                             "--support-distribution", stage_path))


def prefixes(events):
    """Each patient's prefix through each observation, as a pseudo-subject `ID#m`."""
    by = {}
    for r in events["records"]:
        by.setdefault(r["subject"], []).append(r)
    records = []
    for subject, rows in by.items():
        observed = [i for i, r in enumerate(rows) if r["kind"] == "observation"]
        for m, end in enumerate(observed):
            for r in rows[:end + 1]:
                records.append({**r, "subject": f"{subject}#{m}", "source_row": len(records)})
    return {**events, "records": records}


def predictive_from_prefix_terms(terms):
    """`{subject: [ln p(y_m | y_<m) for m >= 1]}` from each prefix's negative log likelihood."""
    by = {}
    for name, value in terms.items():
        subject, m = name.split("#")
        by.setdefault(subject, {})[int(m)] = value
    return {s: [terms_m[m - 1] - terms_m[m] for m in range(1, len(terms_m))]
            for s, terms_m in by.items()}


# ------------------------------------------------------------------------------------------------
# Scores
# ------------------------------------------------------------------------------------------------


def imm_scores(report, stage, truth):
    """Per patient: the predictive log densities after the first record, the filtered log CL at
    each update against the truth, the detection delay of each change and the false switches."""
    cl = next(p["value"] for p in stage["model"]["parameters"] if p["id"] == "CL")
    support = [p["eta"] for p in stage["support"]]
    by = {t["subject"]: t for t in truth}
    out = {}
    for subject in report["subjects"]:
        t = by[subject["subject"]]
        updates = subject["updates"]
        log_cl = [math.log(sum(p * cl * math.exp(e[0]) for p, e in zip(u["probabilities"], support)))
                  for u in updates]
        times = [u["time"] for u in updates]
        true = [math.log(clearance(t["patient"], time)) for time in times]
        out[subject["subject"]] = {
            "log_scores": [u["log_predictive_density"] for u in updates[1:]],
            "trajectory_error": [a - b for a, b in zip(log_cl, true)],
            **detection(t, times, log_cl),
        }
    return out


def detection(t, times, log_cl):
    delays, false_switches = [], 0
    if t["count"] == 0:
        false_switches = sum(1 for a, b in zip(log_cl, log_cl[1:]) if abs(b - a) > SWITCH_STEP)
    for change in t["changes"]:
        before = [i for i, time in enumerate(times) if time < change]
        if not before:
            continue
        start = log_cl[before[-1]]
        target = math.log(clearance(t["patient"], change + 1e-9)) - math.log(
            clearance(t["patient"], change - 1e-9))
        hit = next((times[i] - change for i in range(before[-1] + 1, len(times))
                    if abs(target) > 0 and (log_cl[i] - start) / target >= 0.5), None)
        delays.append(hit)
    return {"detection_delays": delays, "false_switches": false_switches}


def summarize_arm(scores, truth):
    changed = [t["subject"] for t in truth if t["count"] > 0]
    unchanged = [t["subject"] for t in truth if t["count"] == 0]
    log_scores = [v for s in scores.values() for v in s["log_scores"]]
    out = {"records_scored": len(log_scores), "log_score": float(np.sum(log_scores)),
           "mean_log_score": float(np.mean(log_scores))}
    errors = [e for s in scores.values() for e in s.get("trajectory_error", [])]
    if errors:
        out["trajectory_rmse"] = float(np.sqrt(np.mean(np.square(errors))))
    delays = [d for s in changed for d in scores[s].get("detection_delays", [])]
    if delays:
        found = [d for d in delays if d is not None]
        out["changes"] = len(delays)
        out["detected"] = len(found)
        out["median_detection_delay_h"] = float(np.median(found)) if found else None
    if unchanged and "false_switches" in scores[unchanged[0]]:
        out["patients_with_a_false_switch"] = sum(1 for s in unchanged if scores[s]["false_switches"])
        out["unchanged_patients"] = len(unchanged)
    return out


def segmented_detection(report_prefix, truth):
    """The segmented mixture's own sequential rule: a change is detected at the first record at or
    after it whose prefix reaches a Bayes factor of 3 for K > 0; a patient with no change is a
    false switch where any prefix does."""
    by = {}
    for s in report_prefix["subjects"]:
        subject, m = s["subject"].split("#")
        by.setdefault(subject, {})[int(m)] = care.change_bayes_factor(s)
    out = {}
    for t in truth:
        factors = by[t["subject"]]
        times = t["observation_times"]
        flagged = [m for m, f in factors.items() if f is not None and f >= care.BAYES_FACTOR_THRESHOLD]
        delays = []
        for change in t["changes"]:
            after = [m for m in flagged if times[m] >= change]
            delays.append(times[min(after)] - change if after else None)
        out[t["subject"]] = {"detection_delays": delays,
                             "false_switches": len(flagged) if t["count"] == 0 else 0}
    return out


def map_clearance(root, directory, fit, events, truth):
    """The segmented fit's clearance at each observation under each patient's MAP segmentation
    (output traces at its conditional modes), against the truth: smoothed, every record seen."""
    errors = {}
    for t in truth:
        values = trace(root, directory, f"map-{t['subject']}", *map_document(fit, events, t),
                       t["observation_times"])
        errors[t["subject"]] = [math.log(v) - math.log(clearance(t["patient"], time))
                                for v, time in zip(values, t["observation_times"])]
    return errors


def trace(root, directory, name, scientific, events, times, quantity="cl"):
    package = {"schema_version": "mantra.model-package/v1alpha5", "scientific_model": scientific,
               "data_bindings": [], "capability_requirements": [], "extensions": {}}
    model = write(directory / f"{name}.model.json", package)
    data = write(directory / f"{name}.events.json", events)
    evaluation = directory / f"{name}.evaluation.json"
    evaluation.write_bytes(mantra(root, "evaluate-population", model, data).encode())
    request = write(directory / f"{name}.trace.json", {
        "schema_version": "mantra.output-trace-request/v1alpha1",
        "context": {"kind": "conditional_modes", "source": "population_evaluation"},
        "schedule": {"kind": "times", "values": times, "event_side": "after"},
        "row_quantities": [{"id": "cl", "source": {"kind": "individual_parameter", "parameter": "CL_i"}},
                           {"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}]})
    rows = json.loads(mantra(root, "outputs", model, data, request, "--evaluation", evaluation))["rows"]
    return [next(v["value"] for v in r["values"] if v["id"] == quantity) for r in rows]


# ------------------------------------------------------------------------------------------------
# Engine against the independent reference
# ------------------------------------------------------------------------------------------------


def against_reference(report, stage, events, p_jump):
    parameters = {p["id"]: p["value"] for p in stage["model"]["parameters"]}
    points = [p["eta"] for p in stage["support"]]
    weights = [p["weight"] for p in stage["support"]]
    by = {}
    for r in events["records"]:
        by.setdefault(r["subject"], []).append(r)
    worst = {"probability": 0.0, "log_predictive_density": 0.0, "predictive_mean": 0.0}
    for subject in report["subjects"]:
        reference = filter_subject(parameters, parameters["SIGMA_ADD"], points, weights,
                                   by[subject["subject"]], report["update_grid"], p_jump)
        for update, (time, probabilities, log_density, records) in zip(subject["updates"], reference):
            assert abs(update["time"] - time) < 1e-12
            worst["probability"] = max(worst["probability"], max(
                abs(a - b) for a, b in zip(update["probabilities"], probabilities)))
            worst["log_predictive_density"] = max(worst["log_predictive_density"],
                                                  abs(update["log_predictive_density"] - log_density))
            for mine, (_, predictive, _) in zip(update["records"], records):
                worst["predictive_mean"] = max(worst["predictive_mean"],
                                               abs(mine["predictive_mean"] - predictive))
    return worst


# ------------------------------------------------------------------------------------------------


def run(root, mode):
    global TIER
    TIER = TIERS[mode]
    with tempfile.TemporaryDirectory(prefix="segmented-iov-imm-") as scratch:
        directory = Path(scratch)
        training, _ = simulate(20261207, TIER["training"], [1.0, 0.0, 0.0], "t")
        test, truth = simulate(20261208, TIER["test"], TRUTH["count"], "p")
        stages = {"stable_training": npag(root, directory, "stable", training),
                  "test_cohort": npag(root, directory, "test", test)}
        arms, reference = {}, {}
        for support, (stage_path, stage) in stages.items():
            for p_jump in TIER["p_jumps"]:
                name = f"imm_{support}_p{p_jump:g}"
                report = imm(root, directory, name, stage_path, test, p_jump)
                assert not report["failed_subjects"], report["failed_subjects"]
                reference[name] = against_reference(report, stage, test, p_jump)
                arms[name] = {"kind": "imm", "support": support, "p_jump": p_jump,
                              "support_points": len(stage["support"]),
                              "summary": summarize_arm(imm_scores(report, stage, truth), truth)}
                print(name, arms[name]["summary"], reference[name], flush=True)
                if support == "test_cohort" and p_jump == max(TIER["p_jumps"]):
                    example_imm = (report, stage)
                    if mode == "smoke":
                        # The R/CLI parity case and the schema check read these.
                        fixtures(root, directory, name, stage_path, test)
        # The no-change model and the segmented mixture, fitted to the test cohort, then scored on
        # each patient's prefixes at their estimates.
        model = write(directory / "plain.model.json", base_model(TRUTH))
        data = write(directory / "test.events.json", test)
        mantra(root, "fit", model, data, "--output", directory / "plain.fit.json")
        plain = json.loads((directory / "plain.fit.json").read_text())
        seg_model = write(directory / "seg.model.json", base_model(TRUTH, SEGMENTED_LEVEL))
        seg_request = write(directory / "seg.request.json", SEGMENTATION_REQUEST)
        mantra(root, "fit", seg_model, data, "--segmentation-request", seg_request, "--output",
               directory / "seg.fit.json")
        segmented = json.loads((directory / "seg.fit.json").read_text())
        prefix_events = write(directory / "prefix.events.json", prefixes(test))
        fitted_plain = write(directory / "plain.fitted.json", {**json.loads(model.read_text()),
                                                               "scientific_model": plain["model"]})
        evaluation = json.loads(mantra(root, "evaluate-population", fitted_plain, prefix_events))
        plain_terms = predictive_from_prefix_terms(
            {s["subject"]: s["laplace_nll"] for s in evaluation["subjects"]})
        fitted_seg = write(directory / "seg.fitted.json", {**json.loads(seg_model.read_text()),
                                                           "scientific_model": segmented["model"]})
        prefix_report = json.loads(mantra(root, "inspect-segmentation", fitted_seg, prefix_events,
                                          "--segmentation-request", seg_request))
        seg_terms = predictive_from_prefix_terms(
            {s["subject"]: s["mixture_nll"] for s in prefix_report["subjects"]})
        seg_detection = segmented_detection(prefix_report, truth)
        map_errors = map_clearance(root, directory, segmented, test, truth)
        arms["segmented_mixture"] = {"kind": "segmented", "summary": summarize_arm(
            {s: {"log_scores": seg_terms[s], "trajectory_error": map_errors[s], **seg_detection[s]}
             for s in seg_terms}, truth)}
        arms["no_change"] = {"kind": "laplace", "summary": summarize_arm(
            {s: {"log_scores": v} for s, v in plain_terms.items()}, truth)}
        print("segmented", arms["segmented_mixture"]["summary"], flush=True)
        print("no change", arms["no_change"]["summary"], flush=True)
        profiles = imm_profiles(root, directory, example_imm, segmented, test, truth)
    return {"schema": "mantra.validation.segmented-iov-imm/v1", "issue": 293, "mode": mode,
            "truth": TRUTH, "tier": TIER, "npag_box": NPAG_BOX, "switch_step": SWITCH_STEP,
            "bayes_factor_threshold": care.BAYES_FACTOR_THRESHOLD,
            "reference": reference, "arms": arms, "profiles": profiles}


def fixtures(root, directory, name, stage_path, events):
    """`validation/segmented_iov/fixtures/imm.*`: the model, the test cohort, its NPAG stage and
    the request that names it."""
    out = root / LAYER / "fixtures"

    def untimed(value):
        # The stage's wall-clock seconds, zeroed: the fixture and the digest naming it are then
        # the same bytes on every run.
        if isinstance(value, dict):
            return {k: (0.0 if k == "wall_seconds" else untimed(v)) for k, v in value.items()}
        if isinstance(value, list):
            return [untimed(v) for v in value]
        return value

    stage_bytes = (json.dumps(untimed(json.loads(stage_path.read_text())), indent=2) + "\n").encode()
    (out / "imm.support-stage.json").write_bytes(stage_bytes)
    request = json.loads((directory / f"{name}.imm-request.json").read_text())
    request["support_digest"] = "sha256:" + hashlib.sha256(stage_bytes).hexdigest()
    for stem, document in (("model", base_model(TRUTH)), ("events", events), ("imm-request", request)):
        (out / f"imm.{stem}.json").write_bytes((json.dumps(document, indent=2) + "\n").encode())


def imm_profiles(root, directory, example, segmented, events, truth):
    """For the first test patient with no, one and two changes: the observations, the true
    clearance, the IMM's one-step-ahead predictive mean at each record and its filtered clearance
    after each update (support from the test cohort, the largest jump probability), and the
    segmented fit's MAP clearance and cut inclusion."""
    report, stage = example
    cl = next(p["value"] for p in stage["model"]["parameters"] if p["id"] == "CL")
    support = [p["eta"] for p in stage["support"]]
    by_imm = {s["subject"]: s for s in report["subjects"]}
    by_seg = {s["subject"]: s for s in segmented["report"]["subjects"]}
    out = []
    for count in range(3):
        for t in [t for t in truth if t["count"] == count][:1]:
            updates = by_imm[t["subject"]]["updates"]
            grid = [0.5 * i for i in range(int(2 * care.HORIZON) + 1)]
            records = [r for r in events["records"] if r["subject"] == t["subject"]]
            time_of = {r["source_row"]: r["time"] for r in records}
            seg = by_seg[t["subject"]]
            out.append({
                "subject": t["subject"], "true_count": count, "true_changes": t["changes"],
                "observations": [[r["time"], r["value"]] for r in records if r["kind"] == "observation"],
                "grid": grid,
                "true_clearance": [clearance(t["patient"], g) for g in grid],
                "true_concentration": concentrations(t["patient"], grid),
                "imm_predictive": [[r["time"], r["predictive_mean"]] for u in updates for r in u["records"]],
                "imm_clearance": [[u["time"], sum(p * cl * math.exp(e[0])
                                                  for p, e in zip(u["probabilities"], support))]
                                  for u in updates],
                "segmented_map_cuts": sorted(time_of[c] for c in seg["map"]["cuts"]),
                "segmented_inclusion": [[c["time"], c["posterior"]] for c in seg["inclusion"]],
                "segmented_clearance": trace(root, directory, f"profile-{t['subject']}",
                                             *map_document(segmented, events, t), grid),
                "segmented_concentration": trace(root, directory, f"profile-{t['subject']}",
                                                 *map_document(segmented, events, t), grid,
                                                 quantity="conc"),
            })
    return out


def map_document(fit, events, t):
    records = [r for r in events["records"] if r["subject"] == t["subject"]]
    time_of = {r["source_row"]: r["time"] for r in records}
    report = next(s for s in fit["report"]["subjects"] if s["subject"] == t["subject"])
    cuts = sorted(time_of[c] for c in report["map"]["cuts"])
    scientific = copy.deepcopy(fit["model"])
    for block in scientific["random_effects"]:
        if block["id"] == "IOV":
            block["level"] = {"occasion": {
                "trigger": {"kind": "series_change", "series": "segment"},
                "sharing": {"mode": "independent"}, "before_first_boundary": "join_first"}}
    marks = [{"subject": t["subject"], "time": c, "order": -3, "kind": "series_event",
              "series": "segment", "value": str(k), "source_row": 20_000_000 + k}
             for k, c in enumerate([0.0] + cuts)]
    document = {**events, "series": [{"id": "segment",
                                      "value": {"type": "categorical", "levels": ["0", "1", "2"]},
                                      "missingness": {"policy": "forbidden"}}],
                "records": sorted(records + marks, key=lambda r: (r["time"], r["order"]))}
    return scientific, document


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    arguments = parser.parse_args()
    root = Path(arguments.root).resolve()
    report = run(root, arguments.mode)
    path = report_path(root / LAYER / "reports", "imm", arguments.mode)
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
