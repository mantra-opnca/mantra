#!/usr/bin/env python3
"""Curve trajectories (issue #216): the evidence of `validation/covariate_trajectories/`.

    python3 validation/scripts/covariate_trajectories_evidence.py . --page exactness
    python3 validation/scripts/covariate_trajectories_evidence.py . --page recovery --mode smoke|full

Everything runs the `mantra` binary as a user would.

**Exactness** (every commit; `exactness/reports/exactness.json`):

- the linear curve `q_i(t) = A0 + b0 + (A1 + b1) t` against an independent NumPy evaluation of the
  linear-Gaussian joint likelihood (exact, so the Laplace value must be it) and against the state
  trajectory it replaces, subject by subject;
- every form `mantra model add-trajectory` writes, applied to the study's PK model: it compiles and
  is evaluated;
- the refusals, each by its name;
- the pre-fit identification of a random intercept and slope measured at one, two, a repeat and
  three times, by `mantra identifiability`'s `laplace_expected_score_information` over every
  coordinate, beside the separately named Omega and residual blocks, which miss the two-times null;
- the pathway-overlap check in the identifiability report: the flat trajectory a null, the sloped
  one separable.

**Recovery** (`reports/recovery.json` full, on demand; `recovery_smoke.json` every commit): the
sigmoid Emax weight curve of `covariate_trajectories_data.py` driving clearance, data from that
script's independent simulator. Per scenario, each replicate is fitted with the default `Rtr` and
its default uncertainty:

- **joint**: the curve trajectory and the PK together (`fixtures/recovery/joint*.model.json`);
- **plug-in**: the measurement-only curve (`weight.model.json`) fitted alone, each subject's curve
  at its empirical Bayes modes written as a series every 2 h and read as known by the PK model
  (frozen, no uncertainty carried);
- **interpolation**: the measured weights as a linearly interpolated series read as known.

Scenarios: the design-density grid `m1`, `m2`, `m3`, `m5` (weights per subject, structural pathway,
all three arms); `associated` (three weights, the trajectory's birth-weight effect correlated with
clearance's, both pathways declared, the overlap check run by the fit); `population` (three
weights, a curve with no random effects, its fixed effects estimated). Before the replicates, each
scenario's design is assessed by `mantra identifiability` with the same operator as the exactness
page, its two weakest directions kept, so the page can say whether the pre-fit verdict predicts
where recovery fails. Tolerances, declared here before the first run, apply to the joint arm; failed
and unconverged fits stay in every denominator, a failed fit a miss in coverage, and the plug-in is
unconverged where either of its two fits is.

Every replicate's point estimates are kept in the report. A fit whose default uncertainty ends in a
named error is kept by `mantra fit` with its uncertainty unavailable (issue #323); by the rule above
it is a failed fit (`failure: uncertainty_unavailable`), and its own estimates are where it went. A
fit whose command fails (`failure: command`) is run again without its uncertainty
(`--no-uncertainty`), and where that one went is recorded beside the failure. Neither enters bias
or coverage. The weight measurement error's collapse and inflation, and a parameter left at
its start value, are counted per arm by the bounds below, which were set after the first full run
(at d747a013) showed the collapse; they are descriptive, not verdicts.
"""
import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import covariate_trajectories_data as data  # noqa: E402
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
parser.add_argument("--page", required=True, choices=["exactness", "recovery"])
# The recovery page is tiered (`--mode smoke|full`, required there); the exactness page is not.
parser.add_argument("--mode", choices=evidence_tier.MODES)
parser.add_argument("--workers", type=int, default=2)
parser.add_argument("--replicates", type=int, default=None,
                    help="override the tier's replicate count (a pilot); the report says so")
args = parser.parse_args()

ROOT = Path(args.root).resolve()
LAYER = ROOT / "validation/covariate_trajectories"
FIX = LAYER / "fixtures"
REC = FIX / "recovery"
MANTRA = ROOT / "target/release/mantra"
LONGITUDINAL = ROOT / "validation/frem/longitudinal/fixtures"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=1) + "\n").encode())


def run(command):
    start = time.perf_counter()
    result = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    return result, time.perf_counter() - start


def error_line(result):
    lines = [l for l in result.stderr.splitlines() if l.startswith("Error")] or \
        result.stderr.strip().splitlines()[-1:] or ["(no message)"]
    return lines[0][:400]


def held(*ids):
    return {"schema_version": "mantra.held-parameter-request/v1alpha1",
            "held": [{"kind": "parameter", "id": i} for i in ids]}


def identifiability_request(operator):
    return {"schema_version": "mantra.identifiability-request/v1alpha2", "mode": "pre_fit_design",
            "operator": operator,
            "thresholds": {"null": {"absolute": 0.0, "relative": 1e-10},
                           "weak": {"absolute": 0.0, "relative": 1e-4}}}


LAPLACE_OPERATOR = {"kind": "laplace_expected_score_information", "virtual_subjects": 8,
                    "seed": 20261103, "interval_half_width_se": 2.0}


def weakest_directions(spectrum, count):
    """The `count` smallest-eigenvalue directions, each with its four largest loadings."""
    directions = sorted(spectrum.get("directions") or [], key=lambda d: d["eigenvalue"])[:count]
    return [{"eigenvalue": d["eigenvalue"], "class": d["class"],
             "loadings": [{"coordinate": t["parameter"], "loading": t["loading"]}
                          for t in sorted(d["loadings"], key=lambda t: -abs(t["loading"]))[:4]]}
            for d in directions]


def identify(model, events, operator, work, name, held_ids=(), weakest=0):
    write_json(work / f"{name}.request.json", identifiability_request(operator))
    command = [MANTRA, "identifiability", model, events, "--request", work / f"{name}.request.json"]
    if held_ids:
        write_json(work / f"{name}.held.json", held(*held_ids))
        command += ["--held-request", work / f"{name}.held.json"]
    result, seconds = run(command)
    if result.returncode != 0:
        return {"error": error_line(result)}
    report = json.loads(result.stdout)
    point = report["points"][0]
    spectrum = point.get("spectrum") or {}
    nulls = [[{"coordinate": t["parameter"], "loading": t["loading"]}
              for t in combination["terms"]] for combination in point.get("null_combinations", [])]
    out = {"state": report["state"], "null_dimension": spectrum.get("null_dimension"),
           "weak_dimension": spectrum.get("weak_dimension"),
           "indeterminate_dimension": spectrum.get("indeterminate_dimension"),
           "eigenvalues": spectrum.get("eigenvalues"), "null_combinations": nulls,
           "seconds": seconds}
    if weakest:
        out["weakest"] = weakest_directions(spectrum, weakest)
    if report.get("pathway_overlap"):
        out["pathway_overlap"] = [{"covariate": t["covariate"], "outcome": t["outcome"],
                                   "relative_eigenvalue": t.get("relative_eigenvalue")}
                                  for t in report["pathway_overlap"]["trajectories"]]
    return out


# --- Exactness ---------------------------------------------------------------------------------

LINEAR_TRUTH = {"A0": 3.2, "A1": 0.05, "MU": 1.0, "G": 0.4, "SIGMA_W": 0.1, "SIGMA_Y": 0.2,
                "omega": [[0.09, 0.03, 0.002], [0.03, 0.16, -0.004], [0.002, -0.004, 0.0009]]}


def linear_oracle(document):
    """Each subject's exact negative log-likelihood under the linear trajectory model, from the
    stacked Gaussian of its observed records: `u = (eta_y, b0, b1) ~ N(0, Omega)`, a measurement
    `A0 + b0 + (A1 + b1) t + delta`, a response `MU + eta_y + G (A0 + b0 + (A1 + b1) t) + eps`."""
    t = LINEAR_TRUTH
    omega = np.array(t["omega"])
    out = {}
    subjects = sorted({r["subject"] for r in document["records"]})
    for subject in subjects:
        mean, rows, noise, values = [], [], [], []
        for r in document["records"]:
            if r["subject"] != subject:
                continue
            if r["kind"] == "covariate_measurement" and "value" in r:
                time_ = r["time"]
                mean.append(t["A0"] + t["A1"] * time_)
                rows.append([0.0, 1.0, time_])
                noise.append(t["SIGMA_W"] ** 2)
                values.append(r["value"])
            elif r["kind"] == "observation":
                time_ = r["time"]
                mean.append(t["MU"] + t["G"] * (t["A0"] + t["A1"] * time_))
                rows.append([1.0, t["G"], t["G"] * time_])
                noise.append(t["SIGMA_Y"] ** 2)
                values.append(r["value"])
        if not values:
            out[subject] = 0.0
            continue
        loading = np.array(rows)
        covariance = loading @ omega @ loading.T + np.diag(noise)
        residual = np.array(values) - np.array(mean)
        sign, logdet = np.linalg.slogdet(2 * np.pi * covariance)
        assert sign > 0
        out[subject] = 0.5 * (logdet + residual @ np.linalg.solve(covariance, residual))
    return out


def evaluate(model, events):
    result, _ = run([MANTRA, "evaluate-population", model, events])
    if result.returncode != 0:
        return {"error": error_line(result)}
    report = json.loads(result.stdout)
    return {"objective": report["objective"],
            "subjects": {s["subject"]: s["laplace_nll"] for s in report["subjects"]}}


FORMS = {
    "linear": (None, ["W0=3.2:kg", "WSLOPE=0.008:kg/h:real"]),
    "exponential": (None, ["W0=3.2:kg", "WINF=4.7:kg", "KW=0.01:1/h"]),
    "logistic": (None, ["WLO=3.1:kg", "WHI=4.7:kg", "KW=0.03:1/h", "TW=120:h"]),
    "emax": (None, ["W0=3.2:kg", "WMAX=1.5:kg", "T50=120:h", "HILL=2:1"]),
    "rcs": ("0,48,96,168", ["W0=3.2:kg", "WSLOPE=0.008:kg/h:real", "WS1=0:kg/h3:real",
                            "WS2=0:kg/h3:real"]),
}


def form_flags(form, model, out):
    knots, parameters = FORMS[form]
    flags = [MANTRA, "model", "add-trajectory", model, "WT", "WT_i", "--unit", "kg", "--form", form,
             "--clock", "time(h)", "--error", "SIGMA_W=0.06:kg", "--window", "0,168",
             "--random-effect", f"{parameters[0].split('=')[0]}=ETA_W0:0.01",
             "--structural", "BWCL", "--replace-covariate-reads", "--output", out]
    if knots:
        flags += ["--knots", knots]
    for p in parameters:
        flags += ["--parameter", p]
    return flags


def refusal(command, needle):
    result, _ = run(command)
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError:
        report = {}
    # `model check` reports a model that does not compile on stdout; every other command fails
    # with its message on stderr.
    message = report.get("compile_error") or report.get("error")
    if message is None and result.returncode != 0:
        message = error_line(result)
    return {"refused": message is not None and needle in message, "needle": needle,
            "message": message}


def measurement_only_linear():
    model = json.loads((LONGITUDINAL / "linear_trajectory.model.json").read_text())
    sm = model["scientific_model"]
    sm["id"] = "measurement-only-trajectory"
    sm["parameters"] = [p for p in sm["parameters"] if p["id"] in ("A0", "A1", "SIGMA_W")]
    sm["random_effects"][0]["effects"] = ["ETA_B0", "ETA_B1"]
    sm["random_effects"][0]["covariance"] = [[0.16, -0.004], [-0.004, 0.0009]]
    sm["individual_parameters"] = [p for p in sm["individual_parameters"] if p["id"] != "MU_i"]
    sm["endpoints"] = [e for e in sm["endpoints"] if e["id"] == "WT_OBS"]
    sm["interface"]["outputs"] = []
    trajectory = sm["frem"]["trajectories"][0]
    trajectory.update({"associated_effects": [], "structural": False, "structural_parameters": []})
    return model


def measurement_design(times):
    records = [{"subject": f"S{i:02d}", "time": t, "order": None, "source_row": 0,
                "kind": "covariate_measurement", "covariate": "WT", "value": 3.2}
               for i in range(20) for t in times]
    for row, r in enumerate(records):
        r["source_row"] = row
    return {"schema_version": "mantra.events/v1alpha5",
            "measured_covariates": [{"id": "WT", "value": {"type": "numeric", "unit": "kg",
                                                           "lower": 0.0},
                                     "missingness": {"policy": "forbidden"}}],
            "records": records}


def exactness():
    work = ROOT / "target/covariate-trajectories/exactness"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    report = {"schema_version": "mantra.covariate-trajectories-exactness/v1alpha1"}

    # 1. The linear curve against the oracle and the state trajectory.
    curve_events = json.loads((FIX / "linear_curve.events.json").read_text())
    oracle = linear_oracle(curve_events)
    curve = evaluate(FIX / "linear_curve.model.json", FIX / "linear_curve.events.json")
    state = evaluate(LONGITUDINAL / "linear_trajectory.model.json",
                     LONGITUDINAL / "linear_trajectory.events.json")
    rows = []
    for subject, exact in oracle.items():
        rows.append({"subject": subject, "oracle": exact, "curve": curve["subjects"][subject],
                     "state": state["subjects"][subject],
                     "curve_vs_oracle": abs(curve["subjects"][subject] - exact),
                     "curve_vs_state": abs(curve["subjects"][subject] - state["subjects"][subject])})
    report["linear"] = {"subjects": rows, "objective_curve": curve["objective"],
                        "objective_state": state["objective"]}

    # 2. Every form the macro writes.
    population = data.simulate(20261103, 3, "m3")
    write_json(work / "forms.events.json", data.joint_events(population))
    forms = []
    for form in FORMS:
        out = work / f"form_{form}.model.json"
        result, _ = run(form_flags(form, REC / "pk.model.json", out))
        entry = {"form": form}
        if result.returncode != 0:
            entry["error"] = error_line(result)
        else:
            entry["compiles"] = json.loads(result.stdout)["compiles"]
            shown, _ = run([MANTRA, "model", "show", out])
            entry["curve"] = next((l.strip() for l in shown.stdout.splitlines()
                                   if l.strip().startswith("WT_i =")), None)
            evaluation = evaluate(out, work / "forms.events.json")
            entry["objective"] = evaluation.get("objective")
            entry["error"] = evaluation.get("error")
        forms.append(entry)
    report["forms"] = forms

    # 3. Refusals.
    def edited(name, edit):
        model = json.loads((FIX / "linear_curve.model.json").read_text())
        edit(model["scientific_model"])
        path = work / f"{name}.model.json"
        write_json(path, model)
        return path

    def both(sm):
        sm["frem"]["trajectories"][0]["state"] = "R"

    def function_of(sm):
        sm["interface"]["outputs"][0]["expression"] = {
            "op": "add", "args": [{"op": "individual", "id": "W_i"},
                                  {"op": "constant", "value": 0.0}]}

    def constant(sm):
        sm["individual_parameters"] = [p for p in sm["individual_parameters"]
                                       if p["id"] not in ("W0_i", "S_i")]
        for p in sm["individual_parameters"]:
            if p["id"] == "W_i":
                p["expression"] = {"op": "constant", "value": 3.2}
        sm["random_effects"][0]["effects"] = ["ETA_Y"]
        sm["random_effects"][0]["covariance"] = [[0.09]]
        sm["parameters"] = [p for p in sm["parameters"] if p["id"] not in ("A0", "A1")]
        trajectory = sm["frem"]["trajectories"][0]
        trajectory["effects"] = []
        trajectory["associated_effects"] = []

    write_json(work / "held_all.json", held("W0", "WMAX", "T50", "HILL"))
    population_events = work / "population.events.json"
    write_json(population_events, data.joint_events(data.simulate(20261103, 3, "m2", "population")))
    emax_negative = form_flags("emax", REC / "pk.model.json", work / "negative.model.json")
    at = emax_negative.index("--window")
    emax_negative[at:at + 2] = ["--window=-24,168"]
    rcs_without_knots = [f for f in form_flags("emax", REC / "pk.model.json", work / "x.json")]
    rcs_without_knots[rcs_without_knots.index("emax")] = "rcs"
    report["refusals"] = [
        {"case": "a trajectory that is both a state and a curve", "stage": "compile",
         **refusal([MANTRA, "model", "check", edited("both", both)],
                   "exactly one of a `state` and a `curve`")},
        {"case": "a measurement of a function of the curve", "stage": "compile",
         **refusal([MANTRA, "model", "check", edited("function", function_of)],
                   "must predict an output port that is exactly curve W_i")},
        {"case": "a curve with nothing to estimate", "stage": "compile",
         **refusal([MANTRA, "model", "check", edited("constant", constant)],
                   "is a known function of time")},
        {"case": "a population curve whose every parameter is held", "stage": "fit",
         **refusal([MANTRA, "fit", REC / "joint_population.model.json", population_events,
                    "--held-request", work / "held_all.json"],
                   "holds every population parameter it reads")},
        {"case": "an emax curve read before time zero", "stage": "authoring",
         **refusal(emax_negative, "not defined before time zero")},
        {"case": "a spline without knots", "stage": "authoring",
         **refusal(rcs_without_knots, "`--form rcs` needs `--knots`")},
    ]

    # 4. Pre-fit identification of a sparse trajectory, every coordinate against the blocks.
    model = work / "measurement_only.model.json"
    write_json(model, measurement_only_linear())
    designs = []
    for name, times in [("one baseline measurement", [0.0]), ("two times", [0.0, 10.0]),
                        ("two times, one repeated", [0.0, 0.0, 10.0]),
                        ("three times", [0.0, 5.0, 10.0])]:
        events = work / f"design_{len(designs)}.events.json"
        write_json(events, measurement_design(times))
        row = {"design": name, "times": times,
               "laplace_expected_score_information":
                   identify(model, events, LAPLACE_OPERATOR, work, f"laplace_{len(designs)}")}
        for operator in ("omega_expected_information", "residual_expected_information"):
            row[operator] = identify(model, events, {"kind": operator}, work,
                                     f"{operator}_{len(designs)}")
        designs.append(row)
    report["identification"] = designs

    # 5. The overlap check in the identifiability report.
    overlap = []
    for name in ("flat_trajectory", "linear_trajectory"):
        overlap.append({"model": name, **identify(LONGITUDINAL / f"{name}.model.json",
                                                  LONGITUDINAL / "linear_trajectory.events.json",
                                                  {"kind": "omega_expected_information"}, work,
                                                  f"overlap_{name}")})
    report["overlap"] = overlap
    write_json(LAYER / "exactness/reports/exactness.json", report)


# --- Recovery ----------------------------------------------------------------------------------

MODE = args.mode
SMOKE = MODE == "smoke"
PILOT = args.replicates is not None
SUBJECTS = 12 if SMOKE else 40
REPLICATES = args.replicates or (2 if SMOKE else 50)
DENSITY = ["m1", "m2", "m3", "m5"]
SCENARIOS = ["m3", "population"] if SMOKE else DENSITY + ["associated", "population"]
DESIGN_OF = {"associated": "m3", "population": "m3", **{d: d for d in DENSITY}}
MODEL_OF = {"associated": "joint_associated", "population": "joint_population",
            **{d: "joint" for d in DENSITY}}
PK = ["CL0", "V0", "BWCL", "SIGMA_PROP", "omega_variance[ETA_CL]", "omega_variance[ETA_V]"]
CURVE = ["W0", "WMAX", "T50", "SIGMA_W"]
CURVE_IIV = ["omega_variance[ETA_W0]", "omega_variance[ETA_WMAX]"]
TRUTH = {**{k: data.TRUTH[k] for k in ("CL0", "V0", "BWCL", "SIGMA_PROP", "W0", "WMAX", "T50",
                                        "SIGMA_W")},
         **{f"omega_variance[{k}]": v for k, v in data.OMEGA.items()},
         "omega_covariance[ETA_W0,ETA_CL]": float(data.ASSOCIATION)}
# Declared before the first run; they apply to the joint arm of every scenario.
TOLERANCES = {"relative_bias_fixed": 0.10, "relative_bias_variance": 0.30,
              "relative_bias_covariance": 0.50, "coverage": [0.85, 0.99]}
SERIES_STEP_H = 2.0


def estimands(scenario, arm):
    if arm != "joint":
        return PK
    out = PK + CURVE
    if scenario != "population":
        out += CURVE_IIV
    if scenario == "associated":
        out += ["omega_covariance[ETA_W0,ETA_CL]"]
    return out


# Descriptive bounds on the weight measurement error, as fractions of its truth (set after the first
# full run, see the module docstring).
SIGMA_W_COLLAPSED_BELOW = 0.1
SIGMA_W_INFLATED_ABOVE = 2.0


def fit(model, events, held_path, out, uncertainty=True):
    command = [MANTRA, "fit", model, events, "--held-request", held_path]
    if not uncertainty:
        command.append("--no-uncertainty")
    result, seconds = run(command)
    if result.returncode != 0:
        return {"status": "failed", "failure": "command", "error": error_line(result),
                "seconds": seconds}
    out.write_bytes(result.stdout.encode())
    fit_json = json.loads(result.stdout)
    if fit_json.get("uncertainty_unavailable"):
        # Kept with its uncertainty unavailable (issue #323): a failed fit by the declared rule,
        # whose own estimates are where it went.
        return {"status": "failed", "failure": "uncertainty_unavailable",
                "error": fit_json["uncertainty_unavailable"], "seconds": seconds,
                "point_only": {"status": "ok", "converged": fit_json["converged"],
                               "values": point_values(fit_json)}}
    return {"status": "ok", "fit": fit_json, "seconds": seconds}


def point_values(fit_json):
    """Every estimand's point estimate, read from the fitted model itself."""
    model = fit_json["model"]
    out = {p["id"]: p["value"] for p in model["parameters"] if p["id"] in TRUTH}
    for block in model.get("random_effects", []):
        effects, covariance = block["effects"], block.get("covariance")
        if covariance is None:
            continue
        for i, a in enumerate(effects):
            for j, b in enumerate(effects):
                name = f"omega_variance[{a}]" if i == j else f"omega_covariance[{a},{b}]"
                if name in TRUTH:
                    out[name] = covariance[i][j]
    return out


def fit_recorded(model, events, held_path, out):
    """A fit with its default uncertainty; where its command fails, the same fit without its
    uncertainty, to record where it went (it enters no bias or coverage). A fit kept with its
    uncertainty unavailable already says where it went."""
    result = fit(model, events, held_path, out)
    if result["status"] == "ok" or result["failure"] == "uncertainty_unavailable":
        return result
    point = fit(model, events, held_path, out.with_name(out.stem + "_point.json"), uncertainty=False)
    result["point_only"] = (
        {"status": "ok", "converged": point["fit"]["converged"],
         "values": point_values(point["fit"])} if point["status"] == "ok"
        else {"status": "failed", "error": point["error"]})
    return result


def start_values(model_path):
    package = json.loads(model_path.read_text())
    return {p["id"]: p["value"] for p in package["scientific_model"]["parameters"]
            if p["id"] in TRUTH}


def summary_name(descriptor):
    if descriptor["kind"] == "omega_variance":
        return descriptor["parameter"]
    if descriptor["kind"] == "omega_covariance":
        return descriptor["parameter"]
    return descriptor["parameter"]


def estimates(fit_json):
    """Estimand -> estimate, standard error and 95% interval (on the coordinate's chart for a
    fixed effect or residual, on the natural scale for a variance or covariance)."""
    out = {}
    for summary in (fit_json.get("uncertainty") or {}).get("parameter_summaries", []):
        d = summary["descriptor"]
        name = summary_name(d)
        if name not in TRUTH:
            continue
        natural = summary.get("natural") or {}
        coordinate = summary.get("coordinate") or {}
        interval = None
        if d["kind"] in ("omega_variance", "omega_covariance"):
            sd = natural.get("standard_deviation")
            if sd is not None:
                interval = (natural["estimate"] - 1.96 * sd, natural["estimate"] + 1.96 * sd)
        else:
            sd = coordinate.get("standard_deviation")
            if sd is not None:
                lo, hi = coordinate["estimate"] - 1.96 * sd, coordinate["estimate"] + 1.96 * sd
                # A standard error large enough to overflow `exp` is an interval to infinity.
                with np.errstate(over="ignore"):
                    interval = (float(np.exp(lo)), float(np.exp(hi))) \
                        if d["chart"] == "log_positive" else (lo, hi)
        out[name] = {"estimate": natural.get("estimate"),
                     "standard_error": natural.get("standard_deviation"), "interval": interval}
    for p in fit_json["model"]["parameters"]:
        if p["id"] in TRUTH and p["id"] not in out:
            out[p["id"]] = {"estimate": p["value"], "standard_error": None, "interval": None}
    return out


def plug_in_series(weight_fit, population):
    """Each subject's curve at the measurement-only fit's estimates and modes, every 2 h."""
    values = {p["id"]: p["value"] for p in weight_fit["model"]["parameters"]}
    effects = weight_fit["model"]["random_effects"][0]["effects"]
    modes = {s["subject"]: dict(zip(effects, s["eta"]))
             for s in weight_fit["population_evaluation"]["subjects"]}
    truth = {**data.TRUTH, **{k: values[k] for k in ("W0", "WMAX", "T50", "HILL")}}
    grid = np.arange(data.WINDOW[0], data.WINDOW[1] + 1e-9, SERIES_STEP_H)
    series = {}
    for s in population:
        m = modes[s["id"]]
        series[s["id"]] = [(float(t), float(data.curve(t, m["ETA_W0"], m["ETA_WMAX"], truth)))
                           for t in grid]
    return series


def replicate(scenario, index, work_root):
    work = work_root / scenario / f"r{index:03d}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    seed = (20261103 + 7919 * index + 104729 * SCENARIOS.index(scenario)) % (2 ** 32)
    kind = scenario if scenario in ("associated", "population") else "structural"
    population = data.simulate(seed, SUBJECTS, DESIGN_OF[scenario], kind)
    write_json(work / "joint.events.json", data.joint_events(population))
    write_json(work / "held_joint.json", held(*data.HELD_JOINT))
    arms = {"joint": fit_recorded(REC / f"{MODEL_OF[scenario]}.model.json",
                                  work / "joint.events.json", work / "held_joint.json",
                                  work / "fit_joint.json")}
    if scenario in DENSITY:
        write_json(work / "held_pk.json", held(*data.HELD_PK))
        write_json(work / "held_weight.json", held(*data.HELD_WEIGHT))
        measured = {s["id"]: list(zip(s["wt_times"], s["wt"])) for s in population}
        write_json(work / "interpolation.events.json", data.series_events(population, measured))
        arms["interpolation"] = fit_recorded(REC / "pk.model.json",
                                             work / "interpolation.events.json",
                                             work / "held_pk.json", work / "fit_interpolation.json")
        write_json(work / "weight.events.json", data.weight_events(population))
        upstream = fit_recorded(REC / "weight.model.json", work / "weight.events.json",
                                work / "held_weight.json", work / "fit_weight.json")
        if upstream["status"] != "ok":
            arms["plug_in"] = {"status": "failed", "failure": upstream["failure"],
                               "error": "measurement-only fit: " + upstream["error"],
                               "seconds": upstream["seconds"]}
        else:
            series = plug_in_series(upstream["fit"], population)
            write_json(work / "plug_in.events.json", data.series_events(population, series))
            arms["plug_in"] = fit_recorded(REC / "pk.model.json", work / "plug_in.events.json",
                                           work / "held_pk.json", work / "fit_plug_in.json")
            arms["plug_in"]["seconds"] += upstream["seconds"]
        # The plug-in's first stage, the measurement-only fit, is part of the arm.
        measurement = {k: v for k, v in upstream.items()
                       if k in ("status", "failure", "point_only")}
        if upstream["status"] == "ok":
            measurement.update(converged=upstream["fit"]["converged"],
                               values=point_values(upstream["fit"]))
        arms["plug_in"]["measurement"] = measurement
    for arm in arms.values():
        if arm["status"] == "ok":
            fit_json = arm.pop("fit")
            arm["converged"] = fit_json["converged"]
            arm["estimates"] = estimates(fit_json)
            arm["values"] = point_values(fit_json)
    return {"replicate": index, "seed": seed, "arms": arms}


def arm_converged(arm):
    """Converged in every one of the arm's fits (the plug-in has two)."""
    return arm["converged"] and arm.get("measurement", {}).get("converged", True)


def where_it_went(arm):
    """The point estimates of a fit, or where a failed one went: its own estimates where it was
    kept with its uncertainty unavailable (issue #323), else its rerun without uncertainty."""
    if arm["status"] == "ok":
        return arm.get("values")
    point = arm.get("point_only") or {}
    return point.get("values") if point.get("status") == "ok" else None


def boundary(scenario, arm, fits):
    """How many fits left the weight measurement error collapsed or inflated, and which
    parameters stayed at their start values (descriptive; see the module docstring)."""
    stages = [("measurement", [f.get("measurement", {}) for f in fits], "weight")] \
        if arm == "plug_in" else []
    stages.append(("fit", fits, MODEL_OF[scenario] if arm == "joint" else "pk"))
    out = {}
    for stage, records, model in stages:
        points = [where_it_went(r) if r else None for r in records]
        start = start_values(REC / f"{model}.model.json")
        sigma = [p["SIGMA_W"] for p in points if p and "SIGMA_W" in p]
        entry = {"recorded": sum(p is not None for p in points)}
        if sigma:
            truth = TRUTH["SIGMA_W"]
            entry["sigma_w_collapsed"] = sum(v < SIGMA_W_COLLAPSED_BELOW * truth for v in sigma)
            entry["sigma_w_inflated"] = sum(v > SIGMA_W_INFLATED_ABOVE * truth for v in sigma)
        # At its start to the rounding of the chart's round trip (a log chart's exp(log x)).
        entry["at_start"] = {k: n for k in start
                             if (n := sum(p is not None and k in p
                                          and abs(p[k] - start[k]) <= 1e-12 * abs(start[k])
                                          for p in points))}
        out[stage] = entry
    return out


def summarize(scenario, outcomes):
    rows = []
    arms = ["joint"] + (["plug_in", "interpolation"] if scenario in DENSITY else [])
    for arm in arms:
        fits = [o["arms"][arm] for o in outcomes]
        failed = sum(f["status"] != "ok" for f in fits)
        unconverged = sum(f["status"] == "ok" and not arm_converged(f) for f in fits)
        for estimand in estimands(scenario, arm):
            truth = TRUTH[estimand]
            values, covered, errors = [], 0, []
            for f in fits:
                if f["status"] != "ok" or estimand not in f["estimates"]:
                    continue
                e = f["estimates"][estimand]
                values.append(e["estimate"])
                if e["interval"] is not None:
                    covered += e["interval"][0] <= truth <= e["interval"][1]
                if e["standard_error"] is not None:
                    errors.append(e["standard_error"])
            values = np.array(values, dtype=float)
            n = len(fits)
            row = {"arm": arm, "estimand": estimand, "truth": truth, "replicates": n,
                   "failed": failed, "unconverged": unconverged, "estimated": int(values.size)}
            if values.size:
                row.update({
                    "mean": float(values.mean()),
                    "relative_bias": float((values.mean() - truth) / truth),
                    "rmse": float(np.sqrt(np.mean((values - truth) ** 2))),
                    "empirical_sd": float(values.std(ddof=1)) if values.size > 1 else None,
                    "mean_standard_error": float(np.mean(errors)) if errors else None,
                    "coverage": covered / n,
                })
            if arm == "joint":
                key = ("relative_bias_covariance" if estimand.startswith("omega_covariance")
                       else "relative_bias_variance" if estimand.startswith("omega_variance")
                       else "relative_bias_fixed")
                bound = TOLERANCES[key]
                low, high = TOLERANCES["coverage"]
                bias_ok = values.size > 0 and abs(row["relative_bias"]) <= bound
                coverage_ok = values.size > 0 and low <= row["coverage"] <= high
                row["verdict"] = {"relative_bias_within": bound, "relative_bias_ok": bool(bias_ok),
                                  "coverage_within": [low, high], "coverage_ok": bool(coverage_ok)}
            rows.append(row)
    runtime = {arm: float(np.median([o["arms"][arm]["seconds"] for o in outcomes]))
               for arm in arms}
    failures = []
    for o in outcomes:
        for arm in arms:
            record = o["arms"][arm]
            if record["status"] == "ok":
                continue
            point = record.get("point_only") or (record.get("measurement") or {}).get("point_only")
            failures.append({"replicate": o["replicate"], "arm": arm,
                             "failure": record["failure"], "error": record["error"],
                             **({"without_uncertainty": point} if point else {})})
    replicates = [{"replicate": o["replicate"], "seed": o["seed"],
                   "arms": {arm: {k: v for k, v in o["arms"][arm].items()
                                  if k in ("status", "failure", "converged", "values",
                                           "point_only", "measurement")}
                            for arm in arms}} for o in outcomes]
    return {"scenario": scenario, "design": DESIGN_OF[scenario], "model": MODEL_OF[scenario],
            "weight_times": data.DESIGNS[DESIGN_OF[scenario]], "rows": rows,
            "boundary": {arm: boundary(scenario, arm, [o["arms"][arm] for o in outcomes])
                         for arm in arms},
            "median_seconds": runtime, "failures": failures, "replicates": replicates}


def figures(report, mode):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style as style
    style.use()
    assets = LAYER / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    density = [s for s in report["scenarios"] if s["scenario"] in DENSITY]
    if not density:
        return
    colors = {"joint": style.TEAL, "plug_in": style.PURPLE, "interpolation": style.BLUE}
    labels = {"joint": "joint", "plug_in": "frozen plug-in", "interpolation": "interpolation"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(density))
    for arm, offset in [("joint", -0.25), ("plug_in", 0.0), ("interpolation", 0.25)]:
        rows = [{r["estimand"]: r for r in s["rows"] if r["arm"] == arm}["BWCL"] for s in density]
        axes[0].bar(x + offset, [100 * r.get("relative_bias", np.nan) for r in rows], 0.25,
                    color=colors[arm], label=labels[arm])
        axes[1].bar(x + offset, [r.get("coverage", np.nan) for r in rows], 0.25,
                    color=colors[arm], label=labels[arm])
    for ax in axes:
        ax.set_xticks(x, [f"{len(s['weight_times'])} weight(s)" for s in density])
    axes[0].axhline(0, color=style.TEXT_LIGHT, lw=0.8)
    axes[0].set_ylabel("BWCL relative bias (%)")
    axes[1].axhline(0.95, color=style.TEXT_LIGHT, lw=0.8, ls="--")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("BWCL 95% interval coverage")
    axes[0].legend(fontsize=7)
    axes[0].set_title("The clearance exponent by design and arm")
    axes[1].set_title("Does its interval carry the curve's uncertainty?")
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(assets, "density", "svg", mode))
    plt.close(fig)

    # Where each fit left the weight measurement error; a failed fit where it went (hollow).
    short = {"m1": "1 weight", "m2": "2 weights", "m3": "3 weights", "m5": "5 weights",
             "associated": "3, associated", "population": "3, population curve"}
    truth = TRUTH["SIGMA_W"]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for k, scenario in enumerate(report["scenarios"]):
        for arm, offset in [("joint", -0.17), ("plug_in", 0.17)]:
            points = []
            for record in scenario["replicates"]:
                fitted = record["arms"].get(arm)
                if fitted is None:
                    continue
                stage = fitted.get("measurement", {}) if arm == "plug_in" else fitted
                values = where_it_went(stage) if stage else None
                if values and "SIGMA_W" in values:
                    points.append((values["SIGMA_W"], stage["status"] != "ok"))
            n = max(len(points) - 1, 1)
            for i, (value, rerun) in enumerate(points):
                x = k + offset + 0.24 * (i / n - 0.5)
                ax.scatter([x], [max(value, 1e-14)], s=10, linewidths=0.8,
                           facecolors="none" if rerun else colors[arm], edgecolors=colors[arm])
    for level, style_ in [(truth, "-"), (SIGMA_W_COLLAPSED_BELOW * truth, ":"),
                          (SIGMA_W_INFLATED_ABOVE * truth, ":")]:
        ax.axhline(level, color=style.TEXT_LIGHT, lw=0.8, ls=style_)
    ax.set_yscale("log")
    ax.set_xticks(range(len(report["scenarios"])),
                  [short[s["scenario"]] for s in report["scenarios"]])
    ax.set_ylabel("fitted SIGMA_W (kg)")
    ax.scatter([], [], s=10, color=colors["joint"], label="joint")
    ax.scatter([], [], s=10, color=colors["plug_in"], label="plug-in, measurement-only fit")
    ax.scatter([], [], s=10, facecolors="none", edgecolors=style.TEXT_MUTED,
               label="failed fit, where it went")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("The weight measurement error each fit ended at (truth solid, bounds dotted)")
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(assets, "sigma_w", "svg", mode))
    plt.close(fig)


def recovery():
    mode = MODE
    work_root = ROOT / "target/covariate-trajectories" / mode
    identification = {}
    for scenario in SCENARIOS:
        work = work_root / scenario / "design"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        kind = scenario if scenario in ("associated", "population") else "structural"
        population = data.simulate(20261103, SUBJECTS, DESIGN_OF[scenario], kind)
        write_json(work / "joint.events.json", data.joint_events(population))
        # Assessed in the fit's own coordinates: what the fit holds is held here too.
        identification[scenario] = identify(REC / f"{MODEL_OF[scenario]}.model.json",
                                            work / "joint.events.json", LAPLACE_OPERATOR, work,
                                            "design", data.HELD_JOINT, weakest=2)
    tasks = [(s, r) for s in SCENARIOS for r in range(REPLICATES)]
    results = {s: [] for s in SCENARIOS}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for (s, _), outcome in zip(tasks, pool.map(lambda t: replicate(*t, work_root), tasks)):
            results[s].append(outcome)
    report = {
        "schema_version": "mantra.covariate-trajectories-recovery/v1alpha1",
        "mode": mode, "subjects": SUBJECTS, "replicates": REPLICATES,
        "truth": TRUTH, "held": {"joint": data.HELD_JOINT, "pk": data.HELD_PK,
                                 "weight": data.HELD_WEIGHT},
        "tolerances": TOLERANCES,
        "descriptive_bounds": {"sigma_w_collapsed_below": SIGMA_W_COLLAPSED_BELOW,
                               "sigma_w_inflated_above": SIGMA_W_INFLATED_ABOVE},
        "design": {"dose_mg": data.DOSE_MG, "doses": data.DOSES, "pk_after_dose": data.PK_AFTER_DOSE,
                   "window": data.WINDOW, "weights": data.DESIGNS,
                   "plug_in_series_step_h": SERIES_STEP_H},
        "identification": identification,
        "scenarios": [summarize(s, results[s]) for s in SCENARIOS],
    }
    if PILOT:
        # A pilot (fewer replicates, to time the tier) never writes the study's evidence.
        write_json(work_root / "pilot.json", report)
        return
    figures(report, mode)
    if not SMOKE:
        evidence_provenance.stamp(report, ROOT)
    write_json(evidence_tier.report_path(LAYER / "reports", "recovery", mode), report)


if args.page == "exactness":
    exactness()
else:
    if MODE is None:
        raise SystemExit("--page recovery needs --mode")
    recovery()
