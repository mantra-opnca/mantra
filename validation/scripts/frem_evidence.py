#!/usr/bin/env python3
"""FREM (issue #212): recovery, the fixed-effect-model identity, support and runtime.

`python3 validation/scripts/frem_evidence.py . --mode smoke|full` simulates populations with numpy
from a known joint model (closed-form one-compartment oral PK; nothing of the engine generates
data), and for each replicate runs the workflow as a user would: `mantra frem construct` from the
base model and the declared covariates, `mantra fit` (the default `Rtr`, its default uncertainty),
`mantra frem report`. Per scenario it reports, for the fixed effects, the covariate means, the
joint block's cross and covariate cells, the mutually adjusted coefficients `B_all` and the
remaining variances `V_all`: the bias, relative bias, RMSE and the coverage of the delta-method 95%
interval, against tolerances declared before the run, with failed and unconverged fits kept in the
denominators.

On complete data FREM's likelihood factorizes, so its `B_all` and `V_all` are a conventional
fixed-effect model's coefficients and IIV: the script fits that model (`CL * exp(b z + eta)`)
on the same data and reports the differences, and the objective identity
`FREM = FFEM + covariate density at its maximum`.

Every command of the CLI is run once on a FREM model and its outcome recorded (the support
matrix), and the FREM fit's wall time and peak memory are recorded beside the base model's.

Scenarios: rich and sparse sampling with 20% of each covariate missing completely at random; a
MAR mechanism (age missing more often for low weights, weight always recorded); complete data;
and two stress cases reported without a verdict: weight missing more often where it is high
(MNAR), and age skewed (a shifted gamma with the Gaussian's mean and variance).

The full tier (`just frem-recovery`, on demand) runs 100 replicates of 100 subjects per scenario;
the smoke tier (`just validation`) runs 3 replicates of 60 subjects on two scenarios and writes
only smoke-marked files.
"""
import argparse
import concurrent.futures
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
import evidence_provenance  # noqa: E402
import evidence_tier  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("root", nargs="?", default=".")
evidence_tier.add_mode_argument(parser)
parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
parser.add_argument("--follow-up", metavar="SCENARIO",
                    help="a post-hoc follow-up: this one scenario only, with --replicates, written to "
                         "reports/follow_up_<SCENARIO>.json and labelled post hoc (full mode only)")
parser.add_argument("--replicates", type=int)
args = parser.parse_args()
ROOT = Path(args.root).resolve()
MODE = args.mode
SMOKE = MODE == "smoke"
DIR = ROOT / "validation/frem"
FIX, REP, ASSETS = DIR / "fixtures", DIR / "reports", DIR / "assets"
WORK = ROOT / "target/frem_evidence" / MODE
for d in (REP, ASSETS, WORK):
    d.mkdir(parents=True, exist_ok=True)
MANTRA = ROOT / "target/release/mantra"
REPLICATES = args.replicates or (3 if SMOKE else 100)
SUBJECTS = 60 if SMOKE else 100

DOSE = 100.0
RICH = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
SPARSE = [1.0, 6.0, 24.0]
THETA = {"CL": 4.0, "V": 20.0, "Ka": 1.2, "SIGMA_ADD": 0.05, "SIGMA_PROP": 0.1}
# The true joint block over (ETA_CL, ETA_V, ETA_KA, Z_WT, Z_AGE); ETA_KA is a group of its own.
SD = np.array([0.3, 0.25, 0.4, 0.2, 10.0])
CORR = np.array([
    [1.0, 0.2, 0.0, 0.6, -0.3],
    [0.2, 1.0, 0.0, 0.5, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [0.6, 0.5, 0.0, 1.0, 0.3],
    [-0.3, 0.0, 0.0, 0.3, 1.0],
])
OMEGA = CORR * np.outer(SD, SD)
MU = np.array([0.05, 3.0])
SCENARIOS = {
    "rich_mcar": {"times": RICH, "missing": "mcar"},
    "sparse_mcar": {"times": SPARSE, "missing": "mcar"},
    "rich_mar": {"times": RICH, "missing": "mar"},
    "rich_complete": {"times": RICH, "missing": "none"},
    "stress_mnar": {"times": RICH, "missing": "mnar", "stress": True},
    "stress_skewed_age": {"times": RICH, "missing": "mcar", "skewed": True, "stress": True},
}
SMOKE_SCENARIOS = ["rich_mcar", "rich_complete"]
SEED = {name: 212_000 + 1_000 * i for i, name in enumerate(SCENARIOS)}
# Every fit's iteration cap: the CLI's default of 30 stopped a fifth of the sparse fits short of
# their optimum in the first full run (one at a gradient norm of 8), and a fit stopped short is no
# estimate of anything.
MAX_ITERATIONS = "300"
# Declared before the run: what a scenario without `stress` must meet.
TOLERANCES = {
    "location_relative_bias": 0.10,
    "variance_relative_bias": 0.25,
    "coverage": [0.88, 0.99],
    "failure_rate": 0.05,
}


def write_json(path, value):
    Path(path).write_bytes((json.dumps(value, indent=1) + "\n").encode())


def truth():
    """The estimands at the truth: B_all, V_all, the cross and covariate cells, the means."""
    r, s = [0, 1], [3, 4]
    o_rs = OMEGA[np.ix_(r, s)]
    o_ss = OMEGA[np.ix_(s, s)]
    b = o_rs @ np.linalg.inv(o_ss)
    v = OMEGA[np.ix_(r, r)] - b @ o_rs.T
    values = {"CL": THETA["CL"], "V": THETA["V"], "Ka": THETA["Ka"],
              "MU_WT": MU[0], "MU_AGE": MU[1],
              "B[ETA_CL,WT]": b[0, 0], "B[ETA_CL,AGE]": b[0, 1],
              "B[ETA_V,WT]": b[1, 0], "B[ETA_V,AGE]": b[1, 1],
              "V[ETA_CL]": v[0, 0], "V[ETA_V]": v[1, 1],
              "omega_variance[ETA_CL]": OMEGA[0, 0], "omega_variance[ETA_V]": OMEGA[1, 1],
              "frem_covariance[Z_WT,ETA_CL]": OMEGA[3, 0], "frem_variance[Z_WT]": OMEGA[3, 3],
              "frem_variance[Z_AGE]": OMEGA[4, 4]}
    return values


LOCATIONS = ["CL", "V", "Ka", "MU_WT", "MU_AGE", "B[ETA_CL,WT]", "B[ETA_CL,AGE]", "B[ETA_V,WT]",
             "B[ETA_V,AGE]", "frem_covariance[Z_WT,ETA_CL]"]
VARIANCES = ["V[ETA_CL]", "V[ETA_V]", "omega_variance[ETA_CL]", "omega_variance[ETA_V]",
             "frem_variance[Z_WT]", "frem_variance[Z_AGE]"]
# Estimands whose 95% interval the report or the fit's uncertainty gives.
COVERED = ["CL", "V", "B[ETA_CL,WT]", "B[ETA_CL,AGE]", "B[ETA_V,WT]", "V[ETA_CL]"]


def simulate(scenario, replicate):
    spec = SCENARIOS[scenario]
    rng = np.random.default_rng([SEED[scenario], replicate])
    n = SUBJECTS
    draws = rng.multivariate_normal(np.r_[np.zeros(3), MU], OMEGA, n)
    eta, z = draws[:, :3], draws[:, 3:]
    if spec.get("skewed"):
        # Age's coordinate from a shifted gamma with the Gaussian's mean and variance, keeping
        # its rank correlation with the other draws.
        shape = 2.0
        u = (np.argsort(np.argsort(z[:, 1])) + 0.5) / n
        from scipy.stats import gamma
        g = gamma.ppf(u, shape)
        z[:, 1] = MU[1] + SD[4] * (g - shape) / np.sqrt(shape)
    wt = 70.0 * np.exp(z[:, 0])
    age = 40.0 + z[:, 1]
    observed = np.ones((n, 2), dtype=bool)
    if spec["missing"] in ("mcar",):
        observed = rng.uniform(size=(n, 2)) > 0.2
    elif spec["missing"] == "mar":
        p = 1.0 / (1.0 + np.exp(-(-1.4 - 6.0 * z[:, 0])))
        observed[:, 1] = rng.uniform(size=n) > p
    elif spec["missing"] == "mnar":
        p = 1.0 / (1.0 + np.exp(-(-1.4 + 6.0 * z[:, 0])))
        observed[:, 0] = rng.uniform(size=n) > p
    cl = THETA["CL"] * np.exp(eta[:, 0])
    v = THETA["V"] * np.exp(eta[:, 1])
    ka = THETA["Ka"] * np.exp(eta[:, 2])
    records, row = [], 0
    for i in range(n):
        sid = f"s{i + 1:03d}"
        for cov, value, seen in (("WT", wt[i], observed[i, 0]), ("AGE", age[i], observed[i, 1])):
            record = {"subject": sid, "time": 0.0, "order": None, "source_row": row,
                      "kind": "covariate_value", "covariate": cov}
            if seen:
                record["value"] = round(float(value), 4)
            else:
                record["missing"] = "not_recorded"
            records.append(record)
            row += 1
        records.append({"subject": sid, "time": 0.0, "order": None, "source_row": row,
                        "kind": "dose", "administration": "extravascular", "amount": DOSE})
        row += 1
        k = cl[i] / v[i]
        for t in spec["times"]:
            mean = DOSE / v[i] * ka[i] / (ka[i] - k) * (np.exp(-k * t) - np.exp(-ka[i] * t))
            sd = np.sqrt(THETA["SIGMA_ADD"] ** 2 + (THETA["SIGMA_PROP"] * mean) ** 2)
            records.append({"subject": sid, "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": float(mean + rng.normal(0.0, sd))})
            row += 1
    missingness = {"policy": "explicit_states", "states": ["not_recorded"]} \
        if spec["missing"] != "none" else {"policy": "forbidden"}
    events = {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [
            {"id": "WT", "value": {"type": "numeric", "unit": "kg", "lower": 0.5}, "missingness": missingness},
            {"id": "AGE", "value": {"type": "numeric", "unit": "a"}, "missingness": missingness},
        ],
        "records": records,
    }
    return events, z, observed


def run(command, cwd=None, timed=False):
    if timed:
        flag = "-l" if platform.system() == "Darwin" else "-v"
        command = ["/usr/bin/time", flag] + command
    start = time.perf_counter()
    result = subprocess.run(command, capture_output=True, text=True, cwd=cwd)
    seconds = time.perf_counter() - start
    rss = None
    if timed:
        match = re.search(r"(\d+)\s+maximum resident set size", result.stderr) or \
            re.search(r"Maximum resident set size \(kbytes\): (\d+)", result.stderr)
        if match:
            rss = int(match.group(1)) * (1 if platform.system() == "Darwin" else 1024)
    return result, seconds, rss


def ffem_model(base):
    """The conventional fixed-effect model FREM equals on complete data: `CL_i = CL' exp(b z +
    eta)`, `z` the same coordinates, with `V` the IIV."""
    model = json.loads(json.dumps(base))
    sm = model["scientific_model"]
    sm["id"] = "frem-ffem-control"
    # The FREM model's response block: ETA_KA a group of its own.
    sm["random_effects"][0]["structure"] = {"kind": "block_diagonal",
                                            "blocks": [["ETA_CL", "ETA_V"], ["ETA_KA"]]}
    for name in ["B_CL_WT", "B_CL_AGE", "B_V_WT", "B_V_AGE"]:
        sm["parameters"].append({"id": name, "value": 0.0, "unit": {"symbol": "1"},
                                 "domain": "real", "role": "structural"})
    sm["parameters"] = [p if p["id"] not in ("B_CL_AGE", "B_V_AGE")
                        else {**p, "unit": {"symbol": "/a"}} for p in sm["parameters"]]
    z_wt = {"op": "log", "arg": {"op": "divide", "numerator": {"op": "covariate", "id": "WT"},
                                 "denominator": {"op": "constant", "value": 70.0}}}
    z_age = {"op": "subtract", "left": {"op": "covariate", "id": "AGE"}, "right": {"op": "constant", "value": 40.0}}
    for index, (eta, wt, age) in enumerate([("ETA_CL", "B_CL_WT", "B_CL_AGE"), ("ETA_V", "B_V_WT", "B_V_AGE")]):
        expression = sm["individual_parameters"][index]["expression"]
        expression["args"][1]["arg"] = {"op": "add", "args": [
            {"op": "random_effect", "id": eta},
            {"op": "multiply", "args": [{"op": "fixed", "id": wt}, z_wt]},
            {"op": "multiply", "args": [{"op": "fixed", "id": age}, z_age]}]}
    return model


def fitted(fit, name):
    for p in fit["model"]["parameters"]:
        if p["id"] == name:
            return p["value"]
    return None


def replicate(scenario, index):
    work = WORK / scenario / f"r{index:03d}"
    work.mkdir(parents=True, exist_ok=True)
    events, z, observed = simulate(scenario, index)
    write_json(work / "events.json", events)
    outcome = {"replicate": index, "status": "ok"}
    built, _, _ = run([str(MANTRA), "frem", "construct", str(FIX / "base.model.json"),
                       str(work / "events.json"), "--request", str(FIX / "construction.request.json"),
                       "--package", str(work / "frem.model.json"), "--overwrite"])
    if built.returncode != 0:
        return {**outcome, "status": "construct_failed", "error": built.stderr[-400:]}
    fit, seconds, rss = run([str(MANTRA), "fit", str(work / "frem.model.json"), str(work / "events.json"),
                             "--output", str(work / "fit.json"), "--max-iterations", MAX_ITERATIONS],
                            timed=True)
    if fit.returncode != 0:
        return {**outcome, "status": "fit_failed", "error": fit.stderr[-400:]}
    base, base_seconds, base_rss = run([str(MANTRA), "fit", str(FIX / "base.model.json"),
                                        str(work / "events.json"), "--output", str(work / "base.fit.json"),
                                        "--max-iterations", MAX_ITERATIONS],
                                       timed=True)
    report, _, _ = run([str(MANTRA), "frem", "report", str(work / "frem.model.json"), str(work / "events.json"),
                        "--fit-result", str(work / "fit.json"), "--output", str(work / "report.json")])
    if report.returncode != 0:
        return {**outcome, "status": "report_failed", "error": report.stderr[-400:]}
    fit_json = json.loads((work / "fit.json").read_text())
    rep = json.loads((work / "report.json").read_text())
    estimates, errors = {}, {}
    for name in ["CL", "V", "Ka", "MU_WT", "MU_AGE"]:
        estimates[name] = fitted(fit_json, name)
    unc = fit_json.get("uncertainty") or {}
    for summary in unc.get("parameter_summaries", []):
        if summary["descriptor"]["parameter"] in ("CL", "V") and summary.get("natural"):
            errors[summary["descriptor"]["parameter"]] = summary["natural"].get("standard_deviation")
    # Natural Omega cells and the covariate rows from the uncertainty report's point.
    names = [p["parameter"] for p in unc.get("parameters", [])]
    values = (unc.get("fitted_point") or {}).get("natural_values", [])
    for name, value in zip(names, values):
        if name in VARIANCES or name in LOCATIONS:
            estimates[name] = value
    all_subset = next(s for s in rep["subsets"] if s["kind"] == "all")
    for effect in all_subset["effects"][:2]:
        for covariate, coefficient in zip(all_subset["subset"], effect["coefficients"]):
            key = f"B[{effect['effect']},{covariate}]"
            estimates[key] = coefficient["estimate"]
            errors[key] = coefficient.get("standard_error")
        key = f"V[{effect['effect']}]"
        estimates[key] = effect["remaining_variance"]["estimate"]
        errors[key] = effect["remaining_variance"].get("standard_error")
    outcome.update({
        "converged": bool(fit_json.get("converged")),
        "objective": fit_json.get("objective"),
        "estimates": estimates,
        "standard_errors": errors,
        "seconds": seconds, "peak_rss_bytes": rss,
        "base_seconds": base_seconds, "base_peak_rss_bytes": base_rss,
        "base_converged": base.returncode == 0
        and bool(json.loads((work / "base.fit.json").read_text()).get("converged")),
    })
    if SCENARIOS[scenario]["missing"] == "none":
        model = ffem_model(json.loads((FIX / "base.model.json").read_text()))
        write_json(work / "ffem.model.json", model)
        control, _, _ = run([str(MANTRA), "fit", str(work / "ffem.model.json"), str(work / "events.json"),
                             "--output", str(work / "ffem.fit.json"), "--max-iterations", MAX_ITERATIONS])
        if control.returncode == 0:
            ffem = json.loads((work / "ffem.fit.json").read_text())
            sm = ffem["model"]
            cov = sm["random_effects"][0]
            omega = np.array(cov["covariance"]) if cov.get("covariance") else None
            if cov.get("covariance_cholesky"):
                lower = np.array(cov["covariance_cholesky"])
                omega = lower @ lower.T
            # The covariate density at its maximum: z ~ N(mu, S) with the sample moments, and
            # the log-Jacobian of the recorded weights.
            # From the values as recorded (rounded), as the fit read them.
            recorded = {(r["subject"], r["covariate"]): r["value"] for r in events["records"]
                        if r["kind"] == "covariate_value"}
            subjects = sorted({r["subject"] for r in events["records"]})
            wt = np.array([recorded[(sid, "WT")] for sid in subjects])
            age = np.array([recorded[(sid, "AGE")] for sid in subjects])
            z = np.c_[np.log(wt / 70.0), age - 40.0]
            zc = z - z.mean(axis=0)
            s = zc.T @ zc / len(z)
            n, k = z.shape
            density = 0.5 * n * np.log(np.linalg.det(2 * np.pi * s)) + 0.5 * n * k + np.log(wt).sum()
            outcome["ffem"] = {
                "converged": bool(ffem.get("converged")),
                "objective": ffem.get("objective"),
                "covariate_density_at_maximum": density,
                "objective_identity_difference": fit_json["objective"] - (ffem["objective"] + density),
                "coefficient_differences": {
                    "B[ETA_CL,WT]": fitted(ffem, "B_CL_WT") - estimates["B[ETA_CL,WT]"],
                    "B[ETA_CL,AGE]": fitted(ffem, "B_CL_AGE") - estimates["B[ETA_CL,AGE]"],
                    "B[ETA_V,WT]": fitted(ffem, "B_V_WT") - estimates["B[ETA_V,WT]"],
                    "B[ETA_V,AGE]": fitted(ffem, "B_V_AGE") - estimates["B[ETA_V,AGE]"],
                },
                "variance_differences": {
                    "V[ETA_CL]": float(omega[0, 0]) - estimates["V[ETA_CL]"],
                    "V[ETA_V]": float(omega[1, 1]) - estimates["V[ETA_V]"],
                },
            }
        else:
            outcome["ffem"] = {"converged": False, "error": control.stderr[-400:]}
    return outcome


def summarize(scenario, outcomes):
    values = truth()
    ok = [o for o in outcomes if o["status"] == "ok"]
    estimands = {}
    for name in LOCATIONS + VARIANCES:
        series = np.array([o["estimates"][name] for o in ok if o["estimates"].get(name) is not None])
        if len(series) == 0:
            continue
        t = values[name]
        bias = float(series.mean() - t)
        entry = {"truth": t, "replicates": int(len(series)), "mean": float(series.mean()),
                 "bias": bias, "relative_bias": bias / abs(t) if t != 0 else None,
                 "monte_carlo_se": float(series.std(ddof=1) / np.sqrt(len(series))) if len(series) > 1 else None,
                 "rmse": float(np.sqrt(((series - t) ** 2).mean()))}
        if name in COVERED:
            hits = [abs(o["estimates"][name] - t) <= 1.96 * o["standard_errors"][name]
                    for o in ok if o["standard_errors"].get(name) is not None]
            entry["coverage"] = float(np.mean(hits)) if hits else None
            entry["coverage_replicates"] = len(hits)
        estimands[name] = entry
    summary = {
        "scenario": scenario,
        "replicates": len(outcomes),
        "failed": sum(o["status"] != "ok" for o in outcomes),
        "failures": [{"replicate": o["replicate"], "status": o["status"], "error": o.get("error")}
                     for o in outcomes if o["status"] != "ok"],
        "unconverged": sum(1 for o in ok if not o["converged"]),
        "base_unconverged": sum(1 for o in ok if not o["base_converged"]),
        "estimands": estimands,
        "stress": bool(SCENARIOS[scenario].get("stress")),
        "runtime": {
            "frem_fit_seconds_median": float(np.median([o["seconds"] for o in ok])) if ok else None,
            "base_fit_seconds_median": float(np.median([o["base_seconds"] for o in ok])) if ok else None,
            "frem_peak_rss_bytes_median": float(np.median([o["peak_rss_bytes"] for o in ok if o["peak_rss_bytes"]])) if ok and any(o["peak_rss_bytes"] for o in ok) else None,
            "base_peak_rss_bytes_median": float(np.median([o["base_peak_rss_bytes"] for o in ok if o["base_peak_rss_bytes"]])) if ok and any(o["base_peak_rss_bytes"] for o in ok) else None,
        },
    }
    ffem = [o["ffem"] for o in ok if "ffem" in o and o["ffem"].get("converged") is not None]
    if ffem:
        good = [f for f in ffem if f.get("converged") and "objective_identity_difference" in f]
        summary["ffem"] = {
            "replicates": len(ffem),
            "converged": len(good),
            "largest_objective_identity_difference": max((abs(f["objective_identity_difference"]) for f in good), default=None),
            "largest_coefficient_difference": max((abs(v) for f in good for v in f["coefficient_differences"].values()), default=None),
            "largest_variance_difference": max((abs(v) for f in good for v in f["variance_differences"].values()), default=None),
        }
    if not summary["stress"] and not SMOKE:
        verdicts = {}
        for name, entry in estimands.items():
            limit = TOLERANCES["location_relative_bias"] if name in LOCATIONS else TOLERANCES["variance_relative_bias"]
            within = entry["relative_bias"] is None or abs(entry["relative_bias"]) <= limit \
                or (entry["monte_carlo_se"] is not None and abs(entry["bias"]) <= 2 * entry["monte_carlo_se"])
            verdict = {"bias": bool(within)}
            if entry.get("coverage") is not None:
                lo, hi = TOLERANCES["coverage"]
                verdict["coverage"] = bool(lo <= entry["coverage"] <= hi)
            verdicts[name] = verdict
        summary["verdicts"] = verdicts
        summary["failure_rate_within"] = summary["failed"] / max(1, summary["replicates"]) <= TOLERANCES["failure_rate"]
    return summary


METRIC_REQUEST = {
    "schema_version": "mantra.derived-metric-request/v1alpha2", "target": {"endpoint": "DV"},
    "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 24.0},
                   "event_side": "after", "end_event_side": "before"},
    "metrics": [{"id": "auc", "kind": "integral"}], "population": {"kind": "typical"},
    "numerics": {"absolute_tolerance": 1e-8, "relative_tolerance": 1e-7, "maximum_refinements": 30},
}
TRACE_REQUEST = {
    "schema_version": "mantra.output-trace-request/v1alpha1", "context": {"kind": "typical_for_subject"},
    "schedule": {"kind": "grid", "start": 0.0, "end": 24.0, "step": 6.0, "event_side": "after"},
    "row_quantities": [{"id": "conc", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}],
}


def support_matrix():
    """Every CLI command once on a FREM model: refused by name, or run."""
    with tempfile.TemporaryDirectory(prefix="mantra-frem-support-") as scratch:
        return support_rows(Path(scratch))


def support_rows(scratch):
    requests = {"metrics": METRIC_REQUEST, "outputs": TRACE_REQUEST}
    for name, request in requests.items():
        (scratch / f"{name}.json").write_bytes(json.dumps(request).encode())
    m = str(ROOT / "fixtures/frem/one_compartment_oral_frem.model.json")
    e = str(ROOT / "fixtures/frem/one_compartment_oral_frem.events.json")
    q = str(ROOT / "fixtures/frem/one_compartment_oral_frem.report-request.json")
    commands = [
        ["evaluate-population", m, e], ["fit", m, e], ["information", m, e, "--kind", "population_observed_hessian"],
        ["information", m, e], ["simulate", m, e], ["simulate", m, e, "--experiment", "joint"], ["diagnostics", m, e], ["geometry", m, e],
        ["laplace-adequacy", m, e], ["decode", m, e], ["classify", m, e], ["inspect-occasions", m, e],
        ["metrics", m, e, str(scratch / "metrics.json")], ["outputs", m, e, str(scratch / "outputs.json")],
        ["design", m, e, q], ["design-sampling", m, e, q],
        ["explore-sensitivity", m, e, q], ["identifiability", "--request", q, m, e],
        ["screen-models", "--request", q, m, e], ["inspect-model", m],
        ["frem", "simulate", m, e, "--experiment", "joint"],
    ]
    rows = []
    for command in commands:
        result, _, _ = run([str(MANTRA)] + command)
        label = " ".join(c for c in command if not c.startswith((str(ROOT), str(scratch))))
        refused = "does not support a FREM model" in result.stderr or "does not support FREM" in result.stderr \
            or "requires a model declaring population_mixture" in result.stderr \
            or "(FREM), so a draw of a subject has to say which question it answers" in result.stderr
        rows.append({"command": label, "outcome": "runs" if result.returncode == 0 else ("refused by name" if refused else "failed"),
                     "message": None if result.returncode == 0 else result.stderr.strip().splitlines()[0][:200]})
    return rows


def figures(report):
    style.use()
    scenarios = report["scenarios"]
    names = LOCATIONS + VARIANCES
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(names) + 1.5))
    width = 0.8 / max(1, len(scenarios))
    for k, scenario in enumerate(scenarios):
        ys, xs, errs = [], [], []
        for i, name in enumerate(names):
            entry = scenario["estimands"].get(name)
            if not entry or entry["relative_bias"] is None:
                continue
            ys.append(i + (k - (len(scenarios) - 1) / 2) * width)
            xs.append(entry["relative_bias"])
            se = entry["monte_carlo_se"] or 0.0
            errs.append(2 * se / abs(entry["truth"]))
        ax.errorbar(xs, ys, xerr=errs, fmt="o", ms=3, lw=1, color=style.SERIES[k % len(style.SERIES)],
                    label=scenario["scenario"])
    ax.axvline(0, color=style.TEXT_MUTED, lw=0.8)
    for x in (-TOLERANCES["location_relative_bias"], TOLERANCES["location_relative_bias"]):
        ax.axvline(x, color=style.TEXT_MUTED, lw=0.6, ls=":")
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel("relative bias (whisker: 2 Monte Carlo SE)")
    ax.set_title(f"FREM recovery: {report['replicates']} replicates of {report['subjects']} subjects")
    ax.grid(True, axis="x")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(ASSETS, "recovery_bias", "png", MODE), dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    for k, scenario in enumerate(scenarios):
        xs = [i + (k - (len(scenarios) - 1) / 2) * width for i, _ in enumerate(COVERED)]
        ys = [scenario["estimands"].get(name, {}).get("coverage") for name in COVERED]
        ax.plot([x for x, y in zip(xs, ys) if y is not None], [y for y in ys if y is not None], "o",
                ms=4, color=style.SERIES[k % len(style.SERIES)], label=scenario["scenario"])
    lo, hi = TOLERANCES["coverage"]
    ax.axhspan(lo, hi, color=style.TEXT_MUTED, alpha=0.12)
    ax.axhline(0.95, color=style.TEXT_MUTED, lw=0.8)
    ax.set_xticks(range(len(COVERED)), COVERED, rotation=20, fontsize=7)
    ax.set_ylabel("coverage of the 95% interval")
    ax.set_ylim(0.5, 1.02)
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(True, axis="y")
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(ASSETS, "recovery_coverage", "png", MODE), dpi=110)
    plt.close(fig)


def forest(report_path):
    """The CL contrasts of one replicate's report: each covariate alone and mutually adjusted."""
    rep = json.loads(Path(report_path).read_text())
    rows = []
    for subset in rep["subsets"]:
        if subset["kind"] not in ("marginal", "all"):
            continue
        cl = subset["effects"][0]
        for contrast in cl["contrasts"]:
            ratio = contrast.get("ratio")
            if ratio is None:
                continue
            se = contrast["shift"].get("standard_error") or 0.0
            shift = contrast["shift"]["estimate"]
            rows.append({"label": f"{contrast['covariate']} {contrast['value']:.4g} "
                                  f"({'alone' if subset['kind'] == 'marginal' else 'adjusted'})",
                         "ratio": ratio["estimate"], "low": float(np.exp(shift - 1.96 * se)),
                         "high": float(np.exp(shift + 1.96 * se))})
    style.use()
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(rows) + 1.2))
    for i, row in enumerate(rows):
        color = style.TEAL if "alone" in row["label"] else style.ORANGE
        ax.plot([row["low"], row["high"]], [i, i], color=color, lw=1.5)
        ax.plot(row["ratio"], i, "o", color=color)
    ax.axvline(1.0, color=style.TEXT_MUTED, lw=0.8)
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("CL ratio to the reference (95% delta-method interval)")
    ax.set_title("frem report: one replicate's CL contrasts")
    ax.grid(True, axis="x")
    fig.tight_layout()
    fig.savefig(evidence_tier.asset_path(ASSETS, "forest", "png", MODE), dpi=110)
    plt.close(fig)
    return rows


def main():
    if args.follow_up:
        if SMOKE or args.follow_up not in SCENARIOS:
            raise SystemExit("--follow-up takes a scenario of the full study")
        scenarios = [args.follow_up]
    else:
        scenarios = SMOKE_SCENARIOS if SMOKE else list(SCENARIOS)
    tasks = [(s, r) for s in scenarios for r in range(REPLICATES)]
    results = {s: [] for s in scenarios}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for (s, r), outcome in zip(tasks, pool.map(lambda t: replicate(*t), tasks)):
            results[s].append(outcome)
    report = {
        "schema_version": "mantra.frem-recovery/v1alpha1",
        "mode": MODE,
        "subjects": SUBJECTS,
        "replicates": REPLICATES,
        "truth": {"theta": THETA, "omega": OMEGA.tolist(), "mu": MU.tolist(), "estimands": truth()},
        "tolerances": TOLERANCES,
        "scenarios": [summarize(s, results[s]) for s in scenarios],
        "support": [] if args.follow_up else support_matrix(),
    }
    if args.follow_up:
        # Its replicates 0..99 are the main run's own (the seeds are per scenario and replicate):
        # a follow-up adds replicates to a scenario, it does not redraw it.
        report["post_hoc"] = True
        report["follow_up_of"] = args.follow_up
        evidence_provenance.stamp(report, ROOT)
        write_json(REP / f"follow_up_{args.follow_up}.json", report)
        return
    report["forest"] = forest(WORK / scenarios[0] / "r000" / "report.json")
    figures(report)
    if not SMOKE:
        evidence_provenance.stamp(report, ROOT)
    write_json(evidence_tier.report_path(REP, "recovery", MODE), report)


main()
