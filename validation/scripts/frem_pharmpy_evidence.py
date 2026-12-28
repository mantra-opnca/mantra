#!/usr/bin/env python3
"""FREM against Pharmpy's FREM post-processing at matched inputs (issue #212), on demand.

    uv run --project adapters/pharmpy python validation/scripts/frem_pharmpy_evidence.py [ROOT]

Simulates one complete-data population with numpy (one-compartment oral PK; weight and age on the
identity scale, which is how Pharmpy's FREM models a continuous covariate), constructs and fits the
FREM model with MANTRA (`frem construct`, `fit`), draws from the fit's uncertainty (`uncertainty
--draws`) and reports it (`frem report --uncertainty`). It then hands MANTRA's fitted joint block,
and every one of the same draws, to Pharmpy's `calculate_results_from_samples` (`pharmpy-core`
2.4.0, `rescale=False`), with a Pharmpy FREM model built from a control stream whose last IIV
block is the joint one, and compares:

* the coefficients, each covariate alone (`each`) and mutually adjusted (`all`), with MANTRA's
  marginal and `all` subsets' `B_S`;
* the unexplained variability, as a standard deviation, for no covariate, each one and all, with
  `sqrt(V_S)`;
* the covariate effects at the data's 5th and 95th percentiles. Pharmpy reports the mean over the
  draws of `exp(B (p - mean))`, the data's mean as the reference; this is set beside the same
  quantity computed here from the same draws (the textbook formula, solved with numpy) and beside
  its value at the estimate (the difference is the draws' Jensen gap, not a disagreement).

Nothing NONMEM runs: Pharmpy's objective is never computed, so no objective is compared, and no
small-residual construction enters any number.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pharmpy.modeling as pm
from pharmpy.tools.frem.results import calculate_results_from_samples
from pharmpy.workflows import ModelfitResults

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(ROOT / "validation/scripts"))
import evidence_provenance  # noqa: E402

DIR = ROOT / "validation/frem"
OUT = DIR / "pharmpy"
WORK = ROOT / "target/frem_pharmpy"
WORK.mkdir(parents=True, exist_ok=True)
(OUT / "reports").mkdir(parents=True, exist_ok=True)
MANTRA = ROOT / "target/release/mantra"
N = 200
DOSE = 100.0
TIMES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
SD = np.array([0.3, 0.25, 0.4, 12.0, 10.0])
CORR = np.array([
    [1.0, 0.2, 0.0, 0.6, -0.3],
    [0.2, 1.0, 0.0, 0.5, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [0.6, 0.5, 0.0, 1.0, 0.3],
    [-0.3, 0.0, 0.0, 0.3, 1.0],
])
OMEGA = CORR * np.outer(SD, SD)
MEANS = np.array([75.0, 43.0])
COVARIATES = ["WT", "AGE"]
# Pharmpy's joint block, ETA(2..5) = (CL, V, WT, AGE): each cell's MANTRA natural name.
CELLS = {
    "OMEGA_2_2": "omega_variance[ETA_CL]", "OMEGA_3_2": "omega_covariance[ETA_V,ETA_CL]",
    "OMEGA_3_3": "omega_variance[ETA_V]", "OMEGA_4_2": "frem_covariance[Z_WT,ETA_CL]",
    "OMEGA_4_3": "frem_covariance[Z_WT,ETA_V]", "OMEGA_4_4": "frem_variance[Z_WT]",
    "OMEGA_5_2": "frem_covariance[Z_AGE,ETA_CL]", "OMEGA_5_3": "frem_covariance[Z_AGE,ETA_V]",
    "OMEGA_5_4": "frem_covariance[Z_AGE,Z_WT]", "OMEGA_5_5": "frem_variance[Z_AGE]",
}
CODE = """$PROBLEM frem comparison
$INPUT ID TIME DV AMT WT AGE FREMTYPE
$DATA data.csv IGNORE=@
$SUBROUTINE ADVAN2 TRANS2
$PK
CL = THETA(1)*EXP(ETA(2))
V = THETA(2)*EXP(ETA(3))
KA = THETA(3)*EXP(ETA(1))
S2 = V
$ERROR
IPRED = F
IF (FREMTYPE.EQ.100) IPRED = THETA(4) + ETA(4)
IF (FREMTYPE.EQ.200) IPRED = THETA(5) + ETA(5)
Y = IPRED + EPS(1)
$THETA (0,4) (0,20) (0,1.2) 75 43
$OMEGA 0.16
$OMEGA BLOCK(4) 0.09 0.01 0.06 0.02 0.01 0.04 0.1 0.1 0.1 100
$SIGMA 0.01
"""


def run(command):
    result = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{command[1]} failed: {result.stderr[-800:]}")
    return result


def simulate():
    rng = np.random.default_rng(212_212)
    draws = rng.multivariate_normal(np.r_[np.zeros(3), MEANS], OMEGA, N)
    eta, cov = draws[:, :3], draws[:, 3:]
    cl, v, ka = 4.0 * np.exp(eta[:, 0]), 20.0 * np.exp(eta[:, 1]), 1.2 * np.exp(eta[:, 2])
    records, rows, row = [], [], 0
    for i in range(N):
        sid = f"s{i + 1:03d}"
        wt, age = round(float(cov[i, 0]), 3), round(float(cov[i, 1]), 3)
        for name, value in (("WT", wt), ("AGE", age)):
            records.append({"subject": sid, "time": 0.0, "order": None, "source_row": row,
                            "kind": "covariate_value", "covariate": name, "value": value})
            row += 1
        records.append({"subject": sid, "time": 0.0, "order": None, "source_row": row, "kind": "dose",
                        "administration": "extravascular", "amount": DOSE})
        row += 1
        rows.append({"ID": i + 1, "TIME": 0.0, "DV": 0.0, "AMT": DOSE, "WT": wt, "AGE": age, "FREMTYPE": 0})
        k = cl[i] / v[i]
        for t in TIMES:
            mean = DOSE / v[i] * ka[i] / (ka[i] - k) * (np.exp(-k * t) - np.exp(-ka[i] * t))
            value = float(mean + rng.normal(0.0, np.sqrt(0.05 ** 2 + (0.1 * mean) ** 2)))
            records.append({"subject": sid, "time": t, "order": None, "source_row": row,
                            "kind": "observation", "value": value})
            rows.append({"ID": i + 1, "TIME": t, "DV": value, "AMT": 0.0, "WT": wt, "AGE": age, "FREMTYPE": 0})
            row += 1
    events = {
        "schema_version": "mantra.events/v1alpha5",
        "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
        "covariates": [
            {"id": "WT", "value": {"type": "numeric", "unit": "kg"}, "missingness": {"policy": "forbidden"}},
            {"id": "AGE", "value": {"type": "numeric", "unit": "a"}, "missingness": {"policy": "forbidden"}},
        ],
        "records": records,
    }
    return events, pd.DataFrame(rows)


def joint(values):
    """The 4x4 joint block (CL, V, WT, AGE) from MANTRA natural values by name."""
    m = np.zeros((4, 4))
    for name, cell in CELLS.items():
        i, j = (int(x) - 2 for x in name.split("_")[1:])
        m[i, j] = m[j, i] = values[cell]
    return m


def moments(sigma, subset):
    r = [0, 1]
    s = [2 + k for k in subset]
    if not s:
        return np.zeros((2, 0)), sigma[np.ix_(r, r)]
    b = sigma[np.ix_(r, s)] @ np.linalg.inv(sigma[np.ix_(s, s)])
    return b, sigma[np.ix_(r, r)] - b @ sigma[np.ix_(s, r)]


def main():
    events, df = simulate()
    (WORK / "events.json").write_bytes(json.dumps(events).encode())
    run([MANTRA, "frem", "construct", DIR / "fixtures/base.model.json", WORK / "events.json",
         "--request", DIR / "fixtures/construction.identity.request.json", "--package", WORK / "frem.model.json",
         "--overwrite"])
    run([MANTRA, "fit", WORK / "frem.model.json", WORK / "events.json", "--output", WORK / "fit.json",
         "--max-iterations", "300"])
    run([MANTRA, "uncertainty", WORK / "frem.model.json", WORK / "events.json", "--fit-result", WORK / "fit.json",
         "--draws", "500", "--output", WORK / "uncertainty.json"])
    run([MANTRA, "frem", "report", WORK / "frem.model.json", WORK / "events.json", "--fit-result", WORK / "fit.json",
         "--uncertainty", WORK / "uncertainty.json", "--output", WORK / "report.json"])
    fit = json.loads((WORK / "fit.json").read_text())
    uncertainty = json.loads((WORK / "uncertainty.json").read_text())
    report = json.loads((WORK / "report.json").read_text())
    names = [p["parameter"] for p in uncertainty["parameters"]]
    estimate = dict(zip(names, uncertainty["fitted_point"]["natural_values"]))
    draws = [dict(zip(names, d["natural_values"])) for d in uncertainty["draws"]
             if d["status"] == "ok" and d.get("natural_values")]

    model = pm.read_model_from_string(CODE)
    model = pm.set_dataset(model, df, datatype="nonmem")
    # The covariate means on Pharmpy's scale (the identity transform's reference plus MANTRA's
    # mean), and each subject's covariate coordinates as its individual estimates: the covariates
    # are observed exactly, so ETA = value - mean. Pharmpy reads these only for its individual
    # table, which is not compared.
    means = [70.0 + estimate["MU_WT"], 40.0 + estimate["MU_AGE"]]
    estimates = pd.Series({**{name: estimate[cell] for name, cell in CELLS.items()},
                           "THETA_1": 4.0, "THETA_2": 20.0, "THETA_3": 1.2, "THETA_4": means[0],
                           "THETA_5": means[1], "OMEGA_1_1": 0.16, "SIGMA_1_1": 0.01})
    baselines = df.groupby("ID").first()
    individual = pd.DataFrame({"ETA_1": 0.0, "ETA_2": 0.0, "ETA_3": 0.0,
                               "ETA_4": baselines["WT"] - means[0], "ETA_5": baselines["AGE"] - means[1]},
                              index=baselines.index)
    results = ModelfitResults(parameter_estimates=estimates, ofv=fit["objective"],
                              individual_estimates=individual)
    parvecs = pd.DataFrame([{name: d[cell] for name, cell in CELLS.items()} for d in draws])
    pharmpy = calculate_results_from_samples(model, results, COVARIATES, [], parvecs, rescale=False)

    sigma = joint(estimate)
    rows = []
    subsets = {s["kind"] if s["kind"] != "marginal" else s["subset"][0]: s for s in report["subsets"]}
    # Coefficients.
    for condition in ("each", "all"):
        for p, parameter in enumerate(["CL", "V"]):
            for k, covariate in enumerate(COVARIATES):
                theirs = float(pharmpy.coefficients.loc[(condition, parameter), covariate])
                subset = subsets["all"] if condition == "all" else subsets[covariate]
                index = subset["subset"].index(covariate)
                ours = subset["effects"][p]["coefficients"][index]["estimate"]
                rows.append({"quantity": f"coefficient {condition} {parameter}~{covariate}",
                             "mantra": ours, "pharmpy": theirs, "difference": ours - theirs})
    # Unexplained variability.
    for p, parameter in enumerate(["CL", "V"]):
        for condition, key in (("none", "none"), ("WT", "WT"), ("AGE", "AGE"), ("all", "all")):
            theirs = float(pharmpy.unexplained_variability.loc[(parameter, condition), "sd_observed"])
            ours = float(np.sqrt(subsets[key]["effects"][p]["remaining_variance"]["estimate"]))
            rows.append({"quantity": f"unexplained sd {parameter} given {condition}", "mantra": ours,
                         "pharmpy": theirs, "difference": ours - theirs})
    # Covariate effects: Pharmpy's draw mean against the same draw mean by the textbook formula,
    # and the value at the estimate.
    stats = pharmpy.covariate_statistics
    effects = []
    for p, parameter in enumerate(["CL", "V"]):
        for k, covariate in enumerate(COVARIATES):
            for condition, column in (("5th", "p5"), ("95th", "p95")):
                value, reference = float(stats.loc[covariate, column]), float(stats.loc[covariate, "mean"])
                theirs = float(pharmpy.covariate_effects.loc[(parameter, covariate, condition), "mean"])
                per_draw = [np.exp(moments(joint(d), [k])[0][p, 0] * (value - reference)) for d in draws]
                at_estimate = float(np.exp(moments(sigma, [k])[0][p, 0] * (value - reference)))
                effects.append({"quantity": f"{parameter} at {covariate} {condition} ({value:.4g})",
                                "pharmpy_draw_mean": theirs, "formula_draw_mean": float(np.mean(per_draw)),
                                "at_estimate": at_estimate,
                                "difference": theirs - float(np.mean(per_draw))})
    out = {
        "schema_version": "mantra.frem-pharmpy-comparison/v1alpha1",
        "pharmpy_core": __import__("pharmpy").__version__,
        "subjects": N,
        "draws": len(draws),
        "fit_converged": bool(fit.get("converged")),
        "point": rows,
        "effects": effects,
        "largest_point_difference": max(abs(r["difference"]) for r in rows),
        "largest_effect_difference": max(abs(e["difference"]) for e in effects),
    }
    evidence_provenance.stamp(out, ROOT)
    (OUT / "reports/comparison.json").write_bytes((json.dumps(out, indent=1) + "\n").encode())


main()
