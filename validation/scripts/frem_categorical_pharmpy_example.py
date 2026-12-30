#!/usr/bin/env python3
"""The tutorials' categorical FREM case, worked (issue #302), on demand.

    uv run --project adapters/pharmpy python validation/scripts/frem_categorical_pharmpy_example.py [ROOT]

The Pharmpy and PMXFrem FREM tutorials model a binary covariate (sex, say) as one more Gaussian
coordinate of the joint block: a 0/1 column, its proportion as its mean, its covariance with the
response effects estimated like a continuous covariate's. A multi-level covariate becomes one such
column per non-reference level. Pharmpy's FREM post-processing then reports a categorical
covariate's effect as the ratio of a parameter's conditional median at the non-mode value against
the mode (`calculate_results_from_samples`, `categorical=[...]`).

This script simulates one population with numpy (one-compartment oral PK; weight on the identity
scale, as Pharmpy's FREM models a continuous covariate; sex binary with probability 0.4 of F, F
shifting ETA_CL and weight; a quarter of the sexes missing completely at random) and fits it twice
with MANTRA:

* **the general location model** (`frem construct` with SEX categorical, reference M): the
  contrast F against M on ETA_CL with its delta-method interval, unadjusted and adjusted for
  weight;
* **the tutorials' surrogate**: SEX as a 0/1 numeric column, a continuous FREM covariate with an
  identity transform at 0; drawn from 500 times (`uncertainty --draws 500`), and the same joint
  block and draws handed to Pharmpy's `calculate_results_from_samples` with `categorical=['SEX']`
  (`pharmpy-core` 2.4.0, `rescale=False`).

It reports both beside the truth, with Pharmpy's effect beside the same quantity computed here from
the same draws (so the comparison is of conventions, not arithmetic), and the differences:

1. Pharmpy's categorical effect is the Gaussian regression of the effect on the 0/1 column, its
   slope `Omega_ps / Omega_ss` times one. On complete data that slope is the difference in means
   between the groups, the general location contrast. With a category missing, the surrogate
   marginalizes the column as a Gaussian coordinate, and the general location model as the exact
   mixture over the two levels.
2. The surrogate's density of a 0/1 value is a Gaussian density at a point, not a probability, so
   its objective is not the likelihood of the data, and it puts probability on values that are
   neither 0 nor 1.
3. The surrogate's effect is "each": the column alone. The general location model reports the
   contrast unadjusted and adjusted for the continuous covariates, named by what it conditions on.

Nothing NONMEM runs, and no objective is compared.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evidence_provenance  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/frem/categorical/example"
WORK = ROOT / "target/frem_categorical_example"
WORK.mkdir(parents=True, exist_ok=True)
(DIR / "reports").mkdir(parents=True, exist_ok=True)
MANTRA = ROOT / "target/release/mantra"
BASE = ROOT / "validation/frem/fixtures/base.model.json"
N = 300
DOSE = 100.0
TIMES = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0]
PROBABILITY_F = 0.4
# F's shift of (ETA_CL, WT on its identity coordinate, kg).
SHIFT_F = (0.3, -6.0)
SD = np.array([0.3, 0.25, 0.4, 12.0])
CORR = np.array([
    [1.0, 0.2, 0.0, 0.6],
    [0.2, 1.0, 0.0, 0.5],
    [0.0, 0.0, 1.0, 0.0],
    [0.6, 0.5, 0.0, 1.0],
])
OMEGA = CORR * np.outer(SD, SD)
WT_MEAN = 75.0
MISSING = 0.25
CELLS = {
    "OMEGA_2_2": "omega_variance[ETA_CL]", "OMEGA_3_2": "omega_covariance[ETA_V,ETA_CL]",
    "OMEGA_3_3": "omega_variance[ETA_V]", "OMEGA_4_2": "frem_covariance[Z_WT,ETA_CL]",
    "OMEGA_4_3": "frem_covariance[Z_WT,ETA_V]", "OMEGA_4_4": "frem_variance[Z_WT]",
    "OMEGA_5_2": "frem_covariance[Z_SEX,ETA_CL]", "OMEGA_5_3": "frem_covariance[Z_SEX,ETA_V]",
    "OMEGA_5_4": "frem_covariance[Z_SEX,Z_WT]", "OMEGA_5_5": "frem_variance[Z_SEX]",
}
CODE = """$PROBLEM categorical frem comparison
$INPUT ID TIME DV AMT WT SEX FREMTYPE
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
$THETA (0,4) (0,20) (0,1.2) 75 0.4
$OMEGA 0.16
$OMEGA BLOCK(4) 0.09 0.01 0.06 0.02 0.01 0.04 0.1 0.1 0.1 0.24
$SIGMA 0.01
"""


def run(command):
    result = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{command[1]} failed: {result.stderr[-800:]}")
    return result


def simulate():
    rng = np.random.default_rng(302_302)
    female = rng.uniform(size=N) < PROBABILITY_F
    draws = rng.multivariate_normal(np.zeros(4), OMEGA, N)
    eta = draws[:, :3].copy()
    eta[:, 0] += SHIFT_F[0] * female
    wt = WT_MEAN + draws[:, 3] + SHIFT_F[1] * female
    seen = rng.uniform(size=N) > MISSING
    cl, v, ka = 4.0 * np.exp(eta[:, 0]), 20.0 * np.exp(eta[:, 1]), 1.2 * np.exp(eta[:, 2])
    general, surrogate, rows = [], [], []
    for i in range(N):
        sid = f"s{i + 1:03d}"
        w = round(float(wt[i]), 3)
        sex = ("F" if female[i] else "M") if seen[i] else None
        pk = [{"subject": sid, "time": 0.0, "order": None, "kind": "dose",
               "administration": "extravascular", "amount": DOSE}]
        k = cl[i] / v[i]
        values = []
        for t in TIMES:
            mean = DOSE / v[i] * ka[i] / (ka[i] - k) * (np.exp(-k * t) - np.exp(-ka[i] * t))
            value = float(mean + rng.normal(0.0, np.sqrt(0.05 ** 2 + (0.1 * mean) ** 2)))
            values.append(value)
            pk.append({"subject": sid, "time": t, "order": None, "kind": "observation", "value": value})
        for records, sex_value in ((general, sex), (surrogate, None if sex is None else float(sex == "F"))):
            records.append({"subject": sid, "time": 0.0, "order": None, "kind": "covariate_value",
                            "covariate": "WT", "value": w})
            record = {"subject": sid, "time": 0.0, "order": None, "kind": "covariate_value", "covariate": "SEX"}
            if sex_value is None:
                record["missing"] = "not_recorded"
            else:
                record["value"] = sex_value
            records.append(record)
            records.extend(dict(r) for r in pk)
        rows.append({"ID": i + 1, "TIME": 0.0, "DV": 0.0, "AMT": DOSE, "WT": w,
                     "SEX": float(female[i]), "FREMTYPE": 0})
        for t, value in zip(TIMES, values):
            rows.append({"ID": i + 1, "TIME": t, "DV": value, "AMT": 0.0, "WT": w,
                         "SEX": float(female[i]), "FREMTYPE": 0})
    for records in (general, surrogate):
        for row, record in enumerate(records):
            record["source_row"] = row
    missing = {"policy": "explicit_states", "states": ["not_recorded"]}
    weight = {"id": "WT", "value": {"type": "numeric", "unit": "kg"}, "missingness": {"policy": "forbidden"}}
    units = {"time": "h", "amount": "mg", "concentration": "mg/L"}
    return (
        {"schema_version": "mantra.events/v1alpha5", "units": units, "records": general, "covariates": [
            weight, {"id": "SEX", "value": {"type": "categorical", "levels": ["M", "F"]}, "missingness": missing}]},
        {"schema_version": "mantra.events/v1alpha5", "units": units, "records": surrogate, "covariates": [
            weight, {"id": "SEX", "value": {"type": "numeric", "unit": "1"}, "missingness": missing}]},
        pd.DataFrame(rows),
        int(seen.sum()),
        # This population's own drawn effects: F's mean ETA_CL less M's, over every subject.
        float(eta[female, 0].mean() - eta[~female, 0].mean()),
    )


def write(path, value):
    Path(path).write_bytes((json.dumps(value, indent=1) + "\n").encode())


def main():
    general, surrogate, df, recorded, drawn = simulate()
    weight = {"covariate": "WT", "transform": {"kind": "identity", "reference": 70.0}}
    targets = ["ETA_CL", "ETA_V"]
    work = WORK / "general_location"
    work.mkdir(exist_ok=True)
    write(work / "events.json", general)
    write(work / "request.json", {"schema_version": "mantra.frem-construction-request/v1alpha1",
                                  "covariates": [weight], "targets": targets,
                                  "categorical": [{"covariate": "SEX", "reference": "M"}]})
    run([MANTRA, "frem", "construct", BASE, work / "events.json", "--request", work / "request.json",
         "--package", work / "frem.model.json", "--overwrite"])
    run([MANTRA, "fit", work / "frem.model.json", work / "events.json", "--output", work / "fit.json",
         "--max-iterations", "300"])
    run([MANTRA, "frem", "report", work / "frem.model.json", work / "events.json", "--fit-result",
         work / "fit.json", "--output", work / "report.json"])
    general_fit = json.loads((work / "fit.json").read_text())
    general_report = json.loads((work / "report.json").read_text())
    contrast = general_report["categorical"]["covariates"][0]["contrasts"][0]
    cl = contrast["effects"][0]
    adjusted = next(a for a in cl["adjusted"] if a["subset"] == ["WT"])

    work = WORK / "surrogate"
    work.mkdir(exist_ok=True)
    write(work / "events.json", surrogate)
    write(work / "request.json", {"schema_version": "mantra.frem-construction-request/v1alpha1",
                                  "covariates": [weight, {"covariate": "SEX", "transform": {"kind": "identity",
                                                                                             "reference": 0.0}}],
                                  "targets": targets})
    run([MANTRA, "frem", "construct", BASE, work / "events.json", "--request", work / "request.json",
         "--package", work / "frem.model.json", "--overwrite"])
    run([MANTRA, "fit", work / "frem.model.json", work / "events.json", "--output", work / "fit.json",
         "--max-iterations", "300"])
    run([MANTRA, "uncertainty", work / "frem.model.json", work / "events.json", "--fit-result",
         work / "fit.json", "--draws", "500", "--output", work / "uncertainty.json"])
    surrogate_fit = json.loads((work / "fit.json").read_text())
    uncertainty = json.loads((work / "uncertainty.json").read_text())
    names = [p["parameter"] for p in uncertainty["parameters"]]
    estimate = dict(zip(names, uncertainty["fitted_point"]["natural_values"]))
    draws = [dict(zip(names, d["natural_values"])) for d in uncertainty["draws"]
             if d["status"] == "ok" and d.get("natural_values")]

    model = pm.read_model_from_string(CODE)
    model = pm.set_dataset(model, df, datatype="nonmem")
    means = [70.0 + estimate["MU_WT"], estimate["MU_SEX"]]
    estimates = pd.Series({**{name: estimate[cell] for name, cell in CELLS.items()},
                           "THETA_1": 4.0, "THETA_2": 20.0, "THETA_3": 1.2, "THETA_4": means[0],
                           "THETA_5": means[1], "OMEGA_1_1": 0.16, "SIGMA_1_1": 0.01})
    baselines = df.groupby("ID").first()
    individual = pd.DataFrame({"ETA_1": 0.0, "ETA_2": 0.0, "ETA_3": 0.0,
                               "ETA_4": baselines["WT"] - means[0], "ETA_5": baselines["SEX"] - means[1]},
                              index=baselines.index)
    results = ModelfitResults(parameter_estimates=estimates, ofv=surrogate_fit["objective"],
                              individual_estimates=individual)
    parvecs = pd.DataFrame([{name: d[cell] for name, cell in CELLS.items()} for d in draws])
    pharmpy = calculate_results_from_samples(model, results, ["WT"], ["SEX"], parvecs, rescale=False)
    theirs = float(pharmpy.covariate_effects.loc[("CL", "SEX", "other"), "mean"])
    mode = float(pharmpy.covariate_statistics.loc["SEX", "ref"])
    other = float(pharmpy.covariate_statistics.loc["SEX", "other"])
    slope = lambda values: values["frem_covariance[Z_SEX,ETA_CL]"] / values["frem_variance[Z_SEX]"]  # noqa: E731
    formula_draw_mean = float(np.mean([np.exp(slope(d) * (other - mode)) for d in draws]))
    at_estimate = float(np.exp(slope(estimate) * (other - mode)))
    # The truth: F against M on ETA_CL, unadjusted and adjusted for weight.
    b_wt = OMEGA[0, 3] / OMEGA[3, 3]
    out = {
        "schema_version": "mantra.frem-categorical-example/v1alpha1",
        "pharmpy_core": __import__("pharmpy").__version__,
        "subjects": N,
        "sexes_recorded": recorded,
        "draws": len(draws),
        "pharmpy_mode": mode,
        "pharmpy_other": other,
        "truth": {"ratio": float(np.exp(SHIFT_F[0])), "drawn_ratio": float(np.exp(drawn)),
                  "adjusted_ratio": float(np.exp(SHIFT_F[0] - b_wt * SHIFT_F[1]))},
        "general_location": {
            "converged": bool(general_fit.get("converged")),
            "ratio": cl["ratio"]["estimate"],
            "shift": cl["shift"]["estimate"],
            "shift_se": cl["shift"].get("standard_error"),
            "adjusted_shift": adjusted["shift"]["estimate"],
            "adjusted_se": adjusted["shift"].get("standard_error"),
            "probability_F": general_report["categorical"]["covariates"][0]["level_probabilities"][1]["probability"]["estimate"],
        },
        "surrogate": {
            "converged": bool(surrogate_fit.get("converged")),
            "pharmpy_draw_mean": theirs,
            "formula_draw_mean": formula_draw_mean,
            "at_estimate": at_estimate,
            "difference": theirs - formula_draw_mean,
            "mean_of_column": estimate["MU_SEX"],
            # The surrogate's mass outside {0, 1}: its Gaussian's probability below -0.5 or above 1.5.
            "mass_off_the_levels": float(
                __import__("scipy.stats", fromlist=["norm"]).norm.cdf(-0.5, estimate["MU_SEX"],
                                                                      np.sqrt(estimate["frem_variance[Z_SEX]"]))
                + __import__("scipy.stats", fromlist=["norm"]).norm.sf(1.5, estimate["MU_SEX"],
                                                                       np.sqrt(estimate["frem_variance[Z_SEX]"]))),
        },
    }
    evidence_provenance.stamp(out, ROOT)
    write(DIR / "reports/comparison.json", out)


main()
