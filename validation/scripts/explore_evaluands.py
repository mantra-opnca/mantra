#!/usr/bin/env python3
"""Non-NLL evaluands on a real model (issue #65): information functionals and a #64 derived metric.

`python3 validation/scripts/explore_evaluands.py .` scans the simple population fixture with evaluands other than
the negative log likelihood and checks each against something that shares no code with the engine path under test:

* `derived_metric` (an AUC and a Tmax of subject `simple-01`, typical realisation) over `log_CL`: the one-compartment
  oral closed forms `Dose / CL` and `ln(Ka / k) / (Ka - k)`, `k = CL / V`;
* `metric_log_determinant` / `metric_min_eigenvalue` of the observed Laplace Hessian over `log_CL`: a central
  finite-difference Hessian of the population objective (11 chart coordinates, `mantra evaluate-population` values
  driven from Python with its own chart-to-model map), independent of the engine's implicit-function-theorem Hessian;
* `metric_log_determinant` of the optimizer's expected-block-product metric: reported and checked to be finite and
  not equal to the observed one (their disagreement is the radial-audit finding), a scrambled-Saltelli run whose
  Sobol' indices of the log-determinant are finite and accounted for, and the typed failure rows where the metric
  stops being positive definite (collapsed Omega).

Writes validation/explore/evaluands.md.
"""
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/explore"
FIX, ASSETS = DIR / "fixtures", DIR / "assets"
BIN = ROOT / "target/release/mantra"
ASSETS.mkdir(parents=True, exist_ok=True)
TMP = Path(tempfile.mkdtemp(prefix="mantra-evaluands-"))
MODEL, EVENTS = FIX / "simple.model.json", FIX / "simple.events.json"
base = json.loads(MODEL.read_text())
params = {p["id"]: p["value"] for p in base["scientific_model"]["parameters"]}
CL, V, KA = params["CL"], params["V"], params["Ka"]
DOSE = 100.0


def mantra(*args, check=True):
    return subprocess.run([str(BIN), *map(str, args)], cwd=ROOT, capture_output=True, text=True, check=check)


def explore(name, evaluand, axes, design, summaries=(), nuisance=None, at_fit=False):
    req = {
        "schema_version": "mantra.surface-exploration-request/v1alpha1",
        "anchor": {"kind": "fit_report" if at_fit else "model"},
        "axes": axes,
        "nuisance_treatment": nuisance or {"kind": "held_at_anchor"},
        "evaluands": [evaluand],
        "design": design,
        "summaries": list(summaries),
    }
    path = FIX / f"{name}.request.json"
    path.write_bytes((json.dumps(req, indent=2) + "\n").encode())
    bundle, out = TMP / f"{name}.bundle", TMP / f"{name}.report.json"
    extra = ["--fit-report", FIT] if at_fit else []
    mantra("explore", MODEL, EVENTS, path, *extra, "--bundle", bundle, "--output", out)
    mantra("verify-bundle", bundle)
    pts = [json.loads(l) for l in (bundle / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
    return json.loads(out.read_text()), pts


CL_AXIS = [{"coordinate": "log_CL", "range": {"kind": "chart_offset_from_anchor", "min": -0.4, "max": 0.4}}]
GRID = {"kind": "tensor_grid", "points_per_axis": 9}
metric_req = json.loads((DIR / "fixtures/oral_continuous.derived-metric-request.json").read_text()) \
    if (DIR / "fixtures/oral_continuous.derived-metric-request.json").exists() else \
    json.loads((ROOT / "validation/derived_metrics/fixtures/oral_continuous.derived-metric-request.json").read_text())
metric_req["trajectory"]["window"] = {"start": 0.0, "end": 200.0}
metric_req["metrics"] = [{"id": "auc", "kind": "integral"}, {"id": "tmax", "kind": "time_of_maximum", "tie": "first"}]


FIT = TMP / "fit.json"
mantra("fit", MODEL, EVENTS, "--output", FIT)


def derived(metric, quantity):
    return {"id": f"{metric}_simple_01", "kind": "derived_metric",
            "derived_metric": {"request": metric_req, "metric": metric, "subject": "simple-01", "quantity": quantity}}


# ---- derived metrics vs closed forms -------------------------------------------------------------
auc_rep, auc = explore("evaluand_auc", derived("auc", "value"), CL_AXIS, GRID)
tmax_rep, tmax = explore("evaluand_tmax", derived("tmax", "time"), CL_AXIS, GRID)
auc_err = tmax_err = 0.0
for a, t in zip(auc, tmax):
    cl = math.exp(a["axis_values"][0])
    k = cl / V
    auc_err = max(auc_err, abs(a["value"] - DOSE / cl) / (DOSE / cl))
    tmax_err = max(tmax_err, abs(t["value"] - math.log(KA / k) / (KA - k)))
assert auc_err < 1e-6, f"AUC closed form: {auc_err}"
assert tmax_err < 1e-4, f"Tmax closed form: {tmax_err}"
for rep in (auc_rep, tmax_rep):
    assert rep["denominators"]["failed"] == 0 and rep["denominators"]["requested"] == 9

# ---- observed-Hessian functionals vs a finite-difference Hessian ---------------------------------
labels = auc_rep["coordinate_labels"]
LAB = {l: i for i, l in enumerate(labels)}


def model_from_chart(x):
    m = json.loads(json.dumps(base))
    sm = m["scientific_model"]
    val = {"CL": np.exp(x[LAB["log_CL"]]), "V": np.exp(x[LAB["log_V"]]), "Ka": np.exp(x[LAB["log_Ka"]]),
           "SIGMA_ADD": np.exp(x[LAB["log_SIGMA_ADD"]]), "SIGMA_PROP": np.exp(x[LAB["log_SIGMA_PROP"]])}
    for p in sm["parameters"]:
        p["value"] = float(val[p["id"]])
    L = np.zeros((3, 3))
    for i in range(3):
        for j in range(i + 1):
            v = x[LAB[f"omega_log_cholesky_{i}_{j}"]]
            L[i, j] = np.exp(v) if i == j else v
    sm["random_effects"][0]["covariance"] = (L @ L.T).tolist()
    return m


def objective(x):
    path = TMP / "m.json"
    path.write_bytes(json.dumps(model_from_chart(x)).encode())
    r = mantra("evaluate-population", path, EVENTS)
    return json.loads(r.stdout)["objective"]


def fd_hessian(x, h=2e-3):
    n = len(x)
    f0 = objective(x)
    H = np.zeros((n, n))
    fp, fm = np.zeros(n), np.zeros(n)
    for i in range(n):
        e = np.zeros(n)
        e[i] = h
        fp[i], fm[i] = objective(x + e), objective(x - e)
        H[i, i] = (fp[i] - 2 * f0 + fm[i]) / h**2
    for i in range(n):
        for j in range(i + 1, n):
            ei, ej = np.zeros(n), np.zeros(n)
            ei[i], ej[j] = h, h
            H[i, j] = H[j, i] = (objective(x + ei + ej) - fp[i] - fp[j] + 2 * f0 - fm[i] - fm[j]
                                 + objective(x - ei - ej)) / (2 * h**2)
    return H


OBS = "observed_laplace_hessian"
# At the fit (stationary, so the observed Hessian is positive definite); at the model's declared values, which are
# not the optimum, it need not be (the typed failure rows below show what that looks like).
ld_rep, ld = explore("evaluand_obs_logdet", {"id": "logdet_obs", "kind": "metric_log_determinant", "metric": OBS},
                     CL_AXIS, GRID, at_fit=True)
me_rep, me = explore("evaluand_obs_mineig", {"id": "mineig_obs", "kind": "metric_min_eigenvalue", "metric": OBS},
                     CL_AXIS, GRID, at_fit=True)
anchor = np.array(ld_rep["anchor"]["coordinates"])
rows, ld_err, me_err, n_defined = [], 0.0, 0.0, 0
for k in (0, 2, 4, 6, 8):
    x = anchor.copy()
    x[LAB["log_CL"]] = ld[k]["axis_values"][0]
    H = fd_hessian(x)
    w = np.linalg.eigvalsh(0.5 * (H + H.T))
    # Where the independent Hessian is indefinite the log-determinant must be a typed failure, and vice versa.
    assert (w.min() <= 0) == (ld[k]["value"] is None), (k, w.min(), ld[k])
    fd_ld = float(np.sum(np.log(w))) if w.min() > 0 else None
    if fd_ld is not None:
        n_defined += 1
        ld_err = max(ld_err, abs(fd_ld - ld[k]["value"]))
    me_err = max(me_err, abs(w.min() - me[k]["value"]) / abs(w.min()))
    rows.append((k, ld[k]["axis_values"][0], ld[k]["value"], fd_ld, me[k]["value"], float(w.min())))
assert n_defined >= 1 and any(r[2] is None for r in rows), "need both a defined and an indefinite point"
assert ld_err < 5e-3, f"log-determinant vs finite-difference Hessian: {ld_err}"
assert me_err < 5e-3, f"min eigenvalue vs finite-difference Hessian: {me_err}"

# ---- expected-block-product metric, Sobol' indices of the log-determinant, typed failures --------
EXP = "expected_block_product"
exp_rep, exp = explore("evaluand_exp_logdet", {"id": "logdet_exp", "kind": "metric_log_determinant", "metric": EXP},
                       CL_AXIS, GRID, at_fit=True)
assert exp_rep["denominators"]["failed"] == 0 and all(math.isfinite(p["value"]) for p in exp)
exp_gap = max(abs(a["value"] - b["value"]) for a, b in zip(exp, ld) if b["value"] is not None)
assert exp_gap > 0.1, "expected and observed metrics should differ"
three = [{"coordinate": c, "range": {"kind": "chart_offset_from_anchor", "min": -0.3, "max": 0.3}}
         for c in ("log_CL", "log_V", "log_Ka")]
sob_rep, sob = explore("evaluand_sobol", {"id": "logdet_exp", "kind": "metric_log_determinant", "metric": EXP}, three,
                       {"kind": "saltelli_sobol", "log2_points": 7, "replicates": 1, "seed": 20261001},
                       summaries=[{"kind": "sobol_indices", "evaluand": "logdet_exp"}])
d = sob_rep["denominators"]
assert d["requested"] == d["attempted"] == len(sob) == 128 * 5 and d["successful"] + d["failed"] == d["attempted"]
s1 = sob_rep["summaries"][0]
fail_rep, fail = explore("evaluand_omega_collapse", {"id": "logdet_obs", "kind": "metric_log_determinant", "metric": OBS},
                         [{"coordinate": "omega_log_cholesky_0_0",
                           "range": {"kind": "chart_offset_from_anchor", "min": -30, "max": 30}}],
                         {"kind": "tensor_grid", "points_per_axis": 13}, at_fit=True)
nf = fail_rep["denominators"]["failed"]
assert nf > 0 and all(p["value"] is None and p["failure"] for p in fail if p["status"] == "evaluation_failed")
assert fail_rep["denominators"]["successful"] + nf == 13

# ---- rejected combinations are explicit errors ---------------------------------------------------
bad = json.loads((FIX / "evaluand_obs_logdet.request.json").read_text())
bad["nuisance_treatment"] = {"kind": "profiled"}
bad_path = TMP / "bad.request.json"
bad_path.write_bytes(json.dumps(bad).encode())
r = mantra("explore", MODEL, EVENTS, bad_path, "--fit-report", FIT, check=False)
assert r.returncode != 0 and "negative log likelihood" in r.stderr, r.stderr

style.use()
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
x = [p["axis_values"][0] for p in auc]
axs[0].plot(x, [p["value"] for p in auc], "o-", color=style.TEAL, label="explore (derived metric)")
axs[0].plot(x, [DOSE / math.exp(v) for v in x], "x", color=style.PINK, label="Dose / CL")
axs[0].set_title("AUC of simple-01 (typical)")
axs[0].legend()
axs[1].plot(x, [p["value"] for p in ld], "o-", color=style.TEAL, label="observed, explore")
axs[1].plot([r[1] for r in rows if r[3] is not None], [r[3] for r in rows if r[3] is not None], "x", color=style.PINK, ms=10, label="finite-difference Hessian")
axs[1].plot(x, [p["value"] for p in exp], "s--", color=style.ORANGE, label="expected block product")
axs[1].set_title("log det of the metric (chart coordinates)")
axs[1].legend()
axs[2].plot([p["axis_values"][0] for p in fail], [p["value"] if p["value"] is not None else np.nan for p in fail],
            "o-", color=style.TEAL)
bad_x = [p["axis_values"][0] for p in fail if p["value"] is None]
axs[2].plot(bad_x, [np.nanmin([p["value"] if p["value"] is not None else np.nan for p in fail])] * len(bad_x), "x",
            color=style.PINK, ms=10, label="evaluation failed")
axs[2].set_title("log det, collapsing omega_0_0")
axs[2].legend()
for a in axs:
    a.set_xlabel("chart coordinate")
fig.tight_layout()
fig.savefig(ASSETS / "evaluands.png", dpi=140)

fmt = lambda v, f=".5f": "undefined (not PD)" if v is None else format(v, f)
table = "\n".join(f"| {k} | {x:.3f} | {fmt(a)} | {fmt(b)} | {c:.4f} | {e:.4f} |" for k, x, a, b, c, e in rows)
fail_rows = "\n".join(f"| {p['axis_values'][0]:.2f} | {p['status']} | "
                      f"{'n/a' if p['value'] is None else format(p['value'], '.3f')} | {p['failure'] or ''} |"
                      for p in fail)
sob_s = {c["coordinate"]: c for c in s1["indices"]} if isinstance(s1.get("indices"), list) else None
(DIR / "evaluands.md").write_bytes(f"""# Non-NLL evaluands on a real model (issue #65)

Generated by `python3 validation/scripts/explore_evaluands.py .` (`just explore`); do not edit by hand.

An evaluand names what the surface is a surface *of*; every report states it, its random-effect treatment and the
chart. Besides the observed-data `LaplaceContinuous` negative log likelihood there are information functionals of a
declared metric (`metric_log_determinant`, `metric_min_eigenvalue`; the `metric` field is required: the optimizer's
`expected_block_product` or the exact `observed_laplace_hessian`, both full-dimension and in the model's chart) and a
#64 derived metric of one subject's typical realisation (`derived_metric`; `population: typical` only). They are
evaluated held-at-anchor or at a materialized point; profiling, Wilks sets, the adjoint gradient and the radial audit
are defined for the negative log likelihood and are explicit errors here (checked through the CLI).

* **Derived metrics vs closed forms** (simple-01, dose {DOSE:g} mg, 9 points over `log_CL` +-0.4): AUC equals
  `Dose / CL` (max relative error {auc_err:.1e}) and Tmax equals `ln(Ka / k) / (Ka - k)` with `k = CL / V`
  (max absolute error {tmax_err:.1e}).
* **Observed-Hessian functionals vs a finite-difference Hessian** of the population objective (11 chart
  coordinates, objective values from `mantra evaluate-population` driven from Python, its own chart-to-model map; no
  shared code with the engine's implicit-function-theorem Hessian): max |log det difference| = {ld_err:.1e} over the {n_defined} of 5 checked points where it is defined (the others are indefinite in both computations, so the log-determinant is a typed failure there and the minimum eigenvalue is negative), max
  relative min-eigenvalue difference = {me_err:.1e}.

| grid k | log CL | log det (explore) | log det (finite difference) | min eig (explore) | min eig (finite difference) |
|---|---|---|---|---|---|
{table}

* **Expected block product** (the optimizer's metric): finite on all 9 points and different from the observed one
  by up to {exp_gap:.2f} in log det where both are defined, the same kind of disagreement the
  radial audit finds (`radial.md`). A Saltelli design of 2^7 x 5 points over `log_CL`, `log_V`, `log_Ka` on its
  log-determinant has requested/attempted/successful/failed = {d['requested']}/{d['attempted']}/{d['successful']}/{d['failed']}
  and Sobol' indices computed by the same summary as for the objective.
* **Typed failures**: scanning `omega_log_cholesky_0_0` +-30 chart units, the observed-Hessian log-determinant is
  undefined where the metric is not positive definite or the objective cannot be evaluated: {nf} of 13 points are
  `evaluation_failed` rows with their reasons, none imputed.

![evaluands](assets/evaluands.png)

| omega_0_0 | status | log det | reason |
|---|---|---|---|
{fail_rows}

The log-determinant is not invariant to reparameterization: it is only comparable between points of the chart the
report states. `metric_min_eigenvalue` can be negative, which is a value, not a failure. #66 decision criteria are
not evaluands here: they are consumed by `mantra decision`, which builds on this exploration substrate (see
`docs/decision-analysis.md`).
""".encode())
shutil.rmtree(TMP)
print("evaluand evidence OK; auc", auc_err, "tmax", tmax_err, "logdet", ld_err, "mineig", me_err)
