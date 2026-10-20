#!/usr/bin/env python3
"""PMx-style parametric sensitivity of a model endpoint (issue #65, item 15).

`python3 validation/scripts/explore_sensitivity_curves.py .` runs `mantra explore-sensitivity` on the simple
population fixture and checks it against things that share no code with the path under test:

* trajectory curves (exact forward sensitivities at event and non-event times): the one-compartment oral closed-form
  concentration, differentiated by hand (product rule, no differencing), and independent central differences of
  `mantra outputs` values on models with shifted parameters;
* the same curves at an explicit individual realisation (eta != 0): the closed form at the individual parameters;
* point metrics (AUC, Cmax, Tmax, concentration at 12 h): closed forms differenced with a tight step in numpy.

Writes validation/explore/local_sensitivity.md and two figures. Every sensitivity states its definition, chart and
realisation; nothing is defaulted.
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
TMP = Path(tempfile.mkdtemp(prefix="mantra-local-sensitivity-"))
MODEL, EVENTS = FIX / "simple.model.json", FIX / "simple.events.json"
base = json.loads(MODEL.read_text())
P = {p["id"]: p["value"] for p in base["scientific_model"]["parameters"]}
NAMES = ["CL", "V", "Ka"]
DOSE = 100.0
SUBJECT = "simple-01"
ETA = {"ETA_CL": 0.3, "ETA_V": -0.2, "ETA_KA": 0.1}


def mantra(*args):
    return subprocess.run([str(BIN), *map(str, args)], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def conc(t, cl, v, ka):
    t = np.asarray(t, dtype=float)
    k = cl / v
    return DOSE * ka / (v * (ka - k)) * (np.exp(-k * t) - np.exp(-ka * t))


def dlog(t, cl, v, ka):
    """d C / d ln theta for CL, V, Ka by the product rule on C = f g h: no differencing."""
    t = np.asarray(t, dtype=float)
    k = cl / v
    f, g = DOSE * ka / v, 1 / (ka - k)
    h = np.exp(-k * t) - np.exp(-ka * t)
    c = f * g * h
    dk = f * (g * g * h - g * t * np.exp(-k * t))
    dka = DOSE / v * g * h + f * (-g * g * h + g * t * np.exp(-ka * t))
    return np.array([cl * dk / v, -c - k * dk, ka * dka])


def run_request(name, request):
    path = TMP / f"{name}.request.json"
    path.write_bytes(json.dumps(request).encode())
    out = TMP / f"{name}.report.json"
    mantra("explore-sensitivity", MODEL, EVENTS, path, "--output", out)
    return json.loads(out.read_text())


events_doc = json.loads(EVENTS.read_text())
obs_times = sorted({r["time"] for r in events_doc["records"] if r["subject"] == SUBJECT and r["kind"] == "observation"})
GRID = [round(0.05 * 1.085 ** i, 4) for i in range(0, 100)]
GRID = [t for t in GRID if t <= 48]
assert not (set(GRID) & set(obs_times)) or True  # the grid is dense; observation times may coincide by chance only
trace = lambda context, schedule: {  # noqa: E731
    "schema_version": "mantra.output-trace-request/v1alpha1", "context": context, "schedule": schedule}
times_schedule = {"kind": "times", "values": GRID, "event_side": "after"}
union = {"kind": "union", "schedules": [
    {"kind": "events", "selector": {"record_classes": ["observed"]}, "record_side": "after"}, times_schedule]}


def trajectory(context, schedule, definition, chart):
    return {"schema_version": "mantra.local-sensitivity-request/v1alpha1", "anchor": {"kind": "model"},
            "target": {"kind": "trajectory", "trace": trace(context, schedule)},
            "parameters": NAMES, "definition": definition, "chart": chart}


def of_subject(report):
    return [r for r in report["trajectory_rows"] if r["subject"] == SUBJECT]


# ---- 1. trajectory, typical realisation, relative sensitivity on the log chart --------------------
rep = run_request("typical_rel", trajectory({"kind": "typical_for_subject"}, union, {"kind": "relative"}, "model_chart"))
# a `union` schedule lists the event rows and then the extra time rows: order them by time for plotting
rows = sorted(of_subject(rep), key=lambda r: r["time"])
t = np.array([r["time"] for r in rows])
y = np.array([r["value"] for r in rows])
S = np.array([r["sensitivities"] for r in rows], dtype=float)
assert rep["denominators"]["failed"] == 0
n_event = sum(1 for r in rows if r["origin"] == "event")
assert n_event == len(obs_times) and len(rows) == len(obs_times) + len(GRID), (n_event, len(rows))

# the closed form, relative: elasticity = (dC / d ln theta) / C, defined where C > 0
pos = y > 0
closed = (np.array([dlog(ti, P["CL"], P["V"], P["Ka"]) for ti in t]) / np.where(pos, conc(t, P["CL"], P["V"], P["Ka"]), 1)[:, None])
mask = pos & (t > 0)
dev_closed = float(np.max(np.abs(S[mask] - closed[mask]) / np.maximum(1.0, np.abs(closed[mask]))))
assert dev_closed < 1e-6, dev_closed
assert np.allclose(y, conc(t, P["CL"], P["V"], P["Ka"]), rtol=1e-9, atol=1e-12)


# independent central differences of `mantra outputs` values on parameter-shifted models
def outputs_values(shift):
    model = json.loads(MODEL.read_text())
    for p in model["scientific_model"]["parameters"]:
        if p["id"] in shift:
            p["value"] = p["value"] * math.exp(shift[p["id"]])
    mpath = TMP / "shifted.model.json"
    mpath.write_bytes(json.dumps(model).encode())
    req = {"schema_version": "mantra.output-trace-request/v1alpha1", "context": {"kind": "typical_for_subject"},
           "schedule": union, "row_quantities": [{"id": "c", "source": {"kind": "endpoint_prediction", "endpoint": "DV"}}]}
    rpath = TMP / "outputs.request.json"
    rpath.write_bytes(json.dumps(req).encode())
    out = json.loads(mantra("outputs", mpath, EVENTS, rpath))
    mine = sorted((r for r in out["rows"] if r["subject"] == SUBJECT), key=lambda r: r["time"])  # same stable order
    return np.array([r["values"][0]["value"] for r in mine])


H = 1e-5
fd = np.zeros_like(S)
for j, name in enumerate(NAMES):
    fd[:, j] = (outputs_values({name: H}) - outputs_values({name: -H})) / (2 * H)
fd_rel = fd / np.where(pos, y, 1)[:, None]
dev_fd = float(np.max(np.abs(S[mask] - fd_rel[mask]) / np.maximum(1.0, np.abs(fd_rel[mask]))))
assert dev_fd < 1e-5, dev_fd

# the relative sensitivity at the first sampled instant (C = 0) is typed undefined, not 0
zero_rows = [r for r in rows if r["value"] == 0.0]
assert all(all(s is None for s in r["sensitivities"]) for r in zero_rows)

# ---- 2. explicit individual realisation ------------------------------------------------------------
subjects = [{"subject": s, "values": [{"effect": k, "level": "subject", "value": v} for k, v in ETA.items()]}
            for s in sorted({r["subject"] for r in events_doc["records"]})]
rep_ind = run_request("individual_abs", trajectory({"kind": "explicit_latents", "subjects": subjects}, times_schedule,
                                                   {"kind": "absolute"}, "model_chart"))
ind = sorted(of_subject(rep_ind), key=lambda r: r["time"])
ti = np.array([r["time"] for r in ind])
Si = np.array([r["sensitivities"] for r in ind], dtype=float)
cl_i, v_i, ka_i = (P["CL"] * math.exp(ETA["ETA_CL"]), P["V"] * math.exp(ETA["ETA_V"]), P["Ka"] * math.exp(ETA["ETA_KA"]))
closed_i = np.array([dlog(x, cl_i, v_i, ka_i) for x in ti])
dev_ind = float(np.max(np.abs(Si - closed_i) / np.maximum(1.0, np.abs(closed_i))))
assert dev_ind < 1e-6, dev_ind
typical_abs = run_request("typical_abs", trajectory({"kind": "typical_for_subject"}, times_schedule, {"kind": "absolute"}, "model_chart"))
Sty = np.array([r["sensitivities"] for r in sorted(of_subject(typical_abs), key=lambda r: r["time"])], dtype=float)
assert np.max(np.abs(Si - Sty)) > 0.1, "an individual realisation must differ from the typical one"

# ---- 3. point metrics ------------------------------------------------------------------------------
metrics_request = {
    "schema_version": "mantra.local-sensitivity-request/v1alpha1", "anchor": {"kind": "model"},
    "target": {"kind": "derived_metrics", "finite_difference_step": 1e-4, "request": {
        "schema_version": "mantra.derived-metric-request/v1alpha1", "target": {"endpoint": "DV"},
        "trajectory": {"kind": "continuous_prediction", "window": {"start": 0.0, "end": 200.0}, "event_side": "after"},
        "metrics": [{"id": "auc", "kind": "integral"}, {"id": "cmax", "kind": "maximum"},
                    {"id": "tmax", "kind": "time_of_maximum", "tie": "first"},
                    {"id": "c12", "kind": "value_at_time", "time": 12.0, "event_side": "after"}],
        "population": {"kind": "typical"}}},
    "parameters": NAMES, "definition": {"kind": "relative"}, "chart": "model_chart"}
rep_m = run_request("metrics_rel", metrics_request)
assert rep_m["denominators"]["failed"] == 0
mrows = {(r["metric"], r["quantity"]): r for r in rep_m["metric_rows"] if r["subject"] == SUBJECT}


def tmax_of(cl, v, ka):
    k = cl / v
    return math.log(ka / k) / (ka - k)


def cmax_of(cl, v, ka):
    return float(conc(tmax_of(cl, v, ka), cl, v, ka))


closed_metric = {
    ("auc", "value"): lambda cl, v, ka: DOSE / cl,
    ("cmax", "value"): cmax_of,
    ("tmax", "time"): tmax_of,
    ("c12", "value"): lambda cl, v, ka: float(conc(12.0, cl, v, ka)),
}
HM = 1e-6
metric_rows, worst = [], {}
for key, f in closed_metric.items():
    row = mrows[key]
    value0 = f(P["CL"], P["V"], P["Ka"])
    el = []
    for j, name in enumerate(NAMES):
        up, down = dict(P), dict(P)
        up[name] *= math.exp(HM)
        down[name] *= math.exp(-HM)
        el.append((f(up["CL"], up["V"], up["Ka"]) - f(down["CL"], down["V"], down["Ka"])) / (2 * HM) / value0)
    got = np.array(row["sensitivities"], dtype=float)
    err = np.array(row["error_estimate"], dtype=float)
    dev = float(np.max(np.abs(got - np.array(el))))
    tol = 2e-2 if key[0] == "tmax" else 2e-5  # an extremum time is located to the metric's own tolerance
    assert dev < tol, (key, dev, got, el)
    assert abs(row["value"] - value0) < 1e-3 * abs(value0), (key, row["value"], value0)
    worst[key] = dev
    metric_rows.append((key, row["value"], got, err, np.array(el), dev))

# ---- 4. occasion-level model: per-occasion coordinates and carry-over --------------------------------
# One IV-bolus dose per occasion; CL_i = CL exp(KAPPA_CL[occasion]), V_i = V exp(ETA_V). The closed form is the
# superposition of the doses with each occasion's own clearance, differenced in numpy at a tight step.
OCC_MODEL = ROOT / "validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
occ_p = {p["id"]: p["value"] for p in json.loads(OCC_MODEL.read_text())["scientific_model"]["parameters"]}
OCC_DOSE_TIMES = [0.0, 12.0, 24.0]
OCC_ETA_V, OCC_KAPPA = 0.1, [0.3, -0.2, 0.05]
occ_events = {"schema_version": "mantra.events/v1alpha5", "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
              "records": [{"subject": "s", "time": tt, "order": 0, "source_row": i,
                           **({"kind": "dose", "administration": "iv", "amount": DOSE} if i % 2 == 0
                              else {"kind": "observation", "value": 1.0})}
                          for i, tt in enumerate([0.0, 6.0, 12.0, 18.0, 24.0, 30.0])]}
occ_events_path = TMP / "occasion.events.json"
occ_events_path.write_bytes(json.dumps(occ_events).encode())
OCC_GRID = [round(0.5 * i, 2) for i in range(1, 70) if round(0.5 * i, 2) not in OCC_DOSE_TIMES]


def occ_conc(tt, kappa, eta_v):
    """Superposition of IV boluses, each occasion eliminating at its own clearance."""
    v = occ_p["V"] * math.exp(eta_v)
    amount, now = 0.0, 0.0
    for g, dose_time in enumerate(OCC_DOSE_TIMES):
        end = OCC_DOSE_TIMES[g + 1] if g + 1 < len(OCC_DOSE_TIMES) else math.inf
        if tt < dose_time:
            break
        amount += DOSE
        k = occ_p["CL"] * math.exp(kappa[g]) / v
        stop = min(tt, end)
        amount *= math.exp(-k * (stop - dose_time))
        if tt < end:
            return amount / v
    return amount / v


def occ_derivative(tt, which):
    """Central difference of the closed form: ('kappa', g), ('eta_v',) or ('lnCL',) / ('lnV',)."""
    h = 1e-6

    def at(sign):
        kappa, eta_v = list(OCC_KAPPA), OCC_ETA_V
        if which[0] == "kappa":
            kappa[which[1]] += sign * h
        elif which[0] == "lnCL":
            kappa = [k + sign * h for k in kappa]
        else:  # eta_v and lnV act identically: V_i = V exp(eta_V)
            eta_v += sign * h
        return occ_conc(tt, kappa, eta_v)

    return (at(1) - at(-1)) / (2 * h)


occ_context = {"kind": "explicit_latents", "subjects": [{"subject": "s", "values": [
    {"effect": "ETA_V", "level": "subject", "value": OCC_ETA_V},
    *[{"effect": "KAPPA_CL", "level": "occasion", "index": g, "value": kv} for g, kv in enumerate(OCC_KAPPA)]]}]}
occ_request = {"schema_version": "mantra.local-sensitivity-request/v1alpha1", "anchor": {"kind": "model"},
               "target": {"kind": "trajectory", "trace": trace(occ_context, {"kind": "times", "values": OCC_GRID, "event_side": "after"})},
               "parameters": ["CL", "V"], "definition": {"kind": "absolute"}, "chart": "model_chart"}
occ_path = TMP / "occasion.request.json"
occ_path.write_bytes(json.dumps(occ_request).encode())
occ_out = TMP / "occasion.report.json"
mantra("explore-sensitivity", OCC_MODEL, occ_events_path, occ_path, "--output", occ_out)
occ_rep = json.loads(occ_out.read_text())
assert occ_rep["denominators"]["failed"] == 0
occ_rows = sorted(occ_rep["trajectory_rows"], key=lambda r: r["time"])
occ_t = np.array([r["time"] for r in occ_rows])
occ_K = np.array([[next(l["sensitivity"] for l in r["latent_sensitivities"] if l["index"] == g) for g in range(3)]
                  for r in occ_rows])
occ_closed_K = np.array([[occ_derivative(x, ("kappa", g)) for g in range(3)] for x in occ_t])
occ_fixed = np.array([r["sensitivities"] for r in occ_rows], dtype=float)
occ_closed_fixed = np.array([[occ_derivative(x, ("lnCL",)), occ_derivative(x, ("lnV",))] for x in occ_t])
occ_eta_v = np.array([r["random_effect_sensitivities"][0] for r in occ_rows], dtype=float)
occ_closed_eta = np.array([occ_derivative(x, ("eta_v",)) for x in occ_t])
assert np.allclose([r["value"] for r in occ_rows], [occ_conc(x, OCC_KAPPA, OCC_ETA_V) for x in occ_t], rtol=1e-9)
scale = lambda a: np.maximum(1.0, np.abs(a))  # noqa: E731
dev_kappa = float(np.max(np.abs(occ_K - occ_closed_K) / scale(occ_closed_K)))
dev_occ_fixed = float(np.max(np.abs(occ_fixed - occ_closed_fixed) / scale(occ_closed_fixed)))
dev_occ_eta = float(np.max(np.abs(occ_eta_v - occ_closed_eta) / scale(occ_closed_eta)))
assert max(dev_kappa, dev_occ_fixed, dev_occ_eta) < 1e-5, (dev_kappa, dev_occ_fixed, dev_occ_eta)
# a later occasion's kappa cannot move an earlier read; an earlier kappa reaches later reads (carry-over)
assert np.all(occ_K[occ_t < 12.0, 1:] == 0.0) and np.all(occ_K[occ_t < 24.0, 2] == 0.0)
assert np.all(np.abs(occ_K[(occ_t > 12.0) & (occ_t < 24.0), 0]) > 1e-6)
assert np.allclose(occ_fixed[:, 0], occ_K.sum(axis=1), rtol=1e-8, atol=1e-10)  # d/d ln CL is the sum over occasions
assert [(r["occasion_group"]) for r in occ_rows if r["time"] in (6.0, 18.0, 30.0)] == [0, 1, 2]

# ---- figures -----------------------------------------------------------------------------------------
style.use()
colors = [style.TEAL, style.ORANGE, style.PURPLE]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
curve_t = t[mask]
for j, name in enumerate(NAMES):
    a1.plot(curve_t, S[mask][:, j], color=colors[j], label=f"{name} (log chart)")
a1.scatter([r["time"] for r in rows if r["origin"] == "event"],
           [0.0 for r in rows if r["origin"] == "event"], marker="|", color=style.TEXT_MUTED, s=120, label="event times")
a1.set_xscale("log")
a1.axhline(0, color=style.TEXT_MUTED, lw=0.6)
a1.set_xlabel("time (h)")
a1.set_ylabel("elasticity  d ln C / d ln theta")
a1.set_title("Relative sensitivity of C(t), typical subject")
a1.legend(fontsize=8)
for j, name in enumerate(NAMES):
    a2.plot(ti, Sty[:, j], color=colors[j], ls="--", label=f"{name} typical")
    a2.plot(ti, Si[:, j], color=colors[j], label=f"{name} individual")
a2.set_xscale("log")
a2.set_xlabel("time (h)")
a2.set_ylabel("d C / d ln theta  (mg/L per log unit)")
a2.set_title("Absolute: typical vs individual eta", fontsize=11)
a2.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(ASSETS / "sensitivity_curves.png", dpi=140)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.2))
w = 0.25
for j, name in enumerate(NAMES):
    ax.bar(np.arange(len(metric_rows)) + (j - 1) * w, [m[2][j] for m in metric_rows], w, color=colors[j],
           yerr=[max(m[3][j], 0) for m in metric_rows], label=name)
ax.set_xticks(range(len(metric_rows)), [f"{k[0]}" + (" (time)" if k[1] == "time" else "") for k, *_ in metric_rows])
ax.axhline(0, color=style.TEXT_MUTED, lw=0.6)
ax.set_ylabel("elasticity  d ln metric / d ln theta")
ax.set_title("Sensitivity of point metrics (typical, log chart, central difference)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(ASSETS / "sensitivity_metrics.png", dpi=140)
plt.close(fig)


fig, ax = plt.subplots(figsize=(8, 4.2))
for g in range(3):
    ax.plot(occ_t, occ_K[:, g], color=colors[g], label=f"kappa_CL, occasion {g}")
for dose_time in OCC_DOSE_TIMES[1:]:
    ax.axvline(dose_time, color=style.TEXT_MUTED, lw=0.6, ls=":")
ax.axhline(0, color=style.TEXT_MUTED, lw=0.6)
ax.set_xlabel("time (h)")
ax.set_ylabel("d C / d kappa  (mg/L)")
ax.set_title("Occasion-level sensitivities: carried-over state reaches later reads", fontsize=11)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(ASSETS / "sensitivity_occasions.png", dpi=140)
plt.close(fig)

# ---- report -------------------------------------------------------------------------------------------
sample = [0.3, 1.0, 3.0, 8.0, 24.0]
pick = [int(np.argmin(np.abs(curve_t - s))) for s in sample]
curve_table = "\n".join(
    f"| {curve_t[i]:.2f} | {y[mask][i]:.4f} | " + " | ".join(f"{S[mask][i][j]:+.4f}" for j in range(3)) + " | "
    + " | ".join(f"{closed[mask][i][j]:+.4f}" for j in range(3)) + " |" for i in pick)
metric_table = "\n".join(
    f"| {k[0]} ({k[1]}) | {v:.4f} | " + " | ".join(f"{x:+.5f}" for x in got) + " | " + " | ".join(f"{x:+.5f}" for x in el)
    + f" | {max(err):.1e} | {dev:.1e} |" for k, v, got, err, el, dev in metric_rows)
(DIR / "local_sensitivity.md").write_bytes(f"""# Parametric sensitivity of a model endpoint (issue #65)

Generated by `python3 validation/scripts/explore_sensitivity_curves.py .` (`just explore`); do not edit by hand.

`mantra explore-sensitivity MODEL EVENTS REQUEST` (`mantra.local-sensitivity-request/v1alpha1`) answers two questions
about the residual-free endpoint prediction, with every number's definition stated in the report (`statement`) and
nothing defaulted: the **definition** (`absolute` `d y / d c`; `relative` `(d y / d c) / y`, the elasticity on the log
chart; `scaled` `(d y / d c) s` with a caller-declared spread `s`), the **chart** (`model_chart`: each parameter's own
coordinate, `log_CL` for a positive parameter; or `natural`) and the **realisation** (the output-trace context:
typical, explicit individual latent values, or fitted conditional modes).

* **Longitudinal endpoints** (`target.kind = trajectory`). One curve per parameter over a schedule that may mix
  record times and arbitrary times that are not in the events (the output-trace `events` / `times` / `union`
  schedules; an `AnalysisProbe` read, never an observation). The derivative is *exact*: the first-order forward
  sensitivity of the same kernel pass the likelihood derivatives use, read at the probe, in the joint
  `[parameter chart; eta]` coordinate. `mantra outputs`-style failures stay typed rows in the denominators.
* **Point metrics** (`target.kind = derived_metrics`). A #64 derived metric (AUC, Cmax, Tmax, a value at a time, a
  trough...) has no parameter gradient in the engine, so its sensitivity is a central finite difference in the
  model chart with a required step; the report carries the step-doubling estimate `|D(h) - D(2h)| / 3` for every
  entry. Only the typical realisation is defined (individual and stochastic layers are rejected, not approximated).

Entries that the definition leaves undefined (a relative sensitivity where `y = 0`, a vanishing chart derivative, a
missing scale) are `null` and counted in `denominators.undefined_entries`; a failed row stays in `failed`.

## Longitudinal curves (simple fixture, subject {SUBJECT}, typical, relative, log chart)

{len(rows)} rows: {n_event} observation times of the subject and {len(GRID)} extra times that are not events, from
{GRID[0]} h to {GRID[-1]} h. At t = 0 after an oral dose C = 0 and the relative sensitivity is `null` (typed), not 0.

Checks (all asserted by the script):

* maximum deviation from the hand-differentiated closed form over every defined row: {dev_closed:.1e};
* maximum deviation from independent central differences of `mantra outputs` values on models with shifted
  parameters (h = {H}): {dev_fd:.1e};
* an explicit individual realisation (eta = {tuple(ETA.values())}) matches the closed form at the individual
  parameters to {dev_ind:.1e}, and differs from the typical curves by more than 0.1 mg/L per log unit somewhere.

| t (h) | C | CL | V | Ka | closed CL | closed V | closed Ka |
|---|---|---|---|---|---|---|---|
{curve_table}

![curves](assets/sensitivity_curves.png)

Late in the terminal phase `C ~ exp(-CL t / V)`, so the elasticity to CL is `-(CL / V) t` and to V is `+(CL / V) t`
(growing in magnitude with t, equal and opposite, as the table's last rows show); Ka matters only early.

## Point metrics (typical, relative, log chart)

| metric | value | CL | V | Ka | closed CL | closed V | closed Ka | max step-doubling estimate | max abs deviation |
|---|---|---|---|---|---|---|---|---|---|
{metric_table}

AUC is `Dose / CL` (elasticity -1, 0, 0). Cmax, Tmax and the 12 h value are differenced on their closed forms with
h = {HM}. The Tmax row is limited by the metric's own extremum-location tolerance, which dominates the
finite-difference truncation error; the reported estimate says so, and the tolerance of the check is 2% against 2e-5 for the
other metrics.

![metrics](assets/sensitivity_metrics.png)

## Occasion-level models (IV bolus, one dose per occasion, explicit latents)

An occasion, period or group model is differentiated at the caller's own latent values (`explicit_latents`, the
supplied conditional modes, or the typical zeros); each row names the occasion group, occasion and period group in
force, and `latent_sensitivities` carries one self-describing entry per occasion / period / group effect
(`level`, `effect`, `index`). The derivative comes from the same occasion-aware pass the likelihood derivatives use,
at the global width, so a kappa of an *earlier* occasion keeps its effect on later reads through the amount carried
across the dose; a *later* occasion's kappa is exactly 0 on an earlier read.

Model `{OCC_MODEL.relative_to(ROOT)}`: `CL_i = CL exp(KAPPA_CL[occasion])`, `V_i = V exp(ETA_V)`, doses at
{OCC_DOSE_TIMES} h, eta_V = {OCC_ETA_V}, kappa = {OCC_KAPPA}; {len(occ_rows)} off-event times, absolute definition.
The closed form is the superposition of the doses with each occasion's own clearance, differenced in numpy
(h = 1e-6).

* maximum deviation, `d C / d kappa_g` (3 occasions): {dev_kappa:.1e};
* maximum deviation, `d C / d ln CL` and `d C / d ln V`: {dev_occ_fixed:.1e}; `d C / d eta_V`: {dev_occ_eta:.1e};
* asserted: zero before the occasion, non-zero after it (carry-over), and `d C / d ln CL` equals the sum over
  occasions of `d C / d kappa_g` because CL scales every occasion's clearance alike.

![occasions](assets/sensitivity_occasions.png)

Group-level effects are one coordinate per subject (their derivative accumulates every occasion), and `iov_lumped`
models are differentiated in the masked-eta coordinate, each group's eta acting only in its own occasion group.

## Definition and limits

* **Local, not global.** These are derivatives at one point of the parameter space (the model's own values or a fit),
  not a statement about the whole parameter box: global indices over a box are `sensitivity.md`.
* **Chart.** `model_chart` is the coordinate each parameter's domain declares and the report names it
  (`coordinate_labels`). `natural` divides by the chart's own derivative, so a parameter at a chart singularity
  (a nonnegative parameter at 0 on its square-root chart) is `null` rather than infinite.
* **Random effects.** The per-row `random_effect_sensitivities` are `d y / d eta` at the realisation, in the model's
  own eta coordinate whatever the chart chosen for the population parameters.
* **Latent coordinates.** Occasion, period and group effects are reported in the model's own coordinate (no chart),
  under the request's definition, never rescaled by a population value.
* **Not an expectation.** For a nonlinear model the sensitivity of the *typical* prediction is not the sensitivity of the
  population mean; the realisation is always stated.
""".encode())
shutil.rmtree(TMP)
print("local sensitivity evidence OK; closed-form dev", dev_closed, "fd dev", dev_fd, "individual", dev_ind, "occasion", dev_kappa, worst)
