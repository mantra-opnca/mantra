#!/usr/bin/env python3
"""Render the time-to-event evidence figures and README tables (issue #82, stage 4).

Reads validation/tte/reports/evidence.json (written by the `tte_evidence` example) and regenerates,
in validation/tte/:

  assets/tte-hazards.{png,svg}    hazard h(t) = f/S from the production expressions vs the closed form
  assets/tte-survival.{png,svg}   model S(t) vs the Kaplan-Meier estimate of simulated right-censored
                                  data, with the DKW band and an inverted-direction negative control
  assets/tte-recovery.{png,svg}   parameter-recovery forest plot
  README.md between the `evidence:start` / `evidence:end` markers: the accuracy and recovery tables.

The Kaplan-Meier curve is recomputed here from the raw (time, event) data by a separate
implementation and must agree with the Rust one on the grid. Fails if the evidence violates a
tolerance, so a stale or regressed report cannot render green.
"""
import json
import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import dashboard_style as ds

ds.use()

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
DIR = ROOT / "validation/tte"
ASSETS = DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
evidence = json.loads((DIR / "reports/evidence.json").read_text())
families = evidence["families"]

TOL = {"hazard": 1e-9, "survival": 1e-10, "interval": 1e-8, "recovery": 0.25, "z": 4.0, "km_cross": 1e-6}


def kaplan_meier(time, event, grid):
    """Product-limit estimate on `grid`, from the raw data, by a separate implementation."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    event_times = np.unique(time[event])
    surv = 1.0
    steps_t, steps_s = [], []
    for t in event_times:
        at_risk = np.count_nonzero(time >= t)
        deaths = np.count_nonzero((time == t) & event)
        surv *= 1.0 - deaths / at_risk
        steps_t.append(t)
        steps_s.append(surv)
    steps_t = np.array(steps_t)
    steps_s = np.array(steps_s)
    idx = np.searchsorted(steps_t, np.asarray(grid), side="right") - 1
    return np.where(idx >= 0, steps_s[np.maximum(idx, 0)], 1.0)


problems = []
for f in families:
    name = f["family"]
    grid = np.array(f["hazard"]["t"])
    py_km = kaplan_meier(f["km"]["time"], f["km"]["event"], grid)
    f["km"]["python"] = py_km.tolist()
    cross = float(np.max(np.abs(py_km - np.array(f["km"]["rust"]))))
    f["km"]["cross_check"] = cross
    if cross > TOL["km_cross"]:
        problems.append(f"{name}: Rust and Python Kaplan-Meier differ by {cross:.2e}")
    if f["hazard"]["max_relative_error"] > TOL["hazard"]:
        problems.append(f"{name}: hazard error {f['hazard']['max_relative_error']:.2e}")
    if f["survival"]["max_abs_error_vs_oracle"] > TOL["survival"]:
        problems.append(f"{name}: survival error {f['survival']['max_abs_error_vs_oracle']:.2e}")
    if f["interval"]["max_abs_error"] > TOL["interval"]:
        problems.append(f"{name}: interval error {f['interval']['max_abs_error']:.2e}")
    if f["observed_shape"] != f["expected_shape"]:
        problems.append(f"{name}: hazard shape {f['observed_shape']} != {f['expected_shape']}")
    if f["km"]["gap"] >= f["km"]["dkw_bound"]:
        problems.append(f"{name}: KM gap {f['km']['gap']:.4f} >= DKW bound {f['km']['dkw_bound']:.4f}")
    if f["km"]["inverted_gap"] <= 2 * f["km"]["dkw_bound"]:
        problems.append(f"{name}: inverted-direction control not detected ({f['km']['inverted_gap']:.4f})")
    if abs(f["censoring"]["z"]) >= TOL["z"]:
        problems.append(f"{name}: censored fraction z = {f['censoring']['z']:.2f}")
    for r in f["recovery"]:
        if abs(r["median"] - r["truth"]) / r["truth"] >= TOL["recovery"]:
            problems.append(f"{name} {r['parameter']}: median {r['median']:.3f} vs truth {r['truth']}")
if problems:
    sys.exit("time-to-event evidence violates its tolerances:\n  " + "\n  ".join(problems))


def save(fig, stem):
    for ext in ("png", "svg"):
        fig.savefig(ASSETS / f"{stem}.{ext}", dpi=130 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def param_text(f):
    return ", ".join(f"{p['name']} = {p['value']:g}" for p in f["parameters"])


# ---- figure 1: hazards ----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
for ax, f in zip(axes.flat, families):
    t = np.array(f["hazard"]["t"])
    ax.plot(t, f["hazard"]["closed_form"], color=ds.ORANGE, lw=4, alpha=0.55, label="closed form")
    ax.plot(t, f["hazard"]["production"], color=ds.TEAL, lw=1.6, label="production f/S")
    ax.set_title(f"{f['family']}: {f['observed_shape']}\n{param_text(f)}", fontsize=9)
    ax.set_xlabel("time", fontsize=8)
    ax.set_ylabel("hazard h(t)", fontsize=8)
    ax.grid(True)
axes.flat[0].legend(fontsize=8, loc="best")
fig.suptitle("Hazard recovered from the production expressions (f/S) against the closed form", y=1.0)
fig.tight_layout()
save(fig, "tte-hazards")

# ---- figure 2: survival vs Kaplan-Meier ---------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
for ax, f in zip(axes.flat, families):
    t = np.array(f["hazard"]["t"])
    model = np.array(f["survival"]["production"])
    bound = f["km"]["dkw_bound"]
    ax.fill_between(t, np.clip(model - bound, 0, 1), np.clip(model + bound, 0, 1), color=ds.TEAL, alpha=0.16,
                    label=f"DKW band (n = {f['km']['subjects']})")
    ax.plot(t, model, color=ds.TEAL, lw=1.6, label="model S(t)")
    ax.step(t, f["km"]["python"], where="post", color=ds.ORANGE, lw=1.4, label="Kaplan-Meier (simulated)")
    ax.step(t, f["km"]["inverted"], where="post", color=ds.PINK, lw=1.2, ls="--", label="inverted direction (control)")
    ax.axvline(f["censor"], color=ds.TEXT_MUTED, lw=0.8, ls=":")
    ax.set_title(f"{f['family']}: KM gap {f['km']['gap']:.3f} (bound {bound:.3f})", fontsize=10)
    ax.set_xlabel("time", fontsize=8)
    ax.set_ylabel("survival S(t)", fontsize=8)
    ax.set_ylim(0, 1.02)
    ax.grid(True)
axes.flat[0].legend(fontsize=7, loc="lower left")
fig.suptitle("Survival from the production expressions against Kaplan-Meier of production-simulated, "
             "right-censored data", y=1.0)
fig.tight_layout()
save(fig, "tte-survival")

# ---- figure 3: recovery forest -------------------------------------------------------------------------
rows = [(f, r) for f in families for r in f["recovery"]]
fig, ax = plt.subplots(figsize=(8.5, 0.7 * len(rows) + 1.4))
for i, (f, r) in enumerate(rows):
    y = len(rows) - 1 - i
    rel = [e / r["truth"] for e in r["estimates"]]
    ax.plot(rel, [y] * len(rel), "o", ms=4, color=ds.BLUE, alpha=0.7)
    ax.plot([r["median"] / r["truth"]], [y], "D", color=ds.TEAL, ms=8, label="median" if i == 0 else None)
    ax.plot([r["start"] / r["truth"]], [y], "x", color=ds.ORANGE, ms=8, mew=2,
            label="perturbed start" if i == 0 else None)
ax.axvline(1.0, color=ds.TEXT_LIGHT, lw=1, ls="--", label="truth")
ax.axvspan(0.75, 1.25, color=ds.GRID_COLOR, zorder=0)
ax.set_yticks(range(len(rows)), [f"{f['family']}: {r['parameter']}" for f, r in reversed(rows)], fontsize=8)
ax.set_xlabel(f"estimate / truth over {rows[0][0]['fits']} simulated datasets (shaded: +-25%)")
ax.legend(fontsize=8, loc="upper right")
ax.set_title("Right-censored parameter recovery through the production optimizer", fontsize=10)
save(fig, "tte-recovery")

# ---- README evidence block -------------------------------------------------------------------------------


def sci(v):
    return "0" if v == 0 else f"{v:.1e}"


lines = ["### Families and hazard shapes", "",
         "Each row is a survival family driven by the structural prediction `dose / V` (evaluated at `t = 0` "
         "after an IV bolus, so it is a constant per dataset). *Shape* is the hazard's behaviour as read "
         "off the production expressions, and must equal the expected shape.", "",
         "| family | true parameters | prediction drives | expected shape | observed shape | administrative censor time |",
         "|---|---|---|---|---|--:|"]
for f in families:
    lines.append(f"| `{f['family']}` | {param_text(f)} | `{f['pred_param']}` | {f['expected_shape']} | "
                 f"{f['observed_shape']} | {f['censor']:g} |")
lines += ["", "### Accuracy and Kaplan-Meier agreement", "",
          "*Hazard* is the largest relative error of `f/S` from the production observed and right-censored "
          "expressions against the closed-form hazard; *S(t)* the largest absolute error of the production "
          "survival against the independent oracle; *interval* the error of `-ln P(l < T < u)` against "
          f"`ln(S(l) - S(u))`. *KM gap* is the largest distance between the Kaplan-Meier estimate of "
          f"{evidence['km_subjects']:,} event times drawn by the production simulator (seed {evidence['km_seed']}) "
          f"and the model survival; a correct simulator stays below the DKW bound at confidence "
          f"`1 - {evidence['dkw_alpha']:g}`. *Inverted* re-analyses the same draws with the censoring "
          "direction inverted (the former left-only rule applied to a right limit) and must exceed twice the "
          "bound, showing the metric can see the bug. *Censored* compares the censored fraction with `S(c)` "
          "(binomial z-score, |z| < 4). The Kaplan-Meier curve is recomputed from the raw data by a separate "
          "implementation in the plot script and agrees with the Rust curve to the last column.", "",
          "| family | hazard | S(t) | interval | KM gap | DKW bound | inverted | censored (observed / S(c)) | z | KM Rust vs Python |",
          "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
for f in families:
    c = f["censoring"]
    lines.append(
        f"| `{f['family']}` | {sci(f['hazard']['max_relative_error'])} | {sci(f['survival']['max_abs_error_vs_oracle'])} | "
        f"{sci(f['interval']['max_abs_error'])} | {f['km']['gap']:.4f} | {f['km']['dkw_bound']:.4f} | "
        f"{f['km']['inverted_gap']:.3f} | {c['fraction']:.3f} / {c['expected']:.3f} | {c['z']:+.2f} | "
        f"{sci(f['km']['cross_check'])} |")
lines += ["", "### Parameter recovery through the production optimizer", "",
          f"Each row simulates {rows[0][0]['fits']} independent right-censored datasets "
          f"({rows[0][0]['fit_subjects']} subjects each) from the exact family sampler at the true "
          "parameters, then refits from a perturbed start with `Lbfgs` (the structural prediction starts 1.5x "
          "off, the shape parameter about 2x off). *Converged* counts fits meeting the strict `1e-5` gradient "
          f"certificate; every fit ended below a gradient norm of "
          f"`{max(f['max_final_gradient_norm'] for f in families):.0e}`.", "",
          "| family | parameter | truth | start | median estimate | IQR | converged |",
          "|---|---|--:|--:|--:|---|:-:|"]
for f in families:
    for r in f["recovery"]:
        lines.append(
            f"| `{f['family']}` | `{r['parameter']}` | {r['truth']:g} | {r['start']:.3g} | "
            f"{r['median']:.3g} ({100 * (r['median'] / r['truth'] - 1):+.1f}%) | {r['q25']:.3g} to {r['q75']:.3g} | "
            f"{f['converged']}/{f['fits']} |")
lines += ["", "### Optimizer choice: `Lbfgs` here, not the default `Rtr`", "",
          "The recovery fits above use `Lbfgs`. The default `Rtr` was run on the *same* datasets and starts "
          "(nine each), and it does not converge for every family. *converged* counts fits meeting the strict "
          "`1e-5` gradient certificate, *worst gradient* is the largest final gradient norm, and *median "
          "prediction-bound estimate* is compared with the truth and the perturbed start (an optimizer that "
          "never moved sits at the start).", "",
          "| family | truth | start | `Lbfgs` converged | `Lbfgs` median | `Lbfgs` worst gradient | `Rtr` converged | `Rtr` median | `Rtr` worst gradient |",
          "|---|--:|--:|:-:|--:|--:|:-:|--:|--:|"]
for f in families:
    c = f["optimizer_comparison"]
    r0 = f["recovery"][0]
    lines.append(
        f"| `{f['family']}` | {r0['truth']:g} | {r0['start']:.3g} | {c['lbfgs']['converged']}/{f['fits']} | "
        f"{c['lbfgs']['median_pred']:.3g} | {sci(c['lbfgs']['worst_gradient_norm'])} | {c['rtr']['converged']}/{f['fits']} | "
        f"{c['rtr']['median_pred']:.3g} | {sci(c['rtr']['worst_gradient_norm'])} |")
stalled = [f["family"] for f in families if f["optimizer_comparison"]["rtr"]["converged"] < f["fits"]]
lines += ["", "Families where `Rtr` did not converge: "
          + (", ".join(f"`{n}`" for n in stalled) if stalled else "none")
          + ". The traces inspected for them show gradient norms of `1e5` to `1e6` at the perturbed start and "
          "iterations rejected as `CandidateEvaluationError` (for `weibull_ph` from the first iteration on, so "
          "the objective never moves). The other four families are recovered by both optimizers from the same "
          "starts, so this is not a defect of the likelihood or of the data. The cause has not been isolated "
          "here; recovery is therefore checked with `Lbfgs`, and no claim is made about `Rtr` on these "
          "models.", ""]
lines += ["", "### Figures", "",
          "![Hazards](assets/tte-hazards.png)", "",
          "![Survival against Kaplan-Meier](assets/tte-survival.png)", "",
          "![Parameter recovery](assets/tte-recovery.png)"]

readme = DIR / "README.md"
text = readme.read_text()
block = "<!-- evidence:start -->\n" + "\n".join(lines) + "\n<!-- evidence:end -->"
if "<!-- evidence:start -->" in text:
    text = re.sub(r"<!-- evidence:start -->.*<!-- evidence:end -->", lambda _m: block, text, flags=re.S)
else:
    text = text.rstrip() + "\n\n" + block + "\n"
readme.write_text(text)
worst = max(f["km"]["gap"] / f["km"]["dkw_bound"] for f in families)
print(f"wrote figures and README evidence ({len(families)} families, worst KM gap / DKW bound {worst:.2f})")
