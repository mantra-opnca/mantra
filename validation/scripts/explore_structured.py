#!/usr/bin/env python3
"""Surface exploration on an occasion-level model (issue #65 follow-up).

`python3 validation/scripts/explore_structured.py .` simulates a 40-subject, three-occasion IV-bolus study with
a known clearance from an independent numpy closed form (piecewise-constant clearance, the amount carried across each
dose), then:

1. scans `log CL` with `mantra explore` held at the anchor and profiled over every other coordinate (the occasion
   covariance among them), on the occasion-aware Laplace objective;
2. fits the same data with `mantra fit` (the occasion fitter: a different route, its own optimizer and its own gradient) and
   compares the fitted clearance and objective with the profile's minimum;
3. checks the held slice's minimum recovers the generating clearance, that the profile is never above the held slice,
   and that the 95% Wilks set from the profile contains the generating clearance.

Writes validation/explore/structured.md and assets/structured_profile.png. Exits non-zero when a check fails.
"""
import json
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
ASSETS = DIR / "assets"
BIN = ROOT / "target/release/mantra"
ASSETS.mkdir(parents=True, exist_ok=True)
TMP = Path(tempfile.mkdtemp(prefix="mantra-structured-"))

TRUE_CL, TRUE_V, OMEGA_V, PI_CL, SIGMA, N = 5.6, 44.0, 0.03, 0.035, 0.25, 40

rng = np.random.default_rng(20260930)
records, row = [], 0
for s in range(N):
    v = TRUE_V * np.exp(np.sqrt(OMEGA_V) * rng.standard_normal())
    amount = 0.0
    for occasion in range(3):
        k = TRUE_CL * np.exp(np.sqrt(PI_CL) * rng.standard_normal()) / v
        t0 = 12.0 * occasion
        amount += 100.0
        records.append({"subject": f"s{s:02d}", "time": t0, "order": 0, "source_row": row, "kind": "dose",
                        "administration": "iv", "amount": 100.0})
        row += 1
        previous = 0.0
        for dt in (2.0, 8.0):
            amount *= np.exp(-k * (dt - previous))
            previous = dt
            records.append({"subject": f"s{s:02d}", "time": t0 + dt, "order": 0, "source_row": row,
                            "kind": "observation", "value": float(amount / v + SIGMA * rng.standard_normal())})
            row += 1
        amount *= np.exp(-k * (12.0 - previous))
events = {"schema_version": "mantra.events/v1alpha5",
          "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}
model = ROOT / "validation/iov_lumped_eta/fixtures/initial_occasion.model.json"
events_path = TMP / "structured.events.json"
events_path.write_bytes(json.dumps(events).encode())
ANCHOR_CL = 4.3  # the model's declared value; the data were generated at TRUE_CL


def mantra(*args):
    return subprocess.run([str(BIN), *map(str, args)], check=True, cwd=ROOT, capture_output=True, text=True).stdout


def explore(nuisance, points, summaries):
    request = {
        "schema_version": "mantra.surface-exploration-request/v1alpha1", "anchor": {"kind": "model"},
        "axes": [{"coordinate": "CL", "range": {"kind": "chart_offset_from_anchor", "min": -0.4, "max": 0.6}}],
        "nuisance_treatment": nuisance,
        "evaluands": [{"id": "population_nll", "kind": "laplace_continuous_observed_nll"}],
        "design": {"kind": "tensor_grid", "points_per_axis": points}, "summaries": summaries}
    path = TMP / "request.json"
    path.write_bytes(json.dumps(request).encode())
    out = TMP / "report.json"
    mantra("explore", model, events_path, path, "--output", out, "--bundle", TMP / f"bundle-{nuisance['kind']}",
           "--overwrite")
    report = json.loads(out.read_text())
    table = [json.loads(l) for l in (TMP / f"bundle-{nuisance['kind']}" / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
    return report, table


held, held_points = explore({"kind": "held_at_anchor"}, 81, [])
prof, prof_points = explore({"kind": "profiled"}, 81,
                            [{"kind": "profile_confidence_set", "evaluand": "population_nll", "level": 0.95}])
x = np.array([p["axis_values"][0] for p in held_points])
hv = np.array([p["value"] for p in held_points])
pv = np.array([p["value"] for p in prof_points])
cl = np.exp(x)
set_ = prof["summaries"][0]
excess = pv - pv.min()
i0 = int(np.argmin(pv))
# linear interpolation of the profile's threshold crossings on each side of the minimum
lo = np.interp(set_["threshold"], excess[: i0 + 1][::-1], cl[: i0 + 1][::-1])
hi = np.interp(set_["threshold"], excess[i0:], cl[i0:])
inside = np.array([lo, hi])

fit_path = TMP / "fit.json"
mantra("fit", model, events_path, "--no-uncertainty", "--output", fit_path)
fit = json.loads(fit_path.read_text())
fitted = {p["id"]: p["value"] for p in fit["model"]["parameters"]}

best_held, best_profile = cl[np.argmin(hv)], cl[np.argmin(pv)]
checks = {
    "held slice minimum within 12% of generating CL": abs(best_held / TRUE_CL - 1) < 0.12,
    "profile never above held slice (1e-6)": bool(np.all(pv <= hv + 1e-6)),
    "profile gains over held slice somewhere (> 1 nat)": float(np.max(hv - pv)) > 1.0,
    "profile minimum within 12% of generating CL": abs(best_profile / TRUE_CL - 1) < 0.12,
    "95% Wilks set (interpolated crossings) brackets the generating CL": bool(inside.min() <= TRUE_CL <= inside.max()),
    "fitted CL within 5% of the profile minimum": abs(fitted["CL"] / best_profile - 1) < 0.05,
    "no failed points": held["denominators"]["failed"] == 0 and prof["denominators"]["failed"] == 0,
}
for name, ok in checks.items():
    print(("ok   " if ok else "FAIL ") + name)

style.use()
fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
ax.plot(cl, hv - hv.min(), marker="o", ms=3, label="held at anchor")
ax.plot(cl, pv - pv.min(), marker="s", ms=3, label="profiled (all other coordinates)")
ax.axvline(TRUE_CL, color=style.TEXT_LIGHT, ls="--", lw=1, label=f"generating CL = {TRUE_CL}")
ax.axvline(fitted["CL"], color=style.TEXT_MUTED, ls=":", lw=1.2, label=f"mantra fit CL = {fitted['CL']:.2f}")
ax.axhline(set_["threshold"], color=style.PINK, lw=0.8, ls="-.", label="95% Wilks threshold")
ax.set_xlabel("CL (L/h)")
ax.set_ylabel("NLL - minimum")
ax.set_title("Occasion-aware Laplace objective over CL")
ax.legend(fontsize=8)
fig.savefig(ASSETS / "structured_profile.png", dpi=150)

lines = [
    "# Surface exploration on an occasion-level model (issue #65)\n",
    "`mantra explore` evaluates a model with an occasion/period, group or group+occasion level through that structure's own",
    "Laplace objective (`OccasionMetricField`, `GroupMetricField`, ...), not the subject-level evaluator. Data: "
    f"{N} subjects x 3 occasions, generated here with numpy from an independent IV-bolus closed form (CL = {TRUE_CL}, "
    f"V = {TRUE_V}, omega_V^2 = {OMEGA_V}, pi_CL = {PI_CL}, sigma = {SIGMA}); the model declares CL = {ANCHOR_CL}, so the "
    "minimum is away from the anchor. Regenerate with `python3 validation/scripts/explore_structured.py .` (release binary).\n",
    "![held slice and profile](assets/structured_profile.png)\n",
    "| route | CL at minimum | objective at minimum |", "|---|---|---|",
    f"| held slice (grid) | {best_held:.3f} | {hv.min():.3f} |",
    f"| profile (grid) | {best_profile:.3f} | {pv.min():.3f} |",
    f"| `mantra fit` (occasion fitter) | {fitted['CL']:.3f} | {fit['objective']:.3f} |",
    f"| generating value | {TRUE_CL:.3f} | |\n",
    f"95% Wilks set from the profile (1 df, threshold {set_['threshold']:.3f}): "
    f"{set_['points_in_set']} of {set_['points_evaluated']} grid points; interpolated crossings give CL in "
    f"[{lo:.3f}, {hi:.3f}] (generating {TRUE_CL}).\n",
    "| check | result |", "|---|---|",
] + [f"| {name} | {'pass' if ok else 'FAIL'} |" for name, ok in checks.items()] + [
    "",
    "Limits. The chart gradient (`gradient_activity`) and the observed-Hessian metric exist only for the subject-level "
    "structure, so a structured plan rejects them by name; the spectral functionals use the structure's expected block "
    "product. A multi-tier group chain combined with an occasion block is an explicit error. The objective is one fixed "
    "dataset's Laplace objective: a recovery location, not a coverage study.",
]
(DIR / "structured.md").write_bytes(("\n".join(lines) + "\n").encode())
sys.exit(0 if all(checks.values()) else 1)
