#!/usr/bin/env python3
"""Confounded-ridge NLME fixture (issue #65, completion item 3).

`python3 validation/scripts/explore_confounded.py .` builds a population model in which clearance is the
*sum* of two fixed parameters, `CL_i = (CL_A + CL_B) exp(ETA_CL)`, so the likelihood depends on `CL_A` and
`CL_B` only through `CL_A + CL_B` (a known confounded combination), then:

1. checks the known ridge directly: `mantra evaluate-population` at several (CL_A, CL_B) with the same sum
   equals the unconfounded simple model's objective at CL = sum (to 1e-9);
2. scans log CL_A with `held_at_anchor` (CL_B fixed) and with `profiled` nuisance coordinates and a 95% Wilks
   confidence set: the held slice rises and brackets a narrow interval, the profile is flat (every point in
   the set, no crossing before the range ends), which is the practical identifiability finding;
3. contrasts with the unconfounded profile of `log_CL` (curved, finite interval).

Writes validation/explore/confounded.md. Exits non-zero if the flat profile, the ridge equality or the
held-slice rise is not observed.
"""
import json
import subprocess
import sys
import tempfile
import shutil
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/explore"
FIX, ASSETS = DIR / "fixtures", DIR / "assets"
BIN = ROOT / "target/release/mantra"
ASSETS.mkdir(parents=True, exist_ok=True)
TMP = Path(tempfile.mkdtemp(prefix="mantra-confounded-"))


def mantra(*args, capture=False):
    return subprocess.run([str(BIN), *map(str, args)], check=True, cwd=ROOT, capture_output=capture, text=True)


# ---- the confounded model -----------------------------------------------------------------------
simple = json.loads((FIX / "simple.model.json").read_text())
CL_A0, CL_B0 = 1.9, 2.3  # sum 4.2 = the simple model's CL
conf = json.loads(json.dumps(simple))
sm = conf["scientific_model"]
sm["id"] = "simple-population-confounded-clearance"
cl = next(p for p in sm["parameters"] if p["id"] == "CL")
sm["parameters"] = [p for p in sm["parameters"] if p["id"] != "CL"]
for pid, value in (("CL_A", CL_A0), ("CL_B", CL_B0)):
    q = json.loads(json.dumps(cl))
    q["id"], q["value"] = pid, value
    sm["parameters"].insert(0 if pid == "CL_A" else 1, q)
cl_i = next(p for p in sm["individual_parameters"] if p["id"] == "CL_i")
cl_i["expression"]["args"][0] = {"op": "add", "args": [{"op": "fixed", "id": "CL_A"}, {"op": "fixed", "id": "CL_B"}]}
(FIX / "confounded.model.json").write_bytes((json.dumps(conf, indent=2) + "\n").encode())
events = FIX / "simple.events.json"


def objective(model_path):
    out = mantra("evaluate-population", model_path, events, capture=True).stdout
    return json.loads(out)["objective"]


# ---- 1. the ridge is exact ----------------------------------------------------------------------
ridge_rows, ridge_worst = [], 0.0
ref = objective(FIX / "simple.model.json")
for a in (0.4, 1.0, 1.9, 3.0, 3.9):
    m = json.loads(json.dumps(conf))
    for p in m["scientific_model"]["parameters"]:
        if p["id"] == "CL_A":
            p["value"] = a
        if p["id"] == "CL_B":
            p["value"] = 4.2 - a
    path = TMP / "ridge.model.json"
    path.write_bytes(json.dumps(m).encode())
    v = objective(path)
    ridge_worst = max(ridge_worst, abs(v - ref))
    ridge_rows.append((a, 4.2 - a, v, v - ref))
assert ridge_worst < 1e-9, f"confounded ridge is not exact: {ridge_worst}"


# ---- 2. held slice vs profile over log CL_A ----------------------------------------------------
def request(nuisance, name):
    r = {
        "schema_version": "mantra.surface-exploration-request/v1alpha1",
        "anchor": {"kind": "model"},
        "axes": [{"coordinate": "log_CL_A", "range": {"kind": "chart_offset_from_anchor", "min": -0.6, "max": 0.6}}],
        "nuisance_treatment": nuisance,
        "evaluands": [{"id": "population_nll", "kind": "laplace_continuous_observed_nll"}],
        "design": {"kind": "tensor_grid", "points_per_axis": 13},
        "summaries": [{"kind": "profile_confidence_set", "evaluand": "population_nll", "level": 0.95}]
        if nuisance["kind"] == "profiled" else [],
    }
    path = FIX / name
    path.write_bytes((json.dumps(r, indent=2) + "\n").encode())
    return path


def run(model, req):
    bundle, out = TMP / f"{req.stem}.bundle", TMP / f"{req.stem}.report.json"
    mantra("explore", model, events, req, "--bundle", bundle, "--output", out)
    mantra("verify-bundle", bundle, capture=True)
    pts = [json.loads(l) for l in (bundle / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
    return json.loads(out.read_text()), pts


held_rep, held = run(FIX / "confounded.model.json", request({"kind": "held_at_anchor"}, "confounded_held.request.json"))
prof_rep, prof = run(FIX / "confounded.model.json", request({"kind": "profiled"}, "confounded_profile.request.json"))
# Unconfounded contrast: the same scan on log_CL of the simple model.
sreq = json.loads(request({"kind": "profiled"}, "confounded_profile.request.json").read_text())
sreq["axes"][0] = {"coordinate": "log_CL", "range": {"kind": "chart_offset_from_anchor", "min": -0.6, "max": 0.6}}
(FIX / "unconfounded_profile.request.json").write_bytes((json.dumps(sreq, indent=2) + "\n").encode())
simple_rep, simple_prof = run(FIX / "simple.model.json", FIX / "unconfounded_profile.request.json")

x = [p["axis_values"][0] - held[6]["axis_values"][0] for p in held]
h = [p["value"] for p in held]
pr = [p["value"] for p in prof]
sp = [p["value"] for p in simple_prof]
spread = max(pr) - min(pr)
held_rise = max(h) - min(h)
simple_rise = max(sp) - min(sp)
conf_set = prof_rep["summaries"][0]
thr = conf_set["threshold"]
held_in = sum(1 for v in h if v - min(h) <= thr)
assert held_in < 13, "held slice should leave the Wilks set inside the range"
assert prof_rep["denominators"]["failed"] == 0 and held_rep["denominators"]["failed"] == 0
assert prof_rep["denominators"]["profile_not_converged"] == 0, "flat profile should still converge"
assert spread < 1e-3, f"confounded profile not flat: spread {spread}"
assert held_rise > 3 * thr, f"held slice should rise well past the Wilks threshold; rose {held_rise}"
assert simple_rise > 3 * thr, "unconfounded profile should be curved"
assert conf_set["points_in_set"] == conf_set["points_evaluated"] == 13, "flat profile: every point in the 95% set"
assert conf_set["range_ended_before_lower_crossing"] and conf_set["range_ended_before_upper_crossing"]

style.use()
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(x, [v - min(h) for v in h], "o-", color=style.ORANGE, label="CL_B held (slice)")
ax.plot(x, [v - min(pr) for v in pr], "o-", color=style.TEAL, label="CL_B and others profiled")
ax.plot(x, [v - min(sp) for v in sp], "s--", color=style.PINK, label="unconfounded model, profile of log CL")
ax.axhline(thr, color=style.TEXT_MUTED, ls="--", label="95% Wilks threshold")
ax.set_xlabel("log CL_A (or log CL) offset from anchor")
ax.set_ylabel("NLL - minimum")
ax.legend()
fig.tight_layout()
fig.savefig(ASSETS / "confounded_ridge.png", dpi=140)

ridge_table = "\n".join(f"| {a:.2f} | {b:.2f} | {v:.9f} | {d:+.2e} |" for a, b, v, d in ridge_rows)
(DIR / "confounded.md").write_bytes(f"""# Confounded ridge on a real NLME model (issue #65, item 3)

Generated by `python3 validation/scripts/explore_confounded.py .` (`just explore`); do not edit by hand.

`fixtures/confounded.model.json` is the simple population model with `CL_i = (CL_A + CL_B) exp(ETA_CL)`: the
likelihood depends on `CL_A` and `CL_B` only through their sum, a known confounded combination. A nonzero
profile slope in `log_CL_A` would mean a wrong implementation of the profile (it would be holding something it
should re-optimize); a held slice that is not steep would mean the held treatment is not holding.

**The ridge is exact.** `mantra evaluate-population` at five (CL_A, CL_B) pairs with CL_A + CL_B = 4.2 equals the
unconfounded simple model's objective ({ref:.9f}) to {ridge_worst:.1e}.

| CL_A | CL_B | objective | minus unconfounded |
|---|---|---|---|
{ridge_table}

**Held slice vs profile over log CL_A** (13 points, +-0.6 chart units, requested/attempted/successful/failed
{prof_rep['denominators']['requested']}/{prof_rep['denominators']['attempted']}/{prof_rep['denominators']['successful']}/{prof_rep['denominators']['failed']},
profile not converged {prof_rep['denominators']['profile_not_converged']}):

| treatment | NLL range over the scan | in 95% Wilks set (threshold {thr:.3f}) |
|---|---|---|
| CL_B held at anchor (slice) | {held_rise:.3f} | {held_in}/13 points: the slice leaves the set inside the range, i.e. brackets a finite interval |
| nuisance profiled | {spread:.2e} | {conf_set['points_in_set']}/{conf_set['points_evaluated']} points, no crossing before either range end |
| unconfounded model, profile of `log_CL` | {simple_rise:.3f} | finite interval |

The held slice brackets a finite CL_A interval that the data cannot support (it is only the interval along which CL_B is frozen); the profile shows the surface is flat along the
ridge and the confidence set runs off both ends of the range
(`range_ended_before_lower_crossing`/`..._upper_crossing` are true), which is the correct practical-identifiability
reading. It is an observation for this data and objective, not a structural proof.

![confounded ridge](assets/confounded_ridge.png)
""".encode())
shutil.rmtree(TMP)
print("confounded evidence OK; ridge worst", ridge_worst, "profile spread", spread)
