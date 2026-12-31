#!/usr/bin/env python3
"""Surface-exploration evidence, stage 1 (issue #65).

`python3 validation/scripts/explore_evidence.py .` runs `mantra explore` on the simple population
fixture twice (a held-at-anchor slice and a nuisance profile of log CL), cross-checks four profile
points against an *independent mechanism* -- the #199 held-parameter fit (`mantra fit` with CL held
at the grid value, a different code path and a different optimizer) -- draws the figure and rewrites
validation/explore/README.md. Exits non-zero on disagreement. The analytical-surface evidence
(exact slices, profiles, crossings, order invariance, failure denominators) lives in
`cargo test -p mantra-explore`.
"""
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402
from request_targets import covariance_factor, parameter

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/explore"
FIX, REP, ASSETS = DIR / "fixtures", DIR / "reports", DIR / "assets"
BIN = ROOT / "target/release/mantra"
for d in (REP, ASSETS):
    d.mkdir(parents=True, exist_ok=True)


def mantra(*args):
    subprocess.run([str(BIN), *map(str, args)], check=True, cwd=ROOT)


def explore(request, output):
    mantra("explore", FIX / "simple.model.json", FIX / "simple.events.json", FIX / request,
           "--output", REP / output)
    return json.loads((REP / output).read_text())


held = explore("cl_held.request.json", "cl_held.report.json")
prof = explore("cl_profile.request.json", "cl_profile.report.json")

# Point tables are bundle artifacts; regenerate them through the bundle path for the profile.
TMP = Path(tempfile.mkdtemp(prefix="mantra-explore-"))
bundle = TMP / "cl_profile.bundle"
mantra("explore", FIX / "simple.model.json", FIX / "simple.events.json", FIX / "cl_profile.request.json",
       "--bundle", bundle, "--overwrite", "--output", REP / "cl_profile.report.json")
mantra("verify-bundle", bundle)
profile_pts = [json.loads(l) for l in (bundle / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
bundle_h = TMP / "cl_held.bundle"
mantra("explore", FIX / "simple.model.json", FIX / "simple.events.json", FIX / "cl_held.request.json",
       "--bundle", bundle_h, "--overwrite", "--output", REP / "cl_held.report.json")
held_pts = [json.loads(l) for l in (bundle_h / "points.ndjson").read_text().splitlines() if "stream_header" not in l]

# Independent cross-check: hold CL (issue #199) at the grid value and fit everything else.
model = json.loads((FIX / "simple.model.json").read_text())
cl0 = next(p["value"] for p in model["scientific_model"]["parameters"] if p["id"] == "CL")
held_request = FIX / "cl_held_parameter.request.json"
held_request.write_bytes((json.dumps({"schema_version": "mantra.held-parameter-request/v1alpha1",
                                    "held": [{"kind": "parameter", "id": "CL"}]}, indent=2) + "\n").encode())
rows, worst = [], 0.0
log_cl0 = math.log(cl0)
for k in (0, 3, 9, 12):
    pt = profile_pts[k]
    cl = math.exp(pt["axis_values"][0])
    m = json.loads(json.dumps(model))
    for p in m["scientific_model"]["parameters"]:
        if p["id"] == "CL":
            p["value"] = cl
    mp = REP / f"held_fit_{k}.model.json"
    mp.write_bytes(json.dumps(m).encode())
    out = REP / f"held_fit_{k}.fit.json"
    mantra("fit", mp, FIX / "simple.events.json", "--held-request", held_request,
           "--max-iterations", 200, "--output", out)
    fit_obj = json.loads(out.read_text())["objective"]
    diff = fit_obj - pt["value"]
    worst = max(worst, abs(diff))
    rows.append((k, cl, pt["value"], fit_obj, diff))
    mp.unlink()
    out.unlink()
held_request.unlink()

# Reparameterization ablation, objective-equality arm (item 6): the explore slice works in the log
# chart; evaluating the same physical point with CL written *natural-scale* into the model and no
# chart anywhere (`mantra evaluate-population`) must give the same objective.
chart_worst, chart_rows = 0.0, []
for k in (0, 4, 8, 12):
    pt = held_pts[k]
    m = json.loads(json.dumps(model))
    for p in m["scientific_model"]["parameters"]:
        if p["id"] == "CL":
            p["value"] = pt["natural_values"][0]
    mp = REP / f"natural_eval_{k}.model.json"
    mp.write_bytes(json.dumps(m).encode())
    r = subprocess.run([str(BIN), "evaluate-population", str(mp), str(FIX / "simple.events.json")],
                       check=True, cwd=ROOT, capture_output=True, text=True)
    mp.unlink()
    nat = json.loads(r.stdout)["objective"]
    chart_worst = max(chart_worst, abs(nat - pt["value"]))
    chart_rows.append((k, pt["natural_values"][0], pt["value"], nat, nat - pt["value"]))
# materialized_point on the real model: hold the nuisance at a profile optimum's coordinates; the slice
# value at that grid point must equal the profile value there (the profile optimum *is* that held point).
labels = prof["coordinate_labels"]
mat_k = 3
block = model["scientific_model"]["random_effects"][0]["effects"]
targets = [parameter(p["id"]) for role in ("structural", "residual")
           for p in model["scientific_model"]["parameters"] if p["role"] == role]
targets += [covariance_factor(block, a, b) for a in range(len(block)) for b in range(a + 1)]
assert len(targets) == len(labels), (targets, labels)
mat_values = [{"target": t, "value": {"chart": v}} for t, v in zip(targets, profile_pts[mat_k]["coordinates"])
              if t != parameter("CL")]
mat_request = json.loads((FIX / "cl_held.request.json").read_text())
mat_request["nuisance_treatment"] = {"kind": "materialized_point", "values": mat_values}
mat_path = FIX / "cl_materialized.request.json"
mat_path.write_bytes((json.dumps(mat_request, indent=2) + "\n").encode())
mat = explore("cl_materialized.request.json", "cl_materialized.report.json")
mat_bundle = TMP / "cl_mat.bundle"
mantra("explore", FIX / "simple.model.json", FIX / "simple.events.json", mat_path,
       "--bundle", mat_bundle, "--overwrite", "--output", REP / "cl_materialized.report.json")
mat_pts = [json.loads(l) for l in (mat_bundle / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
mat_diff = mat_pts[mat_k]["value"] - profile_pts[mat_k]["value"]
mat_over = min(m["value"] - p["value"] for m, p in zip(mat_pts, profile_pts))
assert abs(mat_diff) < 1e-9, f"materialized slice vs profile at its own point: {mat_diff}"
assert mat_over >= -1e-6, "a slice at a fixed nuisance point cannot beat the profile"
assert mat["nuisance_treatment"] == "materialized_point" and mat["denominators"]["failed"] == 0
assert chart_worst < 1e-8, f"log-chart vs natural-scale objective disagreement {chart_worst}"
shutil.rmtree(TMP)

# The profile can never exceed the held slice (it re-optimizes, the slice does not).
dominance = max(p["value"] - h["value"] for p, h in zip(profile_pts, held_pts))
assert dominance <= 1e-6, f"profile above held slice by {dominance}"
assert worst < 1e-3, f"profile vs held-fit disagreement {worst}"
assert prof["denominators"]["failed"] == 0 and held["denominators"]["failed"] == 0

style.use()
fig, ax = plt.subplots(figsize=(7, 4.2))
x = [p["axis_values"][0] - log_cl0 for p in held_pts]
rel_h = [p["value"] - min(q["value"] for q in profile_pts) for p in held_pts]
rel_p = [p["value"] - min(q["value"] for q in profile_pts) for p in profile_pts]
ax.plot(x, rel_h, "o-", color=style.ORANGE, label="held at anchor (slice)")
ax.plot(x, rel_p, "o-", color=style.TEAL, label="nuisance profiled")
ax.plot([x[k] for k, *_ in rows], [rel_p[k] for k, *_ in rows], "o", mfc="none", mec=style.PINK, ms=12,
        label="independent held-fit check")
thr = prof["summaries"][0]["threshold"]
ax.axhline(thr, color=style.TEXT_MUTED, ls="--", label="95% Wilks threshold")
ax.set_xlabel("log CL offset from anchor (chart coordinate)")
ax.set_ylabel("NLL - profile minimum")
ax.legend()
fig.tight_layout()
fig.savefig(ASSETS / "cl_slice_vs_profile.png", dpi=140)

s = prof["summaries"][0]
d = prof["denominators"]
table = "\n".join(f"| {k} | {cl:.5f} | {a:.6f} | {b:.6f} | {df:+.2e} |" for k, cl, a, b, df in rows)
chart_table = "\n".join(f"| {k} | {cl:.5f} | {a:.9f} | {b:.9f} | {df:+.2e} |" for k, cl, a, b, df in chart_rows)
(DIR / "README.md").write_bytes(f"""# Surface exploration (issue #65)

Generated by `python3 validation/scripts/explore_evidence.py .` (`just explore`); do not edit by hand.

Stage 1 delivers 1D/2D endpoint-inclusive slices and nuisance profiles of the observed-data
`LaplaceContinuous` negative log likelihood through `mantra explore`. Design decisions are in
[`docs/surface-exploration.md`](../../docs/surface-exploration.md).

## Evidence

* **Analytical surface** (`cargo test -p mantra-explore`, every commit): a correlated quadratic has a
  closed-form held slice `0.5 Hxx x^2` and profile `0.5 (Hxx - Hxy^2/Hyy) x^2`; both are matched to 1e-8, the
  held slice overstates the profile by >4x at the range end (the ridge a held slice misses), the 95%
  crossings match the closed form to 1e-3, a too-short range reports `range_ended_before_crossing`
  rather than inventing one, warm and cold profile starts agree to 1e-7 (traversal-order invariance),
  and injected failures stay in the denominator.
* **Real NLME surface** (this directory): `log_CL` on the simple population fixture, 13 chart points,
  offsets +-0.3. Requested/attempted/successful/failed = {d['requested']}/{d['attempted']}/{d['successful']}/{d['failed']};
  profile not converged: {d['profile_not_converged']}. The profile never exceeds the held slice
  (max profile - slice = {dominance:.2e}).
* **Independent mechanism**: four profile points re-fit with CL held at the grid value through the #199
  held-parameter path (`mantra fit --held-request`, different code path and optimizer).
  Max |difference| = {worst:.2e}.

| grid k | CL | profile NLL (explore) | held-fit objective | difference |
|---|---|---|---|---|
{table}

* **Chart equality** (reparameterization ablation, objective arm): four held-slice points computed in the
  log chart are re-evaluated with CL written natural-scale into the model and no chart
  (`mantra evaluate-population`). Max |difference| = {chart_worst:.2e}.

| grid k | CL | explore NLL (log chart) | natural-scale NLL | difference |
|---|---|---|---|---|
{chart_table}

* **Materialized point**: nuisance coordinates held at the stated optimum of profile point {mat_k}
  (`nuisance_treatment.kind = materialized_point`, all 10 non-scanned chart coordinates named). The slice value at
  that grid point equals the profile value (difference {mat_diff:+.2e}) and no other slice point lies below the
  profile (min slice - profile = {mat_over:+.2e}).

![slice vs profile](assets/cl_slice_vs_profile.png)

95% Wilks (chi-square, df = {s['degrees_of_freedom']}) threshold {s['threshold']:.4f}; reference minimum
{s['reference_minimum']:.6f} from `{s['reference_minimum_source']}`; crossings in chart coordinates
[{s['lower_crossing']:.4f}, {s['upper_crossing']:.4f}] (grid-interpolated).

Stage 2 (scrambled Sobol' designs, replicates, thread invariance, checkpoint/resume):
[`space_filling.md`](space_filling.md). Stage 3 (Saltelli first/total Sobol' indices, failure-indicator
indices, gradient activity and DGSM bounds): [`sensitivity.md`](sensitivity.md). Stage 4 (Fisher-radial audit,
reparameterization ablation, geodesic arm): [`radial.md`](radial.md). Stage 5 (binned axis and pair
projections for plotting): [`projections.md`](projections.md). Confounded-ridge NLME fixture:
[`confounded.md`](confounded.md). Failure denominators on a real model: [`failures.md`](failures.md). Two-axis profile: [`two_axis.md`](two_axis.md). Independent profile optimizer: [`profile_oracle.md`](profile_oracle.md). Non-NLL evaluands: [`evaluands.md`](evaluands.md). Profiled activity, Sobol' sets and bootstrap: [`followups.md`](followups.md). Coverage simulation (on demand, `just explore-coverage`): [`coverage.md`](coverage.md). Adaptive Gauss-Hermite surface (on demand, `just explore-agq`): [`agq.md`](agq.md).

## Evidence index

[`evidence_index.json`](evidence_index.json) maps each completion-evidence item of issue #65 to its test or
script and states which are done, partial or open ({', '.join(f"{k} {v}" for k, v in sorted(__import__('collections').Counter(i['status'] for i in json.loads((DIR / 'evidence_index.json').read_text())['items']).items()))}).

## Scope and limits

Stages 1-5 plus the follow-ups below. Not implemented: R bindings (a separate submodule, deferred by decision),
crossings of `profile_confidence_set` off a tensor grid (Sobol' designs report membership only) and radial audits of a profiled geodesic; each is an explicit error or absent, not approximated. The profile
optimizer uses finite-difference chart gradients; a single start by default, with opt-in `extra_starts` that keep every
start's outcome. A flat or unbounded profile is a practical identifiability observation for this data and
objective, not a structural proof.
""".encode())
# The evidence index states what is done, partial and open; every path it names must exist.
index = json.loads((DIR / "evidence_index.json").read_text())
missing = [p for item in index["items"] for p in item["evidence"] if not (ROOT / p).exists()]
assert not missing, f"evidence index names missing paths: {missing}"
print("explore evidence OK; worst held-fit disagreement", worst)
