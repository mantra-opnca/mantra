#!/usr/bin/env python3
"""Two-axis profile on a real NLME model (issue #65, completion item: 2D end-to-end).

`python3 validation/scripts/explore_2d.py .` profiles log CL x log V of the simple population fixture on a
7x7 tensor grid (the other nine chart coordinates re-optimized per cell) with a 95% two-parameter Wilks set,
and checks it three independent ways:

* three cells are re-fit with CL *and* V held at the cell's values through the #199 held-parameter path
  (`mantra fit --held-request`, a different code path and optimizer),
* the Wilks threshold for df = 2 equals `scipy.stats.chi2.ppf(0.95, 2) / 2`,
* the set size is recomputed from the point table, and the profile never exceeds the held-at-anchor slice.

Writes validation/explore/two_axis.md and its figure.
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
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dashboard_style as style  # noqa: E402

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
DIR = ROOT / "validation/explore"
FIX, ASSETS = DIR / "fixtures", DIR / "assets"
BIN = ROOT / "target/release/mantra"
ASSETS.mkdir(parents=True, exist_ok=True)
TMP = Path(tempfile.mkdtemp(prefix="mantra-2d-"))
N = 7


def mantra(*args):
    subprocess.run([str(BIN), *map(str, args)], check=True, cwd=ROOT, capture_output=True)


def request(nuisance, name):
    r = {
        "schema_version": "mantra.surface-exploration-request/v1alpha1",
        "anchor": {"kind": "model"},
        "axes": [{"coordinate": c, "range": {"kind": "chart_offset_from_anchor", "min": -0.3, "max": 0.3}}
                 for c in ("log_CL", "log_V")],
        "nuisance_treatment": {"kind": nuisance},
        "evaluands": [{"id": "population_nll", "kind": "laplace_continuous_observed_nll"}],
        "design": {"kind": "tensor_grid", "points_per_axis": N},
        "summaries": [{"kind": "profile_confidence_set", "evaluand": "population_nll", "level": 0.95}]
        if nuisance == "profiled" else [],
    }
    path = FIX / name
    path.write_bytes((json.dumps(r, indent=2) + "\n").encode())
    return path


def run(req):
    bundle, out = TMP / f"{req.stem}.bundle", TMP / f"{req.stem}.report.json"
    mantra("explore", FIX / "simple.model.json", FIX / "simple.events.json", req, "--bundle", bundle, "--output", out)
    mantra("verify-bundle", bundle)
    return json.loads(out.read_text()), [json.loads(l) for l in (bundle / "points.ndjson").read_text().splitlines() if "stream_header" not in l]


prof_rep, prof = run(request("profiled", "two_axis_profile.request.json"))
held_rep, held = run(request("held_at_anchor", "two_axis_held.request.json"))
den = prof_rep["denominators"]
assert den["requested"] == N * N == den["attempted"] and den["failed"] == 0 and den["profile_not_converged"] == 0
assert max(p["value"] - h["value"] for p, h in zip(prof, held)) <= 1e-6, "profile above held slice"

# ---- independent held-fit at three cells ---------------------------------------------------------
model = json.loads((FIX / "simple.model.json").read_text())
held_req = TMP / "held.request.json"
held_req.write_bytes(json.dumps({"schema_version": "mantra.held-parameter-request/v1alpha1",
                                "held": [{"kind": "parameter", "id": "CL"}, {"kind": "parameter", "id": "V"}]}).encode())
rows, worst = [], 0.0
for k in (0, 24, 40):
    pt = prof[k]
    m = json.loads(json.dumps(model))
    for p in m["scientific_model"]["parameters"]:
        if p["id"] == "CL":
            p["value"] = math.exp(pt["axis_values"][0])
        if p["id"] == "V":
            p["value"] = math.exp(pt["axis_values"][1])
    mp, out = TMP / f"m{k}.json", TMP / f"f{k}.json"
    mp.write_bytes(json.dumps(m).encode())
    mantra("fit", mp, FIX / "simple.events.json", "--held-request", held_req, "--max-iterations", 300,
           "--output", out)
    fit_obj = json.loads(out.read_text())["objective"]
    worst = max(worst, abs(fit_obj - pt["value"]))
    rows.append((k, math.exp(pt["axis_values"][0]), math.exp(pt["axis_values"][1]), pt["value"], fit_obj))
assert worst < 1e-3, f"2D profile vs held-fit disagreement {worst}"

# ---- the set -------------------------------------------------------------------------------------
s = prof_rep["summaries"][0]
assert s["degrees_of_freedom"] == 2
assert abs(s["threshold"] - chi2.ppf(0.95, 2) / 2) < 1e-6
ref = s["reference_minimum"]
n_in = sum(1 for p in prof if p["value"] - ref <= s["threshold"])
assert n_in == s["points_in_set"], (n_in, s["points_in_set"])

style.use()
fig, axs = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
xs = sorted({round(p["axis_values"][0], 9) for p in prof})
ys = sorted({round(p["axis_values"][1], 9) for p in prof})
for ax, pts, title in ((axs[0], held, "held at anchor"), (axs[1], prof, "nuisance profiled")):
    z = np.full((N, N), np.nan)
    for p in pts:
        i, j = p["grid_index"]
        z[j, i] = p["value"] - ref
    im = ax.imshow(z, origin="lower", extent=(xs[0], xs[-1], ys[0], ys[-1]), aspect="auto", cmap="viridis_r")
    ax.contour(xs, ys, z, levels=[s["threshold"]], colors="white")
    ax.set_title(f"{title} (white: 95% set)")
    ax.set_xlabel("log CL")
axs[0].set_ylabel("log V")
fig.colorbar(im, ax=axs, label="NLL - reference minimum")
fig.savefig(ASSETS / "two_axis_profile.png", dpi=140)

table = "\n".join(f"| {k} | {cl:.4f} | {v:.4f} | {a:.6f} | {b:.6f} | {a - b:+.2e} |" for k, cl, v, a, b in rows)
(DIR / "two_axis.md").write_bytes(f"""# Two-axis profile on a real NLME model (issue #65)

Generated by `python3 validation/scripts/explore_2d.py .` (`just explore`); do not edit by hand.

A {N}x{N} tensor grid over `log_CL` x `log_V` (+-0.3 chart units) of the simple population fixture, nine other
chart coordinates re-optimized per cell. Requested/attempted/successful/failed =
{den['requested']}/{den['attempted']}/{den['successful']}/{den['failed']}; profile not converged {den['profile_not_converged']}.

* The profile never exceeds the held-at-anchor slice at any cell.
* The 95% Wilks threshold for df = 2 is {s['threshold']:.6f} = `scipy.stats.chi2.ppf(0.95, 2) / 2`; the set holds
  {s['points_in_set']} of {s['points_evaluated']} cells, recomputed from the point table.
* Three cells re-fit with CL **and** V held through the #199 held-parameter path (different code path and
  optimizer): max |difference| = {worst:.2e}.

| cell | CL | V | profile NLL (explore) | held-fit objective | difference |
|---|---|---|---|---|---|
{table}

![two-axis profile](assets/two_axis_profile.png)

The set is read on a grid of this resolution; it is a calibrated Wilks approximation, not an exact region.
""".encode())
shutil.rmtree(TMP)
print("2d evidence OK; worst", worst, "set", s["points_in_set"], "/", s["points_evaluated"])
