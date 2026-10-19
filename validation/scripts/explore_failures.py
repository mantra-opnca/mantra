#!/usr/bin/env python3
"""Failure-denominator adversary on a real model (issue #65, completion item 8).

`python3 validation/scripts/explore_failures.py .` scans the first Omega log-Cholesky diagonal of the simple
population fixture from 540 chart units below its value to 49 above (twelve steps of 540/11, so that the
model's own value is a point of the grid). At the collapsed end the variance, the
square of the chart's pivot, underflows to exactly zero (below a log-pivot of about -372), and a covariance
with a zero variance is refused as `matrix is not numerically positive definite`: a real numerical failure
inside the production path, not an injected one. (Until issue #278 the scan was +-30 and its four failures
were `mantra_model::cholesky`'s absolute pivot threshold refusing variances from 5e-15 down, which are
positive definite matrices and now evaluate.) Asserts that

* requested = attempted = successful + failed and every failed row is typed (`evaluation_failed`), carries its
  reason and has no objective value (nothing imputed),
* the failures sit exactly where the point table says (the collapsed end) and the surviving points are the
  ordinary objective values,
* a `projections` summary counts every failed point in its cell (cell failed counts sum to the table's), and
  a cell holding only failures reports no minimum rather than disappearing,
* the bundle verifies.

The naive control is the same table with the failed rows filtered: it would report a 100% evaluated rate
over 9 points and an empty first projection cell, hiding that 4 of 13 requested evaluations failed.
Writes validation/explore/failures.md. The injected-failure analogues on analytic surfaces are in
`cargo test -p mantra-explore`.
"""
import json
import shutil
import subprocess
import sys
import tempfile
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
TMP = Path(tempfile.mkdtemp(prefix="mantra-failures-"))
BINS = 4
COORD = "omega_log_cholesky_0_0"

req = {
    "schema_version": "mantra.surface-exploration-request/v1alpha1",
    "anchor": {"kind": "model"},
    "axes": [{"coordinate": COORD, "range": {"kind": "chart_offset_from_anchor", "min": -540, "max": 540 / 11}}],
    "nuisance_treatment": {"kind": "held_at_anchor"},
    "evaluands": [{"id": "population_nll", "kind": "laplace_continuous_observed_nll"}],
    "design": {"kind": "tensor_grid", "points_per_axis": 13},
    "summaries": [{"kind": "projections", "evaluand": "population_nll", "bins": BINS}],
}
req_path = FIX / "omega_collapse_failures.request.json"
req_path.write_bytes((json.dumps(req, indent=2) + "\n").encode())
bundle, out = TMP / "bundle", TMP / "report.json"
for args in (["explore", FIX / "simple.model.json", FIX / "simple.events.json", req_path,
              "--bundle", bundle, "--output", out], ["verify-bundle", bundle]):
    subprocess.run([str(BIN), *map(str, args)], check=True, cwd=ROOT, capture_output=True)
report = json.loads(out.read_text())
pts = [json.loads(l) for l in (bundle / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
den = report["denominators"]
proj = report["summaries"][0]["axes"][0]["cells"]

failed = [p for p in pts if p["status"] == "evaluation_failed"]
ok = [p for p in pts if p["status"] == "evaluated"]
assert den["requested"] == den["attempted"] == len(pts) == 13
assert den["successful"] + den["failed"] == den["attempted"] and den["failed"] == len(failed) > 0
assert all(p["value"] is None and p["failure"] and "positive definite" in p["failure"] for p in failed)
assert max(p["axis_values"][0] for p in failed) < min(p["axis_values"][0] for p in ok), "failures are the collapsed end"
assert sum(c["failed"] for c in proj) == len(failed), "projection cells must count every failed point"
assert sum(c["points"] for c in proj) == len(pts)
assert proj[0]["evaluated"] == 0 and proj[0]["min_value"] is None, "an all-failed cell reports no minimum"
anchor_nll = report["anchor"]["value"]
assert any(abs(p["value"] - anchor_nll) < 1e-9 for p in ok), "the anchor-valued point is the ordinary objective"

style.use()
fig, ax = plt.subplots(figsize=(7, 4.2))
x_ok = [p["axis_values"][0] for p in ok]
ax.plot(x_ok, [p["value"] for p in ok], "o-", color=style.TEAL, label="evaluated")
lo = min(p["value"] for p in ok)
ax.plot([p["axis_values"][0] for p in failed], [lo] * len(failed), "x", color=style.PINK, ms=10,
        label="evaluation failed (kept in the table)")
ax.set_xlabel(f"{COORD} (chart coordinate)")
ax.set_ylabel("population NLL")
ax.legend()
fig.tight_layout()
fig.savefig(ASSETS / "omega_collapse_failures.png", dpi=140)

rows = "\n".join(f"| {p['point_id']} | {p['axis_values'][0]:.2f} | {p['status']} | "
                 f"{'n/a' if p['value'] is None else format(p['value'], '.4f')} | {p['failure'] or ''} |" for p in pts)
cells = "\n".join(f"| {k} | {c['points']} | {c['failed']} | {c['evaluated']} | "
                  f"{'n/a' if c['min_value'] is None else format(c['min_value'], '.4f')} |" for k, c in enumerate(proj))
(DIR / "failures.md").write_bytes(f"""# Failure denominators on a real model (issue #65, item 8)

Generated by `python3 validation/scripts/explore_failures.py .` (`just explore`); do not edit by hand.

A tensor grid of 13 points over `{COORD}` of the simple population fixture, from 540 chart units below the
model's value to 49 above. Where the variance, the square of the chart's pivot, underflows to exactly zero the
production path raises a real numerical failure (`matrix is not numerically positive definite`); nothing is
injected. A variance that is merely small is a positive definite matrix and evaluates (issue #278: the lowest
point that does has a variance near `1e-305`). Requested/attempted/successful/failed =
{den['requested']}/{den['attempted']}/{den['successful']}/{den['failed']}.

Checked from the point table: every failed row is `evaluation_failed`, has no objective value and carries its
reason; the failures are exactly the collapsed end of the range; the `projections` cells count every failed point
(their failed counts sum to {len(failed)}) and the all-failed first cell reports no minimum instead of vanishing;
the bundle verifies.

**Naive control.** Filtering the failed rows leaves {len(ok)} points, all evaluated (a 100% evaluated rate), and
an empty first bin: the {len(failed)} of {den['requested']} requested evaluations that failed would be invisible.

![objective along the collapse](assets/omega_collapse_failures.png)

| point | {COORD} | status | NLL | reason |
|---|---|---|---|---|
{rows}

Projection cells ({BINS} bins):

| bin | points | failed | evaluated | min NLL |
|---|---|---|---|---|
{cells}
""".encode())
shutil.rmtree(TMP)
print("failure evidence OK;", len(failed), "of", len(pts), "failed")
