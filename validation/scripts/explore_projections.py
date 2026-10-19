#!/usr/bin/env python3
"""Binned projections of a real-NLME point table (issue #65, stage 5).

`python3 validation/scripts/explore_projections.py .` runs a scrambled-Sobol' design over three
chart coordinates of the simple population fixture with a `projections` summary, recomputes every
cell (counts, minimum, mean) from the NDJSON point table in numpy as an independent check, draws
the axis and pair projections and writes validation/explore/projections.md.
"""
import json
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
TMP = Path(tempfile.mkdtemp(prefix="mantra-projections-"))
BINS = 6

req = json.loads((FIX / "gradient_activity.request.json").read_text())
req["design"] = {"kind": "scrambled_sobol", "log2_points": 9, "replicates": 1, "seed": 20260930}
for a in req["axes"]:
    a["range"] = {"kind": "chart_offset_from_anchor", "min": -0.5, "max": 0.5}
req["summaries"] = [{"kind": "projections", "evaluand": "population_nll", "bins": BINS}]
(FIX / "projections.request.json").write_bytes((json.dumps(req, indent=2) + "\n").encode())

bundle, out = TMP / "bundle", TMP / "report.json"
for args in (["explore", FIX / "simple.model.json", FIX / "simple.events.json", FIX / "projections.request.json",
              "--bundle", bundle, "--output", out], ["verify-bundle", bundle]):
    subprocess.run([str(BIN), *map(str, args)], check=True, cwd=ROOT, capture_output=True)
report = json.loads(out.read_text())
points = [json.loads(l) for l in (bundle / "points.ndjson").read_text().splitlines() if "stream_header" not in l]
proj = report["summaries"][0]
den = report["denominators"]

# ---- independent recomputation from the point table --------------------------------------------
axes = report["axes"]
vals = np.array([p["axis_values"] for p in points])
nll = np.array([np.nan if p["value"] is None else p["value"] for p in points])
failed = np.array([p["status"] == "evaluation_failed" for p in points])


def cell_of(i):
    a = axes[i]
    return np.minimum(np.floor((vals[:, i] - a["min"]) / (a["max"] - a["min"]) * BINS).astype(int), BINS - 1)


worst = 0.0
for i, ax in enumerate(proj["axes"]):
    b = cell_of(i)
    for k, cell in enumerate(ax["cells"]):
        m = b == k
        assert cell["points"] == m.sum() and cell["failed"] == (m & failed).sum()
        ok = m & ~failed
        assert cell["evaluated"] == ok.sum()
        if ok.any():
            worst = max(worst, abs(cell["min_value"] - nll[ok].min()), abs(cell["mean_value"] - nll[ok].mean()))
        else:
            assert cell["min_value"] is None
for pair in proj["pairs"]:
    i = [a["coordinate"] for a in axes].index(pair["x"])
    j = [a["coordinate"] for a in axes].index(pair["y"])
    bi, bj = cell_of(i), cell_of(j)
    for ix in range(BINS):
        for iy in range(BINS):
            cell = pair["cells"][ix * BINS + iy]
            m = (bi == ix) & (bj == iy)
            assert cell["points"] == m.sum()
            ok = m & ~failed
            if ok.any():
                worst = max(worst, abs(cell["min_value"] - nll[ok].min()))
assert worst < 1e-12, worst
assert sum(c["points"] for c in proj["axes"][0]["cells"]) == den["attempted"]

# ---- figure ---------------------------------------------------------------------------------
style.use()
fig, ax = plt.subplots(2, 3, figsize=(12, 7))
for i, a in enumerate(proj["axes"]):
    mid = 0.5 * (np.array(a["edges"][:-1]) + np.array(a["edges"][1:])) - axes[i]["anchor_value"]
    mn = [np.nan if c["min_value"] is None else c["min_value"] for c in a["cells"]]
    mean = [np.nan if c["mean_value"] is None else c["mean_value"] for c in a["cells"]]
    ax[0, i].plot(mid, mean, "o-", color=style.ORANGE, label="cell mean")
    ax[0, i].plot(mid, mn, "o-", color=style.TEAL, label="cell minimum")
    ax[0, i].set_xlabel(f"{a['coordinate']} offset from anchor")
    ax[0, i].set_ylabel("NLL")
    if i == 0:
        ax[0, i].legend(fontsize=8)
for k, pair in enumerate(proj["pairs"]):
    grid = np.array([np.nan if c["min_value"] is None else c["min_value"] for c in pair["cells"]]).reshape(BINS, BINS)
    im = ax[1, k].imshow(grid.T, origin="lower", aspect="auto", cmap="viridis",
                         extent=[pair["x_edges"][0], pair["x_edges"][-1], pair["y_edges"][0], pair["y_edges"][-1]])
    ax[1, k].set_xlabel(pair["x"])
    ax[1, k].set_ylabel(pair["y"])
    ax[1, k].set_title("cell minimum NLL")
    fig.colorbar(im, ax=ax[1, k])
fig.tight_layout()
fig.savefig(ASSETS / "projections.png", dpi=140)

rows = "\n".join(
    f"| {a['coordinate']} | {k} | {c['points']} | {c['failed']} | "
    f"{'n/a' if c['min_value'] is None else format(c['min_value'], '.4f')} | "
    f"{'n/a' if c['mean_value'] is None else format(c['mean_value'], '.4f')} |"
    for a in proj["axes"] for k, c in enumerate(a["cells"])
)
(DIR / "projections.md").write_bytes(f"""# Binned projections (issue #65, stage 5)

Generated by `python3 validation/scripts/explore_projections.py .` (`just explore`); do not edit by hand.

A `projections` summary bins the evaluated points of any box design (grid, Sobol', Saltelli) onto each axis and each
axis pair and reports, per cell, the number of points, the number that failed, the number evaluated, and the minimum
and mean objective of the evaluated ones. Failed points are counted in their cell and never imputed. Here: a
scrambled Sobol' design of 2^9 points over `log_CL`, `log_V`, `log_Ka` at +-0.5 chart units from the model's own
values, other coordinates held at the anchor (requested/attempted/successful/failed
{den['requested']}/{den['attempted']}/{den['successful']}/{den['failed']}). {proj['reading'].capitalize()}.

Independent check: every cell's counts, minimum and mean recomputed from the NDJSON point table in numpy agree with the
report (worst difference {worst:.1e}), and each projection's cells hold all {den['attempted']} points.

![projections](assets/projections.png)

| axis | bin | points | failed | min NLL | mean NLL |
|---|---|---|---|---|---|
{rows}
""".encode())
shutil.rmtree(TMP)
print("projection evidence OK; worst difference", worst)
