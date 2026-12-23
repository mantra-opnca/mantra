#!/usr/bin/env python3
"""Issue #448, arm D: a pilot of the four-analyte MMAE ADC benchmark of Huang et al. (2026) on one study.

The study is Takahashi et al. (2020), enfortumab vedotin in Japanese patients, Fig. 1: mean ADC,
total antibody (TAb) and free MMAE over cycle 1, doses on days 1, 8 and 15 at 1.0 and 1.25 mg/kg.
These are study-level mean curves, never individual records.

    neural_published_huang.py digitize --pdf PDF --jpg JPG --out DATA.json
    neural_published_huang.py run --mode smoke|full --data DATA.json [--mantra BINARY]
    neural_huang_comparison.py --mode smoke|full --mantra BINARY --trainer HUANG_TRAINING
    neural_published_huang.py render [--check]

`digitize` reads the article's PDF (CC BY 4.0) and the publisher's JPG of Fig. 1, refuses files
whose SHA-256 differs from the ledger, and writes both passes:

- pass 1 (`vector`): the figure is vector art in the PDF. Each marker is one filled path; its
  centre is read from the path, and the axes are calibrated from the major tick strokes alone.
- pass 2 (`raster`): the publisher's 647 x 1037 JPG. Markers are found by colour and a
  morphological opening, axes are calibrated by a regression on every detected tick.

Times are read from the figure (day 1 is t = 0), not from the protocol's nominal schedule.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LAYER = ROOT / "validation" / "neural_published"
sys.path.insert(0, str(HERE))

PDF_SHA = "2e9fad7348f972878da674c9a94b4d0405fe9e79595a462ab28d351e53ce275a"
JPG_SHA = "aaf15cba558589e9aef7fa905ded699539b407ff5b17d59b5bd7403c43e399ae"
PDF_PAGE = 6

# Panels top to bottom, with the value of each panel's highest major tick as printed on its axis.
PANELS = [
    {"panel": "a", "analyte": "ADC", "unit": "ug/mL", "top_tick": 100.0, "decades": 3},
    {"panel": "b", "analyte": "TAb", "unit": "ug/mL", "top_tick": 100.0, "decades": 2},
    {"panel": "c", "analyte": "fMMAE", "unit": "ng/mL", "top_tick": 10.0, "decades": 3},
]
ARMS = {"A": {"dose_mg_per_kg": 1.0, "rgb": (220, 41, 26)},
        "B": {"dose_mg_per_kg": 1.25, "rgb": (54, 121, 187)}}
DOSE_DAYS = [0.0, 7.0, 14.0]  # days 1, 8 and 15 of the cycle
START = -0.05  # the end of the first infusion is plotted at t = -0.0001 d: windows start here

# Conversions to nM, Huang et al.'s assumptions: antibody 150 kDa; MMAE 717.98 g/mol.
TO_NM = {"ug/mL": 1e3 / 150_000.0 * 1e3, "ng/mL": 1.0 / 717.98 * 1e3}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def refuse_unless(path, expected):
    found = sha256(path)
    if found != expected:
        raise SystemExit(f"{path}: SHA-256 {found}, the ledger has {expected}; refusing it")


# ----------------------------------------------------------------------------- pass 1: vector

NUM = r"-?\d+(?:\.\d+)?(?:e-?\d+)?"


def svg_paths(svg):
    """Every <path> as (fill, stroke, points in page coordinates)."""
    out = []
    for m in re.finditer(r"<path ([^>]*)/?>", svg):
        attrs = m.group(1)

        def get(key, attrs=attrs):
            found = re.search(key + r'="([^"]*)"', attrs)
            return found.group(1) if found else None
        pts = np.array([[float(x), float(y)] for x, y in re.findall(f"({NUM}) ({NUM})", get("d"))])
        if not len(pts):
            continue
        t = get("transform")
        if t:
            a, b, c, d, e, f = (float(v) for v in re.match(r"matrix\(([^)]*)\)", t).group(1).split(","))
            pts = pts @ np.array([[a, b], [c, d]]) + np.array([e, f])
        out.append((get("fill") or "", get("stroke") or "", pts))
    return out


def colour_of(spec):
    m = re.match(r"rgb\(([\d.]+)%, ([\d.]+)%, ([\d.]+)%\)", spec)
    return None if not m else tuple(round(float(v) * 2.55) for v in m.groups())


def nearest_arm(rgb, tolerance=40):
    for arm, info in ARMS.items():
        if rgb and max(abs(a - b) for a, b in zip(rgb, info["rgb"])) < tolerance:
            return arm
    return None


def vector_pass(pdf):
    with tempfile.TemporaryDirectory() as tmp:
        svg_file = Path(tmp) / "page.svg"
        subprocess.run(["pdftocairo", "-svg", "-f", str(PDF_PAGE), "-l", str(PDF_PAGE), str(pdf),
                        str(svg_file)], check=True)
        paths = svg_paths(svg_file.read_text())
    dark = [p for f, s, p in paths if s and colour_of(s) and max(colour_of(s)) < 40 and len(p) == 2]
    horizontal = [p for p in dark if abs(p[0, 1] - p[1, 1]) < 1e-6]
    vertical = [p for p in dark if abs(p[0, 0] - p[1, 0]) < 1e-6]
    y_axes = sorted((p for p in vertical if np.ptp(p[:, 1]) > 100), key=lambda p: p[:, 1].min())
    x_axes = sorted((p for p in horizontal if np.ptp(p[:, 0]) > 200), key=lambda p: p[0, 1])
    curves, calibrations = {}, []
    markers = [(nearest_arm(colour_of(f)), p) for f, s, p in paths
               if nearest_arm(colour_of(f)) and len(p) >= 4]
    legend_lines = [p for f, s, p in paths if nearest_arm(colour_of(s)) and len(p) == 2]
    for panel, y_axis, x_axis in zip(PANELS, y_axes, x_axes, strict=True):
        x0, top, bottom = y_axis[0, 0], y_axis[:, 1].min(), y_axis[:, 1].max()
        ticks_x = sorted(p[0, 0] for p in vertical if np.ptp(p[:, 1]) < 5 and abs(p[:, 1].min() - bottom) < 1)
        ticks_x = np.unique(np.round(ticks_x, 2))
        days = np.arange(1, len(ticks_x) + 1)
        ax, bx = np.polyfit(ticks_x, days, 1)
        # Major ticks are drawn twice (a 3.84 and a 3.65 stroke); minor ticks once.
        left = np.array([p[:, 1].mean() for p in horizontal
                         if np.ptp(p[:, 0]) < 5 and p[:, 0].max() <= x0 + 0.01 and top - 1 <= p[0, 1] <= bottom + 1])
        twice = [y for y in left if np.sum(np.abs(left - y) < 0.15) >= 2]
        majors = np.array(centres_of(sorted(twice), 0.15))
        logs = np.log10(panel["top_tick"]) - np.arange(len(majors))
        ay, by = np.polyfit(majors, logs, 1)
        calibrations.append({
            "panel": panel["panel"], "x_ticks": len(ticks_x), "y_major_ticks": len(majors),
            "day_from_pt": [float(ax), float(bx)], "log10_from_pt": [float(ay), float(by)],
            "x_residual_days": float(np.max(np.abs(np.polyval([ax, bx], ticks_x) - days))),
            "y_residual_log10": float(np.max(np.abs(np.polyval([ay, by], majors) - logs)))})
        for arm in ARMS:
            pts = []
            for a, p in markers:
                c = (p.min(0) + p.max(0)) / 2
                if a != arm or not (top - 3 <= c[1] <= bottom + 3) or c[0] < x0 - 3:
                    continue
                if any(abs(c[1] - q[0, 1]) < 0.05 and q[:, 0].min() - 0.1 <= c[0] <= q[:, 0].max() + 0.1
                       for q in legend_lines):
                    continue  # the legend's marker sits on its own line segment
                pts.append((float(np.polyval([ax, bx], c[0]) - 1.0), float(10 ** np.polyval([ay, by], c[1]))))
            curves[f"{panel['analyte']}/{arm}"] = sorted(pts)
    return curves, calibrations


# ----------------------------------------------------------------------------- pass 2: raster

def raster_pass(jpg):
    from PIL import Image
    from scipy import ndimage

    img = np.asarray(Image.open(jpg).convert("RGB")).astype(float)
    dark = img.max(axis=2) < 150  # neutral dark: the red and blue markers are excluded
    h, w = dark.shape
    # The y axes share one column, the one with the longest dark run; each panel's x axis is the
    # longest dark row at the bottom of its stretch of that column.
    col_runs = np.array([max_run(dark[:, j]) for j in range(w)])
    y_axis_col = int(np.argmax(col_runs))
    # A marker drawn over the axis interrupts it: join pieces closer than a marker's height.
    segments = []
    for a, b in runs(dark[:, y_axis_col]):
        if segments and a - segments[-1][1] < 25:
            segments[-1] = (segments[-1][0], b)
        else:
            segments.append((a, b))
    segments = [s for s in segments if s[1] - s[0] > 150]
    curves, calibrations = {}, []
    for panel, (top, bottom) in zip(PANELS, segments, strict=True):
        near = range(top, bottom)
        x_row = max(near, key=lambda r: max_run(dark[r, y_axis_col:]))
        x_rows = [r for r in near if max_run(dark[r, y_axis_col:]) > 0.9 * max_run(dark[x_row, y_axis_col:])]
        below = dark[max(x_rows) + 2: max(x_rows) + 6, y_axis_col - 1:]
        tick_cols = np.where(below.sum(axis=0) >= 4)[0] + y_axis_col - 1
        tick_x = centres(tick_cols)
        days = np.arange(1, len(tick_x) + 1)
        ax, bx = np.polyfit(tick_x, days, 1)
        # y ticks: short dark runs left of the axis, every tick in order from the top.
        left = dark[top:max(x_rows) + 2, y_axis_col - 6:y_axis_col - 2].sum(axis=1)
        tick_y = np.array(centres(np.where(left >= 3)[0] + top))
        values = []
        for k in range(panel["decades"] + 1):
            decade = panel["top_tick"] / 10 ** k
            values += [decade] if k == panel["decades"] else [decade] + [decade / 10 * m for m in range(9, 1, -1)]
        values = values[:len(tick_y)] if len(values) >= len(tick_y) else values
        logs = np.log10(values)
        n = min(len(tick_y), len(logs))
        ay, by = np.polyfit(tick_y[:n], logs[:n], 1)
        calibrations.append({
            "panel": panel["panel"], "x_ticks": len(tick_x), "y_ticks": int(n),
            "day_from_px": [float(ax), float(bx)], "log10_from_px": [float(ay), float(by)],
            "y_ticks_expected": len(values),
            "x_residual_days": float(np.max(np.abs(np.polyval([ax, bx], tick_x) - days))),
            "y_residual_log10": float(np.max(np.abs(np.polyval([ay, by], tick_y[:n]) - logs[:n])))})
        for arm, info in ARMS.items():
            colour = np.abs(img - np.array(info["rgb"])).max(axis=2) < 70
            region = np.zeros_like(colour)
            region[top - 4:max(x_rows) + 4, y_axis_col - 4:] = True
            colour &= region
            # A marker is where the colour is at least 2 px from its edge; a line is thinner.
            cores = ndimage.distance_transform_edt(colour) >= 2.0
            labels, count = ndimage.label(cores)
            grown = ndimage.grey_dilation(labels, size=(5, 5)) * colour
            pts = []
            for k in range(1, count + 1):
                ys, xs = np.where(grown == k)
                cy, cx = ys.mean(), xs.mean()
                day = np.polyval([ax, bx], cx) - 1.0
                conc = 10 ** np.polyval([ay, by], cy)
                if in_legend(panel, day, conc):
                    continue
                pts.append((float(day), float(conc), int(len(ys))))
            curves[f"{panel['analyte']}/{arm}"] = sorted(pts)
    return curves, calibrations


def in_legend(panel, day, conc):
    """The legend boxes, in axis units, read from the figure."""
    if panel["analyte"] == "fMMAE":
        return day > 14.5 and conc < 0.3
    return day > 14.5 and conc > 40


def runs(column):
    padded = np.r_[False, column, False].astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2], edges[1::2]))


def max_run(column):
    return max((b - a for a, b in runs(column)), default=0)


def centres_of(values, gap):
    groups = []
    for v in values:
        if groups and v - groups[-1][-1] <= gap:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.mean(g)) for g in groups]


def centres(indices):
    groups, out = [], []
    for i in indices:
        if groups and i - groups[-1][-1] <= 1:
            groups[-1].append(i)
        else:
            groups.append([i])
    return [float(np.mean(g)) for g in groups]


# ----------------------------------------------------------------------------- comparison

def auc(points):
    t, c = np.array(points, dtype=float).T[:2]
    return float(np.trapz(c, t))


def compare_passes(vector, raster):
    """Each vector marker is paired with the nearest raster marker within 0.3 day and 0.1 in log10;
    a raster marker paired with several vector markers is a merged blob. A vector marker with no
    raster marker that near was not found by the raster pass (hidden under the other arm's marker,
    or merged beyond the limit)."""
    rows, aucs = [], []
    for key, vpts in vector.items():
        r = np.array([p[:2] for p in raster[key]])
        owner = []
        for t, c in vpts:
            dt, dl = np.abs(r[:, 0] - t), np.abs(np.log10(r[:, 1] / c))
            ok = np.flatnonzero((dt < 0.3) & (dl < 0.1))
            owner.append(int(ok[np.argmin(dt[ok] / 0.3 + dl[ok] / 0.1)]) if len(ok) else None)
        for i, (t, c) in enumerate(vpts):
            j = owner[i]
            row = {"curve": key, "day": t, "vector": c, "raster": None}
            if j is not None:
                row.update(raster=float(r[j, 1]), raster_day=float(r[j, 0]), merged=owner.count(j),
                           log10_difference=float(np.log10(r[j, 1] / c)), day_difference=float(r[j, 0] - t))
            rows.append(row)
        for window, lo, hi in (("first dose", START, 7.0), ("doses 2 and 3", 7.0, 21.5)):
            vp = [p for p in vpts if lo <= p[0] < hi]
            rp = [p[:2] for p in raster[key] if lo <= p[0] < hi]
            a_v, a_r = auc(vp), auc(rp)
            aucs.append({"curve": key, "window": window, "vector": a_v, "raster": a_r,
                         "percent": 100 * (a_r - a_v) / a_v, "vector_points": len(vp),
                         "raster_points": len(rp)})
    return rows, aucs


def digitize(args):
    refuse_unless(args.pdf, PDF_SHA)
    refuse_unless(args.jpg, JPG_SHA)
    vector, vcal = vector_pass(args.pdf)
    raster, rcal = raster_pass(args.jpg)
    rows, aucs = compare_passes(vector, raster)
    poppler = subprocess.run(["pdftocairo", "-v"], capture_output=True, text=True).stderr.split("\n")[0]
    data = {
        "schema": "mantra.neural-published-huang-data/v1",
        "source": {
            "citation": "Takahashi S, Uemura M, Kimura T, et al. A phase I study of enfortumab vedotin in "
                        "Japanese patients with locally advanced or metastatic urothelial carcinoma. "
                        "Invest New Drugs 2020;38(4):1056-1066. doi:10.1007/s10637-019-00844-x",
            "huang_reference": 47, "pmcid": "PMC7340645", "figure": "Fig. 1 a-c",
            "licence": "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); the numbers below are "
                       "digitized from the figure and are not the authors' data",
            "pdf_sha256": PDF_SHA, "jpg_sha256": JPG_SHA, "pdf_page": PDF_PAGE},
        "design": {"arms": {a: {"dose_mg_per_kg": i["dose_mg_per_kg"]} for a, i in ARMS.items()},
                   "dose_days": DOSE_DAYS, "infusion": "30 min IV, days 1, 8 and 15 of a 28-day cycle",
                   "time": "days from the first dose; the figure's day 1 is t = 0",
                   "units": {p["analyte"]: p["unit"] for p in PANELS},
                   "to_nM": TO_NM},
        "tool": {"pdftocairo": poppler},
        "vector": {"curves": vector, "calibration": vcal},
        "raster": {"curves": {k: [p[:2] for p in v] for k, v in raster.items()},
                   "blob_pixels": {k: [p[2] for p in v] for k, v in raster.items()},
                   "calibration": rcal},
        "agreement": {"points": rows, "auc": aucs}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_bytes((json.dumps(data, indent=1) + "\n").encode())
    print(f"wrote {args.out}: {sum(map(len, vector.values()))} vector and "
          f"{sum(map(len, raster.values()))} raster markers")


# ----------------------------------------------------------------------------- networks

SELU_LAMBDA = 1.0507009873554805
SELU_ALPHA = 1.6732632423543772
WIDTH, WEIGHT_SD = 32, 0.01
IC_PER_MG_PER_KG = 70.0 / 150_000.0 * 1e6 / 3.126  # nM per mg/kg: BW 70 kg, 150 kDa, 3.126 L
DAR = 4.0
OBSERVED = {"ADC": "ADC", "TAb": "TAb", "fMMAE": "fMMAE"}  # this study has no acMMAE

# The architectures of Huang et al.'s Fig. 3. `dosed`: the states that carry the dose (factor x IC),
# `scored`: the state of each observed analyte. Latent states start at zero and are never scored.
ARCHITECTURES = {
    "separate/TAb": {"states": ["TAb", "L1", "L2", "L3"], "dosed": {"TAb": 1.0}, "scored": ["TAb"]},
    "separate/ADC": {"states": ["ADC", "L1", "L2", "L3"], "dosed": {"ADC": 1.0}, "scored": ["ADC"]},
    "separate/fMMAE": {"states": ["ADC", "fMMAE", "L1", "L2"], "dosed": {"ADC": 1.0},
                       "scored": ["fMMAE"]},
    "joint": {"states": ["TAb", "acMMAE", "fMMAE", "ADC", "L1", "L2", "L3", "L4"],
              "dosed": {"TAb": 1.0, "acMMAE": DAR, "ADC": 1.0}, "scored": ["TAb", "fMMAE", "ADC"]},
}
EPOCHS = {"smoke": {"separate": 40, "joint": 40}, "full": {"separate": 1000, "joint": 6000}}


def selu(z):
    return SELU_LAMBDA * np.where(z > 0, z, SELU_ALPHA * np.expm1(np.minimum(z, 0.0)))


def selu_slope(z):
    return SELU_LAMBDA * np.where(z > 0, 1.0, SELU_ALPHA * np.exp(np.minimum(z, 0.0)))


def softplus(x):
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


def smooth_selu(z, scale):
    """The adaptation: `lambda s softplus((z + alpha) / s) - lambda alpha`, which has SELU's two
    asymptotes (`-lambda alpha` on the left, `lambda z` on the right) and a transition of width `s`
    in preactivation units in place of SELU's exponential branch and its kink at zero."""
    return SELU_LAMBDA * scale * softplus((z + SELU_ALPHA) / scale) - SELU_LAMBDA * SELU_ALPHA


def fit_smooth_scale():
    """The transition scale, fixed before any fit: the `s` that minimizes the largest difference
    from SELU over preactivations in [-4, 4]."""
    z = np.linspace(-4, 4, 8001)
    grid = np.linspace(0.05, 2.0, 1951)
    errors = [np.max(np.abs(smooth_selu(z, s) - selu(z))) for s in grid]
    k = int(np.argmin(errors))
    return float(grid[k]), float(errors[k])


def init_weights(n, seed):
    rng = np.random.default_rng(seed)
    shapes = [(WIDTH, n), (WIDTH,), (WIDTH, WIDTH), (WIDTH,), (n, WIDTH), (n,)]
    return [rng.normal(0.0, WEIGHT_SD, sh) if len(sh) == 2 else np.zeros(sh) for sh in shapes]


def rhs(params, y, act=selu):
    """y is (batch, states); weights are output-major (out, in), as in the article's eq. 6."""
    w1, b1, w2, b2, w3, b3 = params
    return act(act(y @ w1.T + b1) @ w2.T + b2) @ w3.T + b3


def rhs_vjp(params, y, cotangent, act=selu, slope=selu_slope):
    """The value of the right-hand side and the pullback of `cotangent` to y and the weights."""
    w1, b1, w2, b2, w3, b3 = params
    z1 = y @ w1.T + b1
    h1 = act(z1)
    z2 = h1 @ w2.T + b2
    h2 = act(z2)
    gz2 = (cotangent @ w3) * slope(z2)
    gz1 = (gz2 @ w2) * slope(z1)
    grads = [gz1.T @ y, gz1.sum(0), gz2.T @ h1, gz2.sum(0), cotangent.T @ h2, cotangent.sum(0)]
    return gz1 @ w1, grads


def rk4_forward(params, y0, grid, act=selu):
    """Fixed-step RK4 over `grid`; keeps every stage for the reverse pass."""
    ys, stages = [y0], []
    y = y0
    for h in np.diff(grid):
        k1 = rhs(params, y, act)
        k2 = rhs(params, y + h / 2 * k1, act)
        k3 = rhs(params, y + h / 2 * k2, act)
        k4 = rhs(params, y + h * k3, act)
        stages.append((y, k1, k2, k3))
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        ys.append(y)
    return np.array(ys), stages


def rk4_backward(params, grid, stages, cot_states, act=selu, slope=selu_slope):
    """The reverse pass of `rk4_forward`: `cot_states[i]` is dL/dy at grid point i."""
    grads = [np.zeros_like(p) for p in params]
    lam = cot_states[-1].copy()
    for i in range(len(stages) - 1, -1, -1):
        h = grid[i + 1] - grid[i]
        y, k1, k2, k3 = stages[i]
        gk4 = lam * h / 6
        gy, g = rhs_vjp(params, y + h * k3, gk4, act, slope)
        acc_y = lam + gy
        gk3 = lam * h / 3 + gy * h
        add(grads, g)
        gy, g = rhs_vjp(params, y + h / 2 * k2, gk3, act, slope)
        acc_y += gy
        gk2 = lam * h / 3 + gy * h / 2
        add(grads, g)
        gy, g = rhs_vjp(params, y + h / 2 * k1, gk2, act, slope)
        acc_y += gy
        gk1 = lam * h / 6 + gy * h / 2
        add(grads, g)
        gy, g = rhs_vjp(params, y, gk1, act, slope)
        acc_y += gy
        add(grads, g)
        lam = acc_y + cot_states[i]
    return grads


def add(total, part):
    for t, p in zip(total, part, strict=True):
        t += p


def initial_state(arch, dose):
    spec = ARCHITECTURES[arch]
    return np.array([spec["dosed"].get(s, 0.0) * IC_PER_MG_PER_KG * dose for s in spec["states"]])


def observed_nm(data, analyte, arm, lo, hi):
    unit = data["design"]["units"][analyte]
    pts = [(t, c * TO_NM[unit]) for t, c in data["vector"]["curves"][f"{analyte}/{arm}"] if lo <= t < hi]
    return np.array(pts)


def training_set(data, arch):
    """Each arm's first-dose records (t < 7 d) of the scored analytes, and the eq. 7 sequences:
    the prefixes with t <= 21/k, k = 1..10 (the article's augmentation)."""
    spec, sets = ARCHITECTURES[arch], []
    for arm, info in data["design"]["arms"].items():
        curves = {s: np.c_[np.maximum(c[:, 0], 0.0), c[:, 1]] for s, c in
                  ((s, observed_nm(data, s, arm, START, 7.0)) for s in spec["scored"])}
        sets.append({"arm": arm, "dose": info["dose_mg_per_kg"], "curves": curves})
    return sets


def time_grid(times, step):
    grid = [0.0]
    for t in sorted(set(float(x) for x in times)):
        if t <= grid[-1] + 1e-12:
            continue
        n = max(1, int(np.ceil((t - grid[-1]) / step)))
        grid += list(np.linspace(grid[-1], t, n + 1)[1:])
    return np.array(grid)


def loss_and_grad(params, arch, sets, step, floor=0.1, lambda_data=10.0, lambda_temporal=1.0,
                  act=selu, slope=selu_slope):
    """Eq. 7 of the article: data and temporal terms weighted 10 and 1, each squared difference
    divided by the prediction, each dose level's terms by `dose x count`. A prediction below
    `floor` x the observation is replaced by that floor in the divisor (declared here; the article
    does not say how it handles a prediction near zero)."""
    spec = ARCHITECTURES[arch]
    index = {s: spec["states"].index(s) for s in spec["scored"]}
    total, grads = 0.0, [np.zeros_like(p) for p in params]
    for st in sets:
        times = np.unique(np.concatenate([c[:, 0] for c in st["curves"].values()]))
        grid = time_grid(times, step)
        ys, stages = rk4_forward(params, initial_state(arch, st["dose"])[None, :], grid, act)
        cot = np.zeros_like(ys)
        terms = []
        for s, curve in st["curves"].items():
            at = np.searchsorted(grid, curve[:, 0] - 1e-12)
            for k in range(1, 11):
                keep = curve[:, 0] <= 21.0 / k + 1e-12
                if keep.sum() == 0:
                    continue
                terms.append((s, at[keep], curve[keep, 1]))
        n_data = sum(len(t[1]) for t in terms)
        n_delta = sum(max(len(t[1]) - 1, 0) for t in terms)
        for s, at, obs in terms:
            pred = ys[at, 0, index[s]]
            div = np.maximum(pred, floor * obs)
            live = pred >= floor * obs
            r = obs - pred
            wd = lambda_data / (st["dose"] * n_data)
            total += wd * np.sum(r ** 2 / div)
            g = wd * (-2 * r / div - np.where(live, r ** 2 / div ** 2, 0.0))
            np.add.at(cot[:, 0, index[s]], at, g)
            if len(at) > 1:
                wt = lambda_temporal / (st["dose"] * n_delta)
                dr = np.diff(obs) - np.diff(pred)
                d0 = div[:-1]
                total += wt * np.sum(dr ** 2 / d0)
                gd = wt * 2 * dr / d0  # d/d(pred[t]) of (dr)^2/div, with dr = dObs - (p[t+1]-p[t])
                np.add.at(cot[:, 0, index[s]], at[:-1], gd - wt * np.where(live[:-1], dr ** 2 / d0 ** 2, 0.0))
                np.add.at(cot[:, 0, index[s]], at[1:], -gd)
        add(grads, rk4_backward(params, grid, stages, cot, act, slope))
    return total, grads


def adam_fit(params, arch, sets, epochs, step, lr=5e-4, weight_decay=1e-8):
    """Adam as in torch.optim.Adam (weight decay added to the gradient), one full batch per epoch."""
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    history = []
    for epoch in range(1, epochs + 1):
        loss, grads = loss_and_grad(params, arch, sets, step)
        if not np.isfinite(loss):
            history.append(float(loss))
            break
        history.append(float(loss))
        for p, g, mi, vi in zip(params, grads, m, v, strict=True):
            g = g + weight_decay * p
            mi *= 0.9
            mi += 0.1 * g
            vi *= 0.999
            vi += 0.001 * g * g
            p -= lr * (mi / (1 - 0.9 ** epoch)) / (np.sqrt(vi / (1 - 0.999 ** epoch)) + 1e-8)
    return params, history


def solve(params, arch, dose, times, act=selu, rtol=1e-9, atol=1e-9):
    """The article's repeat dosing: at each dose the dose-carrying states gain the dose and every
    latent state is reset to zero, then the solve restarts. A tight adaptive solver (DOP853)."""
    from scipy.integrate import solve_ivp
    spec = ARCHITECTURES[arch]
    latent = np.array([s.startswith("L") for s in spec["states"]])
    times = np.maximum(np.asarray(times, dtype=float), 0.0)
    out = np.full((len(times), len(spec["states"])), np.nan)
    y = initial_state(arch, dose)
    edges = DOSE_DAYS[1:] + [np.inf]
    start = 0.0
    for k, end in enumerate(edges):
        here = (times >= start) & (times < end)
        last = min(end, max(times.max(), start)) if np.isfinite(end) else max(times.max(), start)
        sol = solve_ivp(lambda t, x: rhs(params, x[None, :], act)[0], (start, max(last, start + 1e-9)), y,
                        method="DOP853", rtol=rtol, atol=atol, dense_output=True)
        if not sol.success:
            raise RuntimeError(sol.message)
        if here.any():
            out[here] = sol.sol(times[here]).T
        if not np.isfinite(end):
            break
        y = sol.sol(end)
        y = np.where(latent, 0.0, y) + initial_state(arch, dose)
        start = end
    return out


# ----------------------------------------------------------------------------- scoring

def percent_error(p, o):
    """The article's eq. 9: 100 (P - O) / min(P, O); undefined unless both AUCs are positive."""
    if not (p > 0 and o > 0):
        return None
    return 100.0 * (p - o) / min(p, o)


def metric_checks():
    return {"doubling": percent_error(2.0, 1.0), "halving": percent_error(0.5, 1.0),
            "zero_prediction": percent_error(0.0, 1.0), "negative_prediction": percent_error(-1.0, 1.0)}


def score(params, arch, data, act=selu):
    spec, rows = ARCHITECTURES[arch], []
    for arm, info in data["design"]["arms"].items():
        for s in spec["scored"]:
            for window, lo, hi in (("first dose (fitted)", START, 7.0), ("doses 2 and 3 (held out)", 7.0, 99.0)):
                obs = observed_nm(data, s, arm, lo, hi)
                pred = solve(params, arch, info["dose_mg_per_kg"], obs[:, 0], act)[:, spec["states"].index(s)]
                o, p = float(np.trapz(obs[:, 1], obs[:, 0])), float(np.trapz(pred, obs[:, 0]))
                rows.append({"architecture": arch, "arm": arm, "analyte": s, "window": window,
                             "records": len(obs), "observed_auc": o, "predicted_auc": p,
                             "percent_error": percent_error(p, o),
                             "negative_predictions": int(np.sum(pred <= 0))})
    return rows


# ----------------------------------------------------------------------------- MANTRA

def folded_layers(params, scale):
    """The smooth network as MANTRA dense layers: `softplus` hidden units and an identity output.
    With g(z) = c softplus((z - z0) / s) + d, c = lambda s, z0 = -alpha, d = -lambda alpha, each
    affine map folds into the next layer's weights and bias, exactly."""
    w1, b1, w2, b2, w3, b3 = params
    c, z0, d = SELU_LAMBDA * scale, -SELU_ALPHA, -SELU_LAMBDA * SELU_ALPHA
    l1 = (w1 / scale, (b1 - z0) / scale)
    l2 = (c * w2 / scale, (b2 + d * w2.sum(1) - z0) / scale)
    l3 = (c * w3, b3 + d * w3.sum(1))
    return [l1, l2, l3]


def folded_rhs(layers, y):
    (a1, c1), (a2, c2), (a3, c3) = layers
    return softplus(softplus(y @ a1.T + c1) @ a2.T + c2) @ a3.T + c3


def dense_network(params, scale):
    n = len(params[-1])
    parameters, layers = [], []
    for li, (a, c) in enumerate(folded_layers(params, scale), start=1):
        def slot(name, value):
            parameters.append({"id": name, "value": float(value), "unit": {"symbol": "1"},
                               "domain": "real", "role": "structural"})
            return {"parameter": name}
        layers.append({"kind": "dense", "width": a.shape[0], "activation": "softplus" if li < 3 else "identity",
                       "weights": [slot(f"N_L{li}_W{j}_{k}", a[j, k]) for j in range(a.shape[0])
                                   for k in range(a.shape[1])],
                       "bias": [slot(f"N_L{li}_B{j}", c[j]) for j in range(a.shape[0])]})
    network = {"id": "N", "inputs": [{"id": f"X{k}", "unit": {"symbol": "1"}, "center": 0.0, "scale": 1.0}
                                     for k in range(n)],
               "layers": layers,
               "outputs": [{"id": f"D{k}", "unit": {"symbol": "1"}, "transform": "identity",
                            "offset": 0.0, "scale": 1.0} for k in range(n)]}
    return parameters, network


def mantra_package(params, arch, scale):
    """The physical state is its continuous displacement plus a multiple of cumulative dose.
    Thus a single bolus increments all dose-carrying states, including DAR x dose for acMMAE.
    """
    spec = ARCHITECTURES[arch]
    parameters, network = dense_network(params, scale)
    states = spec["states"]
    names = ["S_" + s for s in states]
    cumulative = {"op": "divide", "numerator": {"op": "state", "id": "DOSE"},
                  "denominator": {"op": "individual", "id": "ONE_MG_PER_KG"}}
    inputs = []
    for name, state in zip(names, states, strict=True):
        x = {"op": "state", "id": name}
        if state in spec["dosed"]:
            gain = spec["dosed"][state] * IC_PER_MG_PER_KG
            x = {"op": "add", "args": [x, {"op": "multiply", "args": [
                {"op": "constant", "value": gain}, cumulative]}]}
        inputs.append(x)
    derivatives = [{"op": "network", "network": "N", "output": f"D{i}", "inputs": inputs}
                   for i in range(len(states))]
    derivatives.append({"op": "constant", "value": 0.0})
    model = {"id": "huang-" + arch.replace("/", "-"), "parameters": parameters + [
        {"id": "SIGMA_" + s, "value": 1.0, "unit": {"symbol": "1"}, "domain": "nonnegative",
         "role": "residual"} for s in spec["scored"]], "random_effects": [], "networks": [network],
        "individual_parameters": [{"id": "ONE_MG_PER_KG", "unit": {"symbol": "mg/kg"},
                                   "expression": {"op": "constant", "value": 1.0}}],
        "components": [{"kind": "generic_ode", "id": "PK", "compartments": names + ["DOSE"],
                        "state_units": {"DOSE": {"symbol": "mg/kg"}}, "derivatives": derivatives,
                        "dosing": {"mode": "routes", "iv": {"compartment": "DOSE"}}}],
        "interface": {"outputs": [{"id": "Y_" + s, "expression": inputs[states.index(s)]}
                                  for s in spec["scored"]]},
        "endpoints": [{"id": s, "component": "PK", "prediction": {"output": {"id": "Y_" + s}},
                       "likelihood": {"kind": "additive_normal", "sigma_add": "SIGMA_" + s}}
                      for s in spec["scored"]]}
    return {"schema_version": "mantra.model-package/v1alpha5", "data_bindings": [], "extensions": {},
            "capability_requirements": ["pk.generic_ode", "route.iv_bolus", "model.neural_network"],
            "scientific_model": model}


def mantra_events(dose, times, arch):
    records = [{"subject": "1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
                "administration": "iv", "amount": float(dose)}]
    for t in times:
        for i, endpoint in enumerate(ARCHITECTURES[arch]["scored"]):
            records.append({"subject": "1", "time": float(t), "order": i + 1, "source_row": len(records),
                            "kind": "missing_observation", "endpoint": endpoint})
    return {"schema_version": "mantra.events/v1alpha5",
            "units": {"time": "d", "amount": "mg/kg", "concentration": "nmol/L"}, "records": records}


def mantra_simulate(binary, params, arch, scale, dose, times):
    with tempfile.TemporaryDirectory() as tmp:
        model, events = Path(tmp) / "model.json", Path(tmp) / "events.json"
        model.write_bytes(json.dumps(mantra_package(params, arch, scale)).encode())
        events.write_bytes(json.dumps(mantra_events(dose, times, arch)).encode())
        env = dict(os.environ, RAYON_NUM_THREADS="1")
        run = subprocess.run([binary, "simulate", str(model), str(events)], capture_output=True, text=True,
                             env=env)
    if run.returncode != 0:
        return None, run.stderr.strip()[-2000:]
    return json.loads(run.stdout), None


# ----------------------------------------------------------------------------- run

SEED = 20261222
STEP = 0.05  # days, the fixed RK4 step of the fit
TABLE_2 = {  # Takahashi et al. Table 2, AUC7d (mean of individual NCA): Day 1 and Day 15
    "ADC/A": (29.2, 32.9), "ADC/B": (30.6, 30.8), "TAb/A": (67.8, 92.7), "TAb/B": (69.2, 84.9),
    "fMMAE/A": (5.5, 10.7), "fMMAE/B": (8.9, 63.7)}


def relative(a, b):
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def digitization_summary(data):
    rows = data["agreement"]["points"]
    paired = [r for r in rows if r["raster"] is not None]
    single = [r for r in paired if r["merged"] == 1]
    per_curve = []
    for key, pts in data["vector"]["curves"].items():
        mine = [r for r in rows if r["curve"] == key]
        found = [r for r in mine if r["raster"] is not None]
        one = [r for r in found if r["merged"] == 1]
        first = [p for p in pts if p[0] < 7.0]
        third = [p for p in pts if p[0] >= 14.0]
        dose15 = [(p[0], p[1]) for p in third if p[0] <= 21.05]
        aucs = {a["window"]: a for a in data["agreement"]["auc"] if a["curve"] == key}
        per_curve.append({
            "curve": key, "vector_points": len(pts), "raster_found": len(found), "raster_single": len(one),
            "median_abs_percent": float(np.median([100 * abs(10 ** r["log10_difference"] - 1) for r in one]))
            if one else None,
            "max_abs_percent": float(np.max([100 * abs(10 ** r["log10_difference"] - 1) for r in one]))
            if one else None,
            "auc_first_dose_percent": aucs["first dose"]["percent"],
            "auc_later_percent": aucs["doses 2 and 3"]["percent"],
            "auc_0_7_vector": auc(first), "auc_14_21_vector": auc(dose15),
            "table_2_day_1": TABLE_2[key][0], "table_2_day_15": TABLE_2[key][1]})
    lds = np.array([r["log10_difference"] for r in single])
    return {"vector_markers": len(rows), "raster_paired": len(paired), "raster_single": len(single),
            "single_median_abs_percent": float(np.median(100 * np.abs(10 ** lds - 1))),
            "single_max_abs_percent": float(np.max(100 * np.abs(10 ** lds - 1))),
            "single_max_abs_day": float(np.max([abs(r["day_difference"]) for r in single])),
            "per_curve": per_curve}


def network_checks(params, arch, scale, data, binary):
    """Right-hand side and trajectory: exact SELU against the smooth adaptation, the folded dense
    form against the smooth one, and MANTRA's solve of the folded form against an independent one."""
    spec, out = ARCHITECTURES[arch], {}
    dose = data["design"]["arms"]["B"]["dose_mg_per_kg"]
    t = np.linspace(0.0, 21.0, 211)
    exact = solve(params, arch, dose, t)
    smooth = solve(params, arch, dose, t, act=lambda z: smooth_selu(z, scale))
    f_exact = rhs(params, exact)
    f_smooth = rhs(params, exact, lambda z: smooth_selu(z, scale))
    f_folded = folded_rhs(folded_layers(params, scale), exact)
    scored = [spec["states"].index(x) for x in spec["scored"]]
    out["rhs_smooth_vs_exact_relative"] = relative(f_smooth, f_exact)
    out["rhs_folded_vs_smooth_relative"] = relative(f_folded, f_smooth)
    out["trajectory_smooth_vs_exact_relative"] = relative(smooth[:, scored], exact[:, scored])
    first = t[(t > 0) & (t < 7.0)]
    grid = time_grid(first, STEP)
    ys, _ = rk4_forward(params, initial_state(arch, dose)[None, :], grid)
    at = np.searchsorted(grid, first - 1e-12)
    out["rk4_vs_dop853_relative"] = relative(ys[at, 0][:, scored], exact[(t > 0) & (t < 7.0)][:, scored])
    out["mantra"] = None
    if binary:
        sim, err = mantra_simulate(binary, params, arch, scale, dose, first)
        if sim is None:
            out["mantra"] = {"error": err}
        else:
            by_row = sorted(sim, key=lambda r: r["source_row"])
            pred = np.array([r["prediction"] for r in by_row]).reshape(len(first), len(scored))
            ref = solve(params, arch, dose, first, act=lambda z: smooth_selu(z, scale))[:, scored]
            out["mantra"] = {"records": len(sim), "vs_numpy_smooth_relative": relative(pred, ref),
                             "max_abs_nM": float(np.max(np.abs(pred - ref)))}
    return out


def structure_checks(params, data):
    """Free MMAE starts at zero and its derivative at t = 0 comes from the dose-carrying state."""
    arch = "separate/fMMAE"
    k = ARCHITECTURES[arch]["states"].index("fMMAE")
    y_dose = initial_state(arch, 1.0)
    y_none = initial_state(arch, 0.0)
    return {"fMMAE_initial_nM": float(y_dose[k]),
            "dose_state_initial_nM_per_mg_per_kg": float(y_dose[0]),
            "dfMMAE_dt_at_dose_1": float(rhs(params, y_dose[None, :])[0, k]),
            "dfMMAE_dt_at_dose_0": float(rhs(params, y_none[None, :])[0, k]),
            "fMMAE_day_3_at_dose_0": float(solve(params, arch, 0.0, [3.0])[0, k]),
            "fMMAE_day_3_at_dose_1": float(solve(params, arch, 1.0, [3.0])[0, k])}


def run(args):
    import time
    from evidence_tier import report_path, asset_path
    data = json.loads(Path(args.data).read_text())
    scale, scale_error = fit_smooth_scale()
    report = {"schema": "mantra.neural-published-huang/v1", "issue": 448, "mode": args.mode,
              "data": Path(args.data).name, "data_sha256": sha256(args.data),
              "law": "study-level mean curves; no random effect, no individual record",
              "digitization": digitization_summary(data),
              "metric_checks": metric_checks(),
              "settings": {"seed": SEED, "rk4_step_days": STEP, "epochs": EPOCHS[args.mode],
                           "adam": {"lr": 5e-4, "weight_decay": 1e-8, "betas": [0.9, 0.999]},
                           "loss": "eq. 7, lambda_data 10, lambda_temporal 1, divisor floor 0.1 x observation",
                           "augmentation": "prefixes t <= 21/k, k = 1..10",
                           "checkpoint": "last epoch (no validation set: two curves)",
                           "fit_records": "t < 7 d (first dose)", "held_out": "t >= 7 d (doses 2 and 3)",
                           "smooth_scale": scale, "smooth_max_difference_on_minus4_4": scale_error,
                           "threads": 1},
              "fits": []}
    curves = {}
    for i, arch in enumerate(ARCHITECTURES):
        n = len(ARCHITECTURES[arch]["states"])
        params = init_weights(n, SEED + i)
        entry = {"architecture": arch, "states": ARCHITECTURES[arch]["states"],
                 "weights": int(sum(p.size for p in params)),
                 "at_initialization": network_checks(params, arch, scale, data, args.mantra)}
        sets = training_set(data, arch)
        epochs = EPOCHS[args.mode]["joint" if arch == "joint" else "separate"]
        start = time.time()
        params, history = adam_fit(params, arch, sets, epochs, STEP)
        entry["seconds"] = time.time() - start
        entry["loss"] = {"first": history[0], "last": history[-1], "epochs_run": len(history),
                         "finite": bool(np.isfinite(history[-1]))}
        entry["after_fit"] = network_checks(params, arch, scale, data, args.mantra)
        entry["scores"] = score(params, arch, data)
        entry["scores_smooth"] = score(params, arch, data, act=lambda z: smooth_selu(z, scale))
        if arch == "separate/fMMAE":
            report["structure"] = structure_checks(params, data)
        t = np.linspace(0.0, 21.0, 421)
        curves[arch] = {arm: solve(params, arch, info["dose_mg_per_kg"], t) for arm, info in
                        data["design"]["arms"].items()}
        report["fits"].append(entry)
        print(f"{arch}: loss {history[0]:.4g} -> {history[-1]:.4g} in {entry['seconds']:.0f} s", flush=True)
    report["summary"] = summarize(report)
    path = report_path(LAYER / "reports", "neural_published_huang", args.mode)
    path.write_bytes((json.dumps(report, indent=1, default=float) + "\n").encode())
    figure(data, curves, asset_path(LAYER / "assets", "huang_arm_d_curves", "png", args.mode))
    print(f"wrote {path}")


def summarize(report):
    rows = []
    for fit in report["fits"]:
        for window in ("first dose (fitted)", "doses 2 and 3 (held out)"):
            sc = [r for r in fit["scores"] if r["window"] == window]
            pe = [r["percent_error"] for r in sc if r["percent_error"] is not None]
            rows.append({"architecture": fit["architecture"], "window": window, "curves": len(sc),
                         "undefined": len(sc) - len(pe),
                         "mean_signed": float(np.mean(pe)) if pe else None,
                         "mean_absolute": float(np.mean(np.abs(pe))) if pe else None})
    return rows


def figure(data, curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style as ds
    from matplotlib.lines import Line2D
    ds.use()
    analytes = ["ADC", "TAb", "fMMAE"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    t = np.linspace(0.0, 21.0, 421)
    styles = {"separate": (ds.TEAL, "-"), "joint": (ds.ORANGE, "--")}
    for row, (arm, info) in enumerate(data["design"]["arms"].items()):
        for col, analyte in enumerate(analytes):
            ax = axes[row, col]
            obs = observed_nm(data, analyte, arm, START, 99.0)
            fitted = obs[:, 0] < 7.0
            ax.scatter(obs[fitted, 0], obs[fitted, 1], s=22, color=ds.TEXT_LIGHT, zorder=3)
            ax.scatter(obs[~fitted, 0], obs[~fitted, 1], s=22, facecolors="none", edgecolors=ds.TEXT_LIGHT,
                       zorder=3)
            sep = curves[f"separate/{analyte}"][arm][:, ARCHITECTURES[f"separate/{analyte}"]["states"].index(analyte)]
            joint = curves["joint"][arm][:, ARCHITECTURES["joint"]["states"].index(analyte)]
            for name, y in (("separate", sep), ("joint", joint)):
                colour, ls = styles[name]
                ax.plot(t, np.where(y > 0, y, np.nan), color=colour, linestyle=ls, linewidth=1.6)
            ax.axvline(7.0, color=ds.TEXT_MUTED, linestyle=":", linewidth=1)
            ax.set_yscale("log")
            ax.set_title(f"{analyte}, {info['dose_mg_per_kg']} mg/kg (arm {arm})")
            if col == 0:
                ax.set_ylabel("Concentration (nM)")
            if row == 1:
                ax.set_xlabel("Days from the first dose")
            ax.grid(True)
    handles = [Line2D([], [], marker="o", linestyle="", color=ds.TEXT_LIGHT, label="Digitized mean, fitted (first dose)"),
               Line2D([], [], marker="o", linestyle="", markerfacecolor="none", color=ds.TEXT_LIGHT,
                      label="Digitized mean, held out (doses 2 and 3)"),
               Line2D([], [], color=ds.TEAL, label="Separate networks (exact SELU, NumPy)"),
               Line2D([], [], color=ds.ORANGE, linestyle="--", label="Joint 8-state network (exact SELU, NumPy)"),
               Line2D([], [], color=ds.TEXT_MUTED, linestyle=":", label="Second dose (end of the fitted records)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True)
    fig.suptitle("Arm D pilot: Takahashi et al. 2020, Fig. 1 (enfortumab vedotin, doses on days 0, 7 and 14)")
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def render(check):
    """Render the arm D tables from the full three-way comparison."""
    from readme_blocks import render as render_blocks
    report = json.loads((LAYER / "reports/huang_training.json").read_text())
    if report["mode"] != "full" or report["data_sha256"] != sha256(LAYER / "data/huang_takahashi2020_fig1.json"):
        raise ValueError("expected full Huang comparison on the recorded data")
    cli = ["| Network | Means | Iterations | Converged | Initial NLL | NLL at 50 | Final NLL | Failed arms |",
           "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    training = ["| Network | Epochs | Custom Rust final loss | NumPy final loss |",
                "| --- | ---: | ---: | ---: |"]
    held = ["| Network | Analyte | Arm | mantra fit | Custom Rust | NumPy |",
            "| --- | --- | --- | ---: | ---: | ---: |"]
    for arch, spec in ARCHITECTURES.items():
        fit = report["fits"][arch]
        name = arch.split("/")[-1] if arch != "joint" else "Joint"
        c, t = fit["cli_fit"], fit["training"]
        if c["objective_name"] != "FixedEffectsLikelihood":
            raise ValueError(c["objective_name"])
        at_50 = f"{c['accepted_nll'][49]:.3f}" if len(c["accepted_nll"]) >= 50 else "—"
        cli.append(f"| {name} | {c['aggregate_records']} | {c['iterations']} | {'yes' if c['converged'] else 'no'} | "
                   f"{c['initial_nll']:.3f} | {at_50} | {c['objective']:.3f} | {c['failed_arms']} of {c['arms']} |")
        training.append(f"| {name} | {t['epochs']:,} | {t['final']:.3f} | {t['numpy_final']:.3f} |")
        for analyte in spec["scored"]:
            for arm in ARMS:
                cells = ["Joint" if arch == "joint" else "Separate", analyte, arm]
                for method in ("cli", "custom", "numpy"):
                    row, = [r for r in fit["scores"] if r["window"] == "held_out" and r["arm"] == arm
                            and r["analyte"] == analyte and r["trainer"] == method]
                    pe = row["percent_error"]
                    label = "undefined" if pe is None else f"{pe:+.1f}%"
                    cells.append(f"{label} ({row['nonpositive']}/{row['records']})")
                held.append("| " + " | ".join(cells) + " |")
    blocks = {k: "\n".join(v) for k, v in (("cli", cli), ("training", training), ("held", held))}
    render_blocks(LAYER / "huang-training.md", blocks, check,
                  "python3 validation/scripts/neural_published_huang.py render")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("digitize")
    d.add_argument("--pdf", required=True)
    d.add_argument("--jpg", required=True)
    d.add_argument("--out", default=str(LAYER / "data" / "huang_takahashi2020_fig1.json"))
    r = sub.add_parser("run")
    from evidence_tier import add_mode_argument
    add_mode_argument(r)
    r.add_argument("--data", default=str(LAYER / "data" / "huang_takahashi2020_fig1.json"))
    r.add_argument("--mantra", default=None, help="a mantra binary, for the solve of the smooth form")
    sub.add_parser("render").add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.command == "digitize":
        digitize(args)
    elif args.command == "run":
        run(args)
    else:
        render(args.check)


if __name__ == "__main__":
    main()
