#!/usr/bin/env python3
"""The 3-D surface evidence of issue #361 (`validation/surfaces/README.md`).

Writes the analytical fixtures (`validation/surfaces/fixtures/*.surface.json`), builds every scene
of them with the production builder (the `surface_evidence` example, `mantra_plot::surface`),
renders each through `mantra plot render`, and holds the drawing to an oracle written here with
NumPy that shares no code with the renderer:

- **Projection.** From each figure's own tables, scales and scene, the oracle maps every grid vertex
  into the box (each axis's transform, its declared limits or the values' unpadded range, reversed
  where declared) and projects it through the declared camera (orthographic, or perspective from the
  declared distance). Every vertex of every whole triangle the SVG wrote must be that projection
  under one scale and offset, fitted by least squares over all of them, to within 0.01 px.
- **Visibility.** At a lattice of page points, of every drawn triangle that covers the point the one
  painted last must be the one nearest the eye, its depth from the oracle's own projection (linear
  on the page for an orthographic camera, its reciprocal for a perspective one).
- **Colour.** Each triangle's fill must be the declared palette's colour at the mean of its vertices'
  transformed values, computed here from the theme's stops; PNG pixels sampled well inside the
  triangle painted on top must be that colour.
- **Holes and clipping.** The cells drawn must be exactly those whose four vertices have a height the
  z scale can place, and the record's counts of triangles cut and dropped by declared limits must be
  the oracle's own classification of each triangle against the box.

It reads two real artifacts the same way: a held-at-anchor `LaplaceContinuous` exploration over a
15 x 15 tensor grid (the frozen bundle `fixtures/objective.bundle`, held to a run of its request
now), and a decision report of dose amount x dosing interval x a second group's dose, enumerated with
its declared grid (run here by `mantra design`). Writes `validation/surfaces/reports/surfaces.json`,
the figures and the gallery, and fails on any claim the run does not hold.

    python3 validation/scripts/surfaces_evidence.py [ROOT] [--binary <path>] [--example <path>]
"""

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

DPI = 192.0
SCALE = DPI / 96.0
GALLERY = [
    "paraboloid.orthographic", "saddle.perspective", "ellipsoid.below", "clipped.limits",
    "axes.log_reversed", "holes.orthographic", "real.objective", "real.objective_top_down",
    "real.decision",
]


def run(binary, *args, cwd=None):
    completed = subprocess.run([str(binary), *[str(a) for a in args]], capture_output=True, cwd=cwd)
    if completed.returncode != 0:
        raise SystemExit(f"{binary} {' '.join(str(a) for a in args)}: {completed.stderr.decode().strip()}")
    return completed.stdout.decode()


# ---- fixtures ----------------------------------------------------------------------------------


def lin(a, b, n):
    return [a + (b - a) * k / (n - 1) for k in range(n)]


def samples(xs, ys, f):
    out = []
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            value = f(x, y)
            sample = {"id": f"p{j:02d}_{i:02d}", "x": x, "y": y}
            if isinstance(value, dict):
                sample.update(value)
            elif value is None:
                sample["state"] = "missing"
            else:
                sample["z"] = value
            out.append(sample)
    return out


def axis(label, transform="linear", reverse=False, limits=None, unit=None):
    out = {"label": label, "transform": transform, "reverse": reverse}
    if limits is not None:
        out["limits"] = limits
    if unit is not None:
        out["unit"] = unit
    return out


def camera(azimuth, elevation, distance=None, roll=0.0):
    out = {"azimuth_deg": azimuth, "elevation_deg": elevation, "roll_deg": roll}
    if distance is not None:
        out["distance"] = distance
    return out


def fixtures():
    out = []
    g = lin(-1.0, 1.0, 13)
    out.append({
        "name": "plane", "title": "A tilted plane", "quantity": "plane", "objective": None,
        "description": "z = 0.5 x - 0.3 y: no part hides another from above; every vertex on one projection",
        "x": axis("x"), "y": axis("y"), "z": axis("z"),
        "samples": samples(g, g, lambda x, y: 0.5 * x - 0.3 * y),
        "views": [{"id": "plane.orthographic", "camera": camera(-60, 30)},
                  {"id": "plane.rolled", "camera": camera(40, 20, roll=15.0)}],
    })
    out.append({
        "name": "paraboloid", "title": "A paraboloid bowl", "quantity": "bowl", "objective": None,
        "description": "z = x^2 + y^2 / 2: the near rim hides the bowl's floor from low cameras",
        "x": axis("x"), "y": axis("y"), "z": axis("z"),
        "samples": samples(g, g, lambda x, y: x * x + 0.5 * y * y),
        "views": [{"id": "paraboloid.orthographic", "camera": camera(-60, 30), "mesh_lines": True},
                  {"id": "paraboloid.low", "camera": camera(120, 8)},
                  {"id": "paraboloid.perspective", "camera": camera(-150, 25, distance=1.6)}],
    })
    sg = lin(-1.0, 1.0, 15)
    out.append({
        "name": "saddle", "title": "A saddle with a fold", "quantity": "saddle", "objective": None,
        "description": "z = x^2 - y^2 + 0.3 sin 3x: ridges fold over valleys from every quadrant of azimuth",
        "x": axis("x"), "y": axis("y"), "z": axis("z"),
        "samples": samples(sg, sg, lambda x, y: x * x - y * y + 0.3 * math.sin(3.0 * x)),
        "views": [{"id": f"saddle.azimuth_{a}", "camera": camera(a, 35)} for a in (-150, -60, 30, 120)]
        + [{"id": "saddle.perspective", "camera": camera(-40, 20, distance=1.3)},
           {"id": "saddle.perspective_far", "camera": camera(65, 50, distance=4.0)}],
    })

    def cap(x, y):
        r = x * x + y * y
        if r > 1.0:
            return {"state": "out_of_bounds", "reason": "outside the unit disc"}
        return math.sqrt(1.0 - r)
    out.append({
        "name": "ellipsoid", "title": "A spherical cap on a disc", "quantity": "cap", "objective": None,
        "description": "z = sqrt(1 - x^2 - y^2) inside the disc; outside it every sample is out of bounds, so the cells around the rim are holes",
        "x": axis("x"), "y": axis("y"), "z": axis("z"),
        "samples": samples(lin(-1.1, 1.1, 17), lin(-1.1, 1.1, 17), cap),
        "views": [{"id": "ellipsoid.above", "camera": camera(-60, 35)},
                  {"id": "ellipsoid.below", "camera": camera(30, -30)}],
    })
    out.append({
        "name": "clipped", "title": "A bowl cut by declared limits", "quantity": "bowl", "objective": None,
        "description": "z = x^2 + y^2 drawn with x limited to [-0.5, 1] and z to [0, 1]: triangles outside are dropped and those across a limit cut, in 3-D, before projection",
        "x": axis("x", limits=[-0.5, 1.0]), "y": axis("y"), "z": axis("z", limits=[0.0, 1.0]),
        "samples": samples(g, g, lambda x, y: x * x + y * y),
        "views": [{"id": "clipped.limits", "camera": camera(-60, 30)},
                  {"id": "clipped.perspective", "camera": camera(130, 25, distance=2.0)}],
    })
    logs = [10 ** (k / 4) for k in range(13)]
    out.append({
        "name": "axes", "title": "Log, reversed and nonuniform axes", "quantity": "response", "objective": None,
        "description": "x on a log scale over three decades, y reversed with nonuniform spacing, z on a log scale: the box is the transformed domains",
        "x": axis("dose", transform="log10", unit="mg"),
        "y": axis("time", reverse=True, unit="h"),
        "z": axis("response", transform="log10"),
        "samples": samples(logs, [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0],
                           lambda x, y: 1.0 + x * math.exp(-0.15 * y)),
        "views": [{"id": "axes.log_reversed", "camera": camera(-50, 30)},
                  {"id": "axes.perspective", "camera": camera(140, 35, distance=2.2)}],
    })
    out.append({
        "name": "units", "title": "Extreme units", "quantity": "flux", "objective": None,
        "description": "x in micro-units, y in mega-units, z in 1e12: the box normalizes each axis, so the drawing is the unit grid's",
        "x": axis("x", unit="ug"), "y": axis("y", unit="Mm"), "z": axis("z"),
        "samples": samples([1e-6 * k for k in range(9)], [1e6 * k for k in range(7)],
                           lambda x, y: 1e12 * ((x / 8e-6 - 0.5) ** 2 - (y / 6e6 - 0.5) ** 2)),
        "views": [{"id": "units.orthographic", "camera": camera(-60, 30), "box_aspect": [2.0, 1.0, 0.6]}],
    })

    def holes(x, y):
        if abs(x - 0.25) < 1e-9 and abs(y + 0.5) < 1e-9:
            return {"state": "failed", "reason": "the mode search failed"}
        if abs(x + 0.5) < 1e-9 and abs(y - 0.25) < 1e-9:
            return None
        if abs(x - 0.75) < 1e-9 and abs(y - 0.75) < 1e-9:
            return {"state": "excluded", "reason": "outside the declared region"}
        return math.cos(2.0 * x) * math.cos(2.0 * y)
    hg = lin(-1.0, 1.0, 9)
    out.append({
        "name": "holes", "title": "A surface with failed, missing and excluded samples", "quantity": "objective",
        "objective": "an analytical stand-in", "description": "cos 2x cos 2y on a 9 x 9 grid with one failed, one missing and one excluded sample: each an interior vertex, a hole of four cells, never filled",
        "x": axis("x"), "y": axis("y"), "z": axis("z"),
        "samples": samples(hg, hg, holes),
        "views": [{"id": "holes.orthographic", "camera": camera(-60, 50)},
                  {"id": "holes.diverging", "camera": camera(-60, 50), "palette": "diverging", "midpoint": 0.0}],
    })
    bad = samples(lin(0, 1, 3), lin(0, 1, 3), lambda x, y: x + y)
    scattered = json.loads(json.dumps(bad))
    scattered[8]["x"] = 1.1
    twice = json.loads(json.dumps(bad))
    twice[3]["id"] = twice[0]["id"]
    nan = json.loads(json.dumps(bad))
    nan[0].pop("z")
    out += [
        {"name": "refused_scattered", "title": "scattered", "quantity": "q", "objective": None,
         "description": "a scattered set of samples", "x": axis("x"), "y": axis("y"), "z": axis("z"),
         "samples": scattered, "views": [{"id": "refused.scattered", "camera": camera(-60, 30),
                                          "expect_refusal": "not one complete grid"}]},
        {"name": "refused_twice", "title": "twice", "quantity": "q", "objective": None,
         "description": "an id supplied twice", "x": axis("x"), "y": axis("y"), "z": axis("z"),
         "samples": twice, "views": [{"id": "refused.duplicate", "camera": camera(-60, 30),
                                      "expect_refusal": "is supplied twice"}]},
        {"name": "refused_nan", "title": "nan", "quantity": "q", "objective": None,
         "description": "a finite sample with no value", "x": axis("x"), "y": axis("y"), "z": axis("z"),
         "samples": nan, "views": [{"id": "refused.disguised", "camera": camera(-60, 30),
                                    "expect_refusal": "a non-finite value is a state"}]},
        {"name": "refused_large", "title": "large", "quantity": "q", "objective": None,
         "description": "more cells than the scene allows", "x": axis("x"), "y": axis("y"), "z": axis("z"),
         "samples": bad, "views": [{"id": "refused.cells", "camera": camera(-60, 30), "max_cells": 3,
                                    "expect_refusal": "never decimated"}]},
    ]
    return out


# ---- the oracle --------------------------------------------------------------------------------


def transform(kind, v):
    if v is None or not math.isfinite(v):
        return None
    if kind == "log10":
        return math.log10(v) if v > 0 else None
    if kind == "sqrt":
        return math.sqrt(v) if v >= 0 else None
    return v


def column(figure, table, name):
    t = next(t for t in figure["tables"] if t["id"] == table)
    c = next((c for c in t["columns"] if c["name"] == name), None)
    if c is None:
        return None
    values = c["values"]
    if values["kind"] == "category":
        return [None if k is None else values["levels"][k] for k in values["codes"]]
    return values["data"]


class Scene:
    """The figure's grid in the box, through its camera, computed here."""

    def __init__(self, figure):
        layer = figure["layers"][0]
        m = layer["mapping"]
        x, y, z = (column(figure, layer["table"], m[k]) for k in ("x", "y", "z"))
        self.xs, self.ys = sorted(set(x)), sorted(set(y))
        self.z = {(self.xs.index(a), self.ys.index(b)): c for a, b, c in zip(x, y, z)}
        scene = figure["scene"]
        self.aspect = scene["box_aspect"]
        self.scales = [figure["x"], figure["y"], figure["z"]]
        self.maps = []
        for k, values in enumerate([self.xs, self.ys, [v for v in z if v is not None]]):
            s = self.scales[k]
            kind = s.get("transform", "linear")
            if "limits" in s:
                lo, hi = (transform(kind, v) for v in s["limits"])
            else:
                t = [transform(kind, v) for v in values]
                t = [v for v in t if v is not None]
                lo, hi = min(t), max(t)
                if hi - lo <= 2.220446049250313e-16 * max(abs(lo), 1.0):
                    pad = 1.0 if lo == 0.0 else abs(lo) * 0.1
                    lo, hi = lo - pad, hi + pad
            self.maps.append((kind, lo, hi, s.get("reverse", False)))
        cam = scene["camera"]
        a = math.radians(cam["azimuth_deg"])
        e = math.radians(cam["elevation_deg"])
        r = math.radians(cam.get("roll_deg", 0.0))
        self.toward = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        right0 = np.array([-math.sin(a), math.cos(a), 0.0])
        up0 = np.array([-math.sin(e) * math.cos(a), -math.sin(e) * math.sin(a), math.cos(e)])
        self.right = math.cos(r) * right0 + math.sin(r) * up0
        self.up = math.cos(r) * up0 - math.sin(r) * right0
        projection = cam["projection"]
        self.distance = projection.get("distance") if projection["kind"] == "perspective" else None

    def boxed(self, k, v):
        kind, lo, hi, rev = self.maps[k]
        t = transform(kind, v)
        if t is None:
            return None
        f = (t - lo) / (hi - lo)
        return ((1.0 - f) if rev else f) * self.aspect[k] - 0.5 * self.aspect[k]

    def point(self, i, j):
        z = self.z[(i, j)]
        bz = None if z is None else self.boxed(2, z)
        if bz is None:
            return None
        return np.array([self.boxed(0, self.xs[i]), self.boxed(1, self.ys[j]), bz])

    def project(self, p):
        if self.distance is None:
            return p @ self.right, p @ self.up
        w = self.distance - p @ self.toward
        return self.distance * (p @ self.right) / w, self.distance * (p @ self.up) / w

    def nearness(self, p):
        along = p @ self.toward
        return along if self.distance is None else 1.0 / (self.distance - along)

    def triangle(self, cell, half):
        i, j = cell
        corners = [(i, j), (i + 1, j), (i + 1, j + 1)] if half == "lower" else [(i, j), (i, j + 1), (i + 1, j + 1)]
        return [self.point(a, b) for a, b in corners], corners

    def classify(self, tri):
        """inside, cut or outside the box, by the triangle's vertices and its planes."""
        half = 0.5 * np.array(self.aspect)
        pts = np.array(tri)
        if np.all(np.abs(pts) <= half * (1 + 1e-12)):
            return "inside"
        # Clip here, independently: the polygon left after each of the six half-spaces.
        poly = [p for p in pts]
        for k in range(3):
            for bound, upper in ((half[k], True), (-half[k], False)):
                if len(poly) < 3:
                    break
                out = []
                for n in range(len(poly)):
                    a, b = poly[n], poly[(n + 1) % len(poly)]
                    ia = a[k] <= bound if upper else a[k] >= bound
                    ib = b[k] <= bound if upper else b[k] >= bound
                    if ia:
                        out.append(a)
                    if ia != ib:
                        t = (bound - a[k]) / (b[k] - a[k])
                        out.append(a + t * (b - a))
                poly = out
        return "cut" if len(poly) >= 3 else "outside"


def svg_triangles(svg):
    out = []
    for line in svg.splitlines():
        if "data-cell=" not in line or "data-tri=" not in line:
            continue
        cell = re.search(r'data-cell="(\d+),(\d+)"', line)
        half = re.search(r'data-tri="(\w+)"', line).group(1)
        d = re.search(r' d="([^"]+)"', line).group(1)
        nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", d)]
        out.append({"cell": (int(cell.group(1)), int(cell.group(2))), "half": half,
                    "points": list(zip(nums[0::2], nums[1::2])),
                    "fill": re.search(r' fill="(#[0-9A-Fa-f]{6})"', line).group(1)})
    return out


def palette_colour(stops, t):
    t = min(max(t, 0.0), 1.0)
    n = len(stops)
    if n == 1:
        return stops[0]
    x = t * (n - 1)
    i = min(int(math.floor(x)), n - 2)
    f = x - i
    return tuple(min(max(int(math.floor(a + (b - a) * f + 0.5)), 0), 255) for a, b in zip(stops[i], stops[i + 1]))


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[k:k + 2], 16) for k in (0, 2, 4))


def expected_colour(figure, theme, scene, corners):
    fill = figure["fill"]
    kind = fill.get("transform", "linear")
    values = [v for v in scene.z.values() if v is not None]
    lo, hi = (fill["limits"] if "limits" in fill else (min(values), max(values)))
    tlo, thi = transform(kind, lo), transform(kind, hi)
    mid = fill.get("midpoint")
    tmid = transform(kind, mid) if mid is not None else None
    stops = [hex_rgb(h) for h in theme["palette"][fill["palette"]]]
    w = sum(transform(kind, scene.z[c]) for c in corners) / 3.0
    if not thi > tlo:
        t = 0.5
    elif tmid is not None and tlo < tmid < thi:
        t = 0.5 * (w - tlo) / (tmid - tlo) if w < tmid else 0.5 + 0.5 * (w - tmid) / (thi - tmid)
    else:
        t = (w - tlo) / (thi - tlo)
    return palette_colour(stops, t)


def barycentric(p, t, margin):
    (ax, ay), (bx, by), (cx, cy) = t
    det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(det) < 1e-9:
        return None
    l1 = ((by - cy) * (p[0] - cx) + (cx - bx) * (p[1] - cy)) / det
    l2 = ((cy - ay) * (p[0] - cx) + (ax - cx) * (p[1] - cy)) / det
    l3 = 1.0 - l1 - l2
    edges = [math.hypot(cx - bx, cy - by), math.hypot(ax - cx, ay - cy), math.hypot(bx - ax, by - ay)]
    heights = [l * abs(det) / e for l, e in zip((l1, l2, l3), edges)]
    return (l1, l2, l3) if min(heights) > margin else None


def edge_distances(p, poly):
    """Signed distances from p to each edge of a convex polygon (positive inside)."""
    area = sum(poly[k][0] * poly[(k + 1) % len(poly)][1] - poly[(k + 1) % len(poly)][0] * poly[k][1]
               for k in range(len(poly)))
    sign = 1.0 if area > 0 else -1.0
    out = []
    for k in range(len(poly)):
        (ax, ay), (bx, by) = poly[k], poly[(k + 1) % len(poly)]
        length = math.hypot(bx - ax, by - ay)
        if length == 0.0:
            continue
        out.append(sign * ((bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)) / length)
    return out


def well_inside(p, poly, margin):
    distances = edge_distances(p, poly)
    return bool(distances) and min(distances) > margin


def reaches(p, poly, reach):
    """Whether p is inside the polygon or within `reach` px of it (a degenerate one: within its box)."""
    distances = edge_distances(p, poly)
    if not distances:
        return True
    return min(distances) > -reach


def check(figure, svg, png_path, theme, record, failures, label):
    scene = Scene(figure)
    drawn = svg_triangles(svg)
    rec = {"id": label, "triangles": len(drawn), "projection": figure["scene"]["camera"]["projection"]["kind"]}
    # Holes: the cells drawn are exactly those with four placeable heights.
    nx, ny = len(scene.xs), len(scene.ys)
    expected_cells = {(i, j) for i in range(nx - 1) for j in range(ny - 1)
                      if all(scene.point(i + a, j + b) is not None for a in (0, 1) for b in (0, 1))}
    classes = {"inside": 0, "cut": 0, "outside": 0}
    for (i, j) in expected_cells:
        for half in ("lower", "upper"):
            classes[scene.classify(scene.triangle((i, j), half)[0])] += 1
    drawn_cells = {t["cell"] for t in drawn}
    outcome = record["scenes"][0]
    rec["holes"] = {"expected_hole_cells": (nx - 1) * (ny - 1) - len(expected_cells),
                    "recorded_hole_cells": outcome["hole_cells"]}
    if outcome["hole_cells"] != rec["holes"]["expected_hole_cells"]:
        failures.append(f"{label}: {outcome['hole_cells']} hole cells recorded, the oracle finds {rec['holes']['expected_hole_cells']}")
    expected_drawn_cells = {c for c in expected_cells
                            if any(scene.classify(scene.triangle(c, h)[0]) != "outside" for h in ("lower", "upper"))}
    if drawn_cells != expected_drawn_cells:
        failures.append(f"{label}: cells drawn differ from the oracle's ({len(drawn_cells ^ expected_drawn_cells)})")
    rec["clipping"] = {"oracle": classes, "recorded": {"cut": outcome["triangles_clipped"], "outside": outcome["triangles_outside"]}}
    if classes["cut"] != outcome["triangles_clipped"] or classes["outside"] != outcome["triangles_outside"]:
        failures.append(f"{label}: clipping {rec['clipping']}")
    # Projection: one scale and offset over every whole triangle's vertices.
    rows, rhs = [], []
    whole = [t for t in drawn if scene.classify(scene.triangle(t["cell"], t["half"])[0]) == "inside"]
    for t in whole:
        pts, _ = scene.triangle(t["cell"], t["half"])
        for p, (px, py) in zip(pts, t["points"]):
            sx, sy = scene.project(p)
            rows.append([sx, 1.0, 0.0])
            rhs.append(px)
            rows.append([-sy, 0.0, 1.0])
            rhs.append(py)
    if rows:
        A, b = np.array(rows), np.array(rhs)
        solution, *_ = np.linalg.lstsq(A, b, rcond=None)
        residual = float(np.max(np.abs(A @ solution - b)))
        rec["projection_residual_px"] = residual
        rec["projection_vertices"] = len(rows) // 2
        if residual > 0.01:
            failures.append(f"{label}: vertices are {residual:.4f} px from one projection")
    # Colour of every triangle.
    worst = 0
    for t in drawn:
        _, corners = scene.triangle(t["cell"], t["half"])
        want = expected_colour(figure, theme, scene, corners)
        worst = max(worst, max(abs(a - b) for a, b in zip(want, hex_rgb(t["fill"]))))
    rec["fill_max_channel_difference"] = worst
    if worst > 1:
        failures.append(f"{label}: a fill is {worst} from the palette's colour")
    # Visibility on a lattice; PNG pixels where the top triangle is clear of every edge.
    depth = []
    for t in drawn:
        pts, _ = scene.triangle(t["cell"], t["half"])
        depth.append([scene.nearness(p) for p in pts] if len(t["points"]) == 3 else None)
    xs = [p[0] for t in drawn for p in t["points"]]
    ys = [p[1] for t in drawn for p in t["points"]]
    image = Image.open(png_path).convert("RGB")
    boxes = np.array([[min(q[0] for q in t["points"]), min(q[1] for q in t["points"]),
                       max(q[0] for q in t["points"]), max(q[1] for q in t["points"])] for t in drawn])
    checked = overlapped = wrong = samples = 0
    pixel_worst = 0
    n = 90
    for a in range(n):
        for b in range(n):
            p = (min(xs) + (max(xs) - min(xs)) * (a + 0.5) / n, min(ys) + (max(ys) - min(ys)) * (b + 0.5) / n)
            covering = []
            near = np.nonzero((boxes[:, 0] <= p[0]) & (boxes[:, 2] >= p[0])
                              & (boxes[:, 1] <= p[1]) & (boxes[:, 3] >= p[1]))[0]
            for k in near:
                k = int(k)
                t = drawn[k]
                if depth[k] is None:
                    continue
                w = barycentric(p, t["points"], 0.05)
                if w is not None:
                    covering.append((k, sum(wi * di for wi, di in zip(w, depth[k]))))
            if not covering:
                continue
            checked += 1
            overlapped += len(covering) > 1
            top = covering[-1]
            nearest = max(c[1] for c in covering)
            if top[1] < nearest - 1e-6 * max(abs(nearest), 1e-9):
                wrong += 1
            # A pixel well inside the top triangle, and clear of every triangle painted after it.
            later = np.nonzero((boxes[top[0] + 1:, 0] - 2.0 <= p[0]) & (boxes[top[0] + 1:, 2] + 2.0 >= p[0])
                               & (boxes[top[0] + 1:, 1] - 2.0 <= p[1]) & (boxes[top[0] + 1:, 3] + 2.0 >= p[1]))[0]
            clear = well_inside(p, drawn[top[0]]["points"], 2.0) and not any(
                reaches(p, drawn[top[0] + 1 + int(k)]["points"], 2.0) for k in later)
            if clear:
                pixel = image.getpixel((int(p[0] * SCALE), int(p[1] * SCALE)))
                pixel_worst = max(pixel_worst, max(abs(x - y) for x, y in zip(pixel, hex_rgb(drawn[top[0]]["fill"]))))
                samples += 1
    rec["visibility"] = {"points": checked, "overlapping": overlapped, "wrong": wrong}
    rec["png"] = {"samples": samples, "max_channel_difference": pixel_worst}
    if wrong:
        failures.append(f"{label}: at {wrong} of {checked} points the triangle painted last is not the nearest")
    if pixel_worst > 3:
        failures.append(f"{label}: a PNG pixel is {pixel_worst} from its triangle's colour")
    rec["record"] = outcome
    return rec


# ---- main ---------------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    parser.add_argument("--example", default="./target/release/examples/surface_evidence")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    binary, example = (root / args.binary).resolve(), (root / args.example).resolve()
    layer = root / "validation" / "surfaces"
    for sub in ["fixtures", "figures", "assets", "reports"]:
        (layer / sub).mkdir(parents=True, exist_ok=True)
    for old in (layer / "figures").glob("*.figure.json"):
        old.unlink()
    fx = fixtures()
    for f in fx:
        (layer / "fixtures" / f"{f['name']}.surface.json").write_bytes((json.dumps(f, indent=1) + "\n").encode())
    run(example, layer / "fixtures", layer / "figures")
    builds = {b["id"]: b for b in json.loads((layer / "figures" / "builds.json").read_text())}
    (layer / "figures" / "builds.json").unlink()
    theme = json.loads(run(binary, "plot", "theme", "light"))
    failures, records, refusals = [], [], []
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)

        def render(spec, fid, *extra):
            rel = str(spec.relative_to(root)) if spec.is_relative_to(root) else str(spec)
            renders, record = {}, None
            for fmt in ["svg", "png"]:
                a, c = scratch / f"{fid}-1.{fmt}", scratch / f"{fid}-2.{fmt}"
                for target in (a, c):
                    record = json.loads(run(binary, "plot", "render", rel, "--format", fmt, "--dpi", int(DPI),
                                            "--output", target, *extra, cwd=root))
                renders[fmt] = {"bytes": a.stat().st_size, "identical_on_rerun": a.read_bytes() == c.read_bytes()}
                if fid in GALLERY and fmt == "png":
                    (layer / "assets" / f"{fid.replace('.', '_')}.png").write_bytes(a.read_bytes())
                if not renders[fmt]["identical_on_rerun"]:
                    failures.append(f"{fid}: a second {fmt} render differs")
            return renders, record

        for f in fx:
            for view in f["views"]:
                b = builds[view["id"]]
                if "expect_refusal" in view:
                    ok = b["refusal"] is not None and view["expect_refusal"] in b["refusal"]
                    refusals.append({"id": view["id"], "refusal": b["refusal"], "expected": view["expect_refusal"],
                                     "refused_by_name": ok})
                    if not ok:
                        failures.append(f"{view['id']}: refusal {b['refusal']!r} does not name {view['expect_refusal']!r}")
                    continue
                if b["refusal"] is not None:
                    failures.append(f"{view['id']}: refused: {b['refusal']}")
                    continue
                spec = layer / "figures" / f"{view['id']}.figure.json"
                figure = json.loads(spec.read_text())
                validated = json.loads(run(binary, "plot", "validate", str(spec.relative_to(root)), cwd=root))
                migrated = json.loads(run(binary, "plot", "migrate", str(spec.relative_to(root)), cwd=root))
                renders, record = render(spec, view["id"])
                rec = check(figure, (scratch / f"{view['id']}-1.svg").read_text(), scratch / f"{view['id']}-1.png",
                            theme, record, failures, view["id"])
                rec.update({"fixture": f["name"], "valid": validated["valid"], "round_trips": migrated == figure,
                            "row_order_invariant": b["digest"] == b["permuted_digest"] == validated["digest"],
                            "renders": renders})
                for key, what in [("valid", "is not valid"), ("round_trips", "does not round-trip"),
                                  ("row_order_invariant", "depends on the samples' order")]:
                    if not rec[key]:
                        failures.append(f"{view['id']} {what}")
                records.append(rec)
        # Real artifacts: the frozen exploration (and a run of its request now), and a decision report.
        real = {}
        fixtures_dir = layer / "fixtures"
        frozen = fixtures_dir / "objective.bundle"
        live = scratch / "objective.bundle"
        run(binary, "explore", fixtures_dir / "simple.model.json", fixtures_dir / "simple.events.json",
            fixtures_dir / "objective.request.json", "--bundle", live, "--overwrite", cwd=root)
        run(binary, "verify-bundle", frozen.relative_to(root), cwd=root)

        def points(directory):
            return sorted((json.loads(l) for l in (directory / "points.ndjson").read_text().splitlines()
                           if "stream_header" not in l), key=lambda p: p["point_id"])
        drift = max(abs(a["value"] - b["value"]) / max(1.0, abs(a["value"]))
                    for a, b in zip(points(frozen), points(live)))
        real["frozen_bundle"] = {"points": len(points(frozen)), "largest_relative_difference_from_a_run_now": drift}
        if drift > 1e-9:
            failures.append(f"real: the frozen exploration is not what its request gives now ({drift:.2e})")
        spec = layer / "figures" / "real.objective.figure.json"
        run(binary, "plot", "surface", frozen.relative_to(root), "--azimuth", "-55", "--elevation", "28",
            "--mesh-lines", "--output", spec.relative_to(root), cwd=root)
        figure = json.loads(spec.read_text())
        renders, record = render(spec, "real.objective")
        rec = check(figure, (scratch / "real.objective-1.svg").read_text(), scratch / "real.objective-1.png",
                    theme, record, failures, "real.objective")
        z = column(figure, "samples", "z")
        table_matches = sorted(v for v in z if v is not None) == sorted(p["value"] for p in points(frozen))
        rec.update({"renders": renders, "quantity": figure["layers"][0]["name"],
                    "objective": figure["provenance"].get("objective"), "values_are_the_point_table": table_matches,
                    "sources": [s["kind"] for s in figure["provenance"]["sources"]]})
        if not table_matches or rec["quantity"] != "laplace_continuous_observed_nll":
            failures.append(f"real objective: {rec['quantity']}, values match {table_matches}")
        real["objective"] = rec
        top_renders, top_record = render(spec, "real.objective_top_down", "--view", "top-down")
        top_svg = (scratch / "real.objective_top_down-1.svg").read_text()
        real["top_down"] = {"field": "url(#field-" in top_svg, "no_scene_record": "scenes" not in top_record,
                            "renders": top_renders}
        if not (real["top_down"]["field"] and real["top_down"]["no_scene_record"]):
            failures.append(f"real top-down: {real['top_down']}")
        report = scratch / "decision.json"
        run(binary, "design", "validation/decision/fixtures/decision_oral.model.json",
            "validation/decision/fixtures/decision_oral.events.json",
            fixtures_dir / "dose_interval.decision-request.json", "--output", report, cwd=root)
        decision = json.loads(report.read_text())
        spec = layer / "figures" / "real.decision.figure.json"
        run(binary, "plot", "surface", report, "--criterion", "auc", "--x", "dose", "--y", "interval",
            "--hold", "heavy=200", "--azimuth", "-125", "--elevation", "30", "--output", spec.relative_to(root), cwd=root)
        figure = json.loads(spec.read_text())
        renders, record = render(spec, "real.decision")
        rec = check(figure, (scratch / "real.decision-1.svg").read_text(), scratch / "real.decision-1.png",
                    theme, record, failures, "real.decision")
        grid = decision["grid"]
        sizes = [len(a["values"]) for a in grid["axes"]]
        held = grid["axes"][2]["values"].index(200.0)
        mismatches = 0
        xs, ys, zs = (column(figure, "samples", k) for k in ("x", "y", "z"))
        for c in decision["candidates"]:
            rest, at = c["index"], []
            for size in reversed(sizes):
                at.append(rest % size)
                rest //= size
            at.reverse()
            if c["assignment"]["dose"][0] != grid["axes"][0]["values"][at[0]] or \
                    c["assignment"]["interval"][0] != grid["axes"][1]["values"][at[1]] or \
                    c["assignment"]["heavy"][0] != grid["axes"][2]["values"][at[2]]:
                mismatches += 1
            if at[2] != held:
                continue
            value = next(cr["value"] for cr in c["criteria"] if cr["id"] == "auc")
            k = next(n for n in range(len(xs)) if xs[n] == c["assignment"]["dose"][0] and ys[n] == c["assignment"]["interval"][0])
            if zs[k] != value:
                mismatches += 1
        rec.update({"renders": renders, "grid": [[a["decision"], len(a["values"])] for a in grid["axes"]],
                    "order": grid["order"], "candidates": len(decision["candidates"]), "mismatches": mismatches})
        if mismatches:
            failures.append(f"real decision: {mismatches} candidates are not their grid coordinates or their criterion")
        real["decision"] = rec
    report = {
        "schema": "mantra.surfaces-evidence/v1alpha1",
        "fixtures": [{"name": f["name"], "title": f["title"], "description": f["description"],
                      "samples": len(f["samples"]), "views": [v["id"] for v in f["views"]]} for f in fx],
        "figures": records,
        "refusals": refusals,
        "real": real,
        "gallery": GALLERY,
        "dpi": DPI,
    }
    evidence_provenance.stamp(report, root)
    (layer / "reports" / "surfaces.json").write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    if failures:
        raise SystemExit("surface evidence:\n  " + "\n  ".join(failures))
    print(f"surface evidence: {len(records)} figures, {len(refusals)} refusals, real objective and decision, all checks hold")


if __name__ == "__main__":
    main()
