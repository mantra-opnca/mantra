#!/usr/bin/env python3
"""The vector-layer evidence of issue #363 (`validation/vectors/README.md`).

Writes the analytical fixtures (`validation/vectors/fixtures/*.vectors.json`), builds every view of
them with the production builder (the `vector_evidence` example, `mantra_plot::vectors`), renders
each through `mantra plot render`, and holds the drawing to an oracle written here that shares no
code with the production renderer: each axis's transform and its derivative, the pixel vector of a
tangent (the derivative at its base) or of a displacement (its two ends), the declared length and
anchor, the `arrow_v1` shaft and head, and what the panel does with the arrow (by intersecting it
with the panel's four edges). It compares the SVG's shaft and head coordinates, the rendering
record's per-row outcomes and PNG pixels on each shaft with that oracle; checks raising against
`numpy.linalg.solve` (the cross-term fixture, a change of chart, a metric that does not factor);
and holds the figure to its row order and its selection to the rows' ids.

It then reads real artifacts through `mantra plot vectors`: a scrambled-Sobol' exploration run
here (its retained differentials under the declared Euclidean reading and raised on the slice by a
geometry report's information, every row checked against the point table and a 2 x 2 solve) and a
geometry report run here (geodesic initial tangents of unit metric norm, kept when the path from
them is made to fail; natural-scale tangents against the analytic pushforward of the log chart,
labelled approximate, with their unavailable state; weak-direction steps as displacements;
eigendirections against `numpy.linalg.eigh`, drawn without heads); and a tensor grid's
`grid_differential` drawn over its own surface by `mantra plot slice --vectors` (issue #363,
milestone 4): the frozen bundle against a run now and against the same request without the summary,
the retained gradient against the grid's own central differences (their second-order convergence and
Richardson combination), every arrow joined to its point by id, the panel half a step past the grid,
the arrows in ink over a halo, and a failed gradient kept as a mark.

Writes `validation/vectors/reports/vectors.json`, the figures under `validation/vectors/figures/`
and the gallery under `validation/vectors/assets/`, and fails on any claim the run does not hold.

    python3 validation/scripts/vectors_evidence.py [ROOT] [--binary <path>] [--example <path>]
"""

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

DPI = 192.0
SCALE = DPI / 96.0
SVG_NS = "{http://www.w3.org/2000/svg}"
# The scene writes two decimals, and the panel's box the oracle reads is itself written to two: a
# vertex is within 0.02 px of the oracle's (box corner and extent each 0.005, scaled by up to 1.5 for
# an arrow reaching past the panel, plus the vertex's own 0.005). A wrong derivative, anchor or head
# is whole pixels off.
PIXEL = 0.02
GALLERY = [
    "orthogonal.signed", "unequal.direction", "log.tangent", "log.displacement", "reversed.signed",
    "states.all", "real.gradients_raised", "real.tangents", "real.eigenaxes", "real.grid_overlay",
    "real.grid_failed_gradient",
]


def run(binary, *args, cwd=None):
    completed = subprocess.run([str(binary), *[str(a) for a in args]], capture_output=True, cwd=cwd)
    if completed.returncode != 0:
        raise SystemExit(f"{binary} {' '.join(str(a) for a in args)}: {completed.stderr.decode().strip()}")
    return completed.stdout.decode()


# ---- fixtures ----------------------------------------------------------------------------------


def axis(label, limits, transform="linear", reverse=False):
    return {"label": label, "transform": transform, "reverse": reverse, "limits": limits}


def tangent(quantity="a supplied direction", sampled=True):
    return {"kind": "supplied_vector", "sense": "signed", "quantity": quantity, "sampled_field": sampled}


def signed(scale=1.0):
    return {"kind": "signed_raw", "scale": scale}


def grid_rows(xs, ys, f):
    rows = []
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            rows.append({"id": f"g{j}{i}", "base": [x, y], "components": list(f(x, y)), "grid_index": [i, j]})
    return rows


def fixtures():
    """Each fixture: its axes, declared rows, the views to draw, and what it states."""
    out = []
    lin5 = [1.0, 2.0, 3.0, 4.0, 5.0]
    out.append({
        "name": "linear", "title": "A constant field on linear axes",
        "description": "(1, 0.5) at every point of a 3 x 3 grid: equal parallel arrows from each base to base + components",
        "x": axis("a", [0.0, 6.0]), "y": axis("b", [0.0, 6.0]), "declaration": tangent(),
        "rows": grid_rows([1.0, 2.5, 4.0], [1.0, 2.5, 4.0], lambda x, y: (1.0, 0.5)),
        "views": [{"id": "linear.signed", "length": signed()}],
    })
    out.append({
        "name": "orthogonal", "title": "A rotation about the centre, a unit of a drawn as a unit of b",
        "description": "(-(b - 3), a - 3) on a 5 x 5 grid: every arrow at a right angle to its radius on the page, exactly zero at the centre",
        "x": axis("a", [0.0, 6.0]), "y": axis("b", [0.0, 6.0]), "declaration": tangent(),
        "rows": grid_rows(lin5, lin5, lambda x, y: (-(y - 3.0), x - 3.0)),
        "views": [{"id": "orthogonal.signed", "length": signed(0.3), "aspect": "equal"}],
        "expect": {"orthogonal_to_radius": [3.0, 3.0]},
    })
    out.append({
        "name": "unequal", "title": "Magnitudes over a factor of 64",
        "description": "a radial field of size r^4 / 16 for r from 1 to 2.83 (a factor of 64): lengths compare under a declared factor, and are all one length when only direction is drawn",
        "x": axis("a", [0.0, 6.0]), "y": axis("b", [0.0, 6.0]), "declaration": tangent(),
        "rows": grid_rows(lin5, lin5, lambda x, y: (
            (x - 3.0) * ((x - 3.0) ** 2 + (y - 3.0) ** 2) ** 1.5 / 16.0,
            (y - 3.0) * ((x - 3.0) ** 2 + (y - 3.0) ** 2) ** 1.5 / 16.0)),
        "views": [
            {"id": "unequal.signed", "length": signed(0.5)},
            {"id": "unequal.direction", "length": {"kind": "direction_only", "length_px": 22.0}},
            {"id": "unequal.middle", "length": {"kind": "fixed_length", "length_px": 22.0}, "anchor": "middle"},
            {"id": "unequal.tip", "length": signed(0.5), "anchor": "tip"},
        ],
    })
    out.append({
        "name": "reversed", "title": "Both axes drawn high to low",
        "description": "the linear fixture's field with a and b reversed: every arrow turned with its axes",
        "x": axis("a", [0.0, 6.0], reverse=True), "y": axis("b", [0.0, 6.0], reverse=True),
        "declaration": tangent(),
        "rows": grid_rows([1.0, 2.5, 4.0], [1.0, 2.5, 4.0], lambda x, y: (1.0, 0.5)),
        "views": [{"id": "reversed.signed", "length": signed()}],
    })
    out.append({
        "name": "aspect", "title": "Axes of unequal range",
        "description": "(0.1, 100) where a spans 1 and b spans 1000: the arrow's direction on the page is the axes', not the components' ratio",
        "x": axis("a", [0.0, 1.0]), "y": axis("b", [0.0, 1000.0]), "declaration": tangent(),
        "rows": grid_rows([0.2, 0.5, 0.8], [200.0, 500.0, 800.0], lambda x, y: (0.1, 100.0)),
        "views": [
            {"id": "aspect.signed", "length": signed()},
            {"id": "aspect.direction", "length": {"kind": "direction_only", "length_px": 30.0}},
        ],
    })
    logs = [2.0, 10.0, 50.0, 250.0]
    roots = [4.0, 25.0, 64.0]
    out.append({
        "name": "log", "title": "A tangent on log and square-root axes",
        "description": "(a, 0.2 b) with a on log10 and b on sqrt: each tangent crosses its axis by the transform's derivative at its base (1/ln 10 decades along a), not by mapping an endpoint",
        "x": axis("a", [1.0, 1000.0], "log10"), "y": axis("b", [0.0, 100.0], "sqrt"),
        "declaration": tangent(),
        "rows": grid_rows(logs, roots, lambda x, y: (x, 0.2 * y)),
        "views": [{"id": "log.tangent", "length": signed(0.5)}],
    })
    out.append({
        "name": "log_step", "title": "The same numbers as finite steps",
        "description": "the log fixture's components as displacements: each runs to the mapped point base + step, which is not where the tangent of the same components points",
        "x": axis("a", [1.0, 1000.0], "log10"), "y": axis("b", [0.0, 100.0], "sqrt"),
        "declaration": {"kind": "displacement", "sense": "signed", "quantity": "a finite step", "sampled_field": False},
        "rows": grid_rows(logs, roots, lambda x, y: (0.5 * x, 0.1 * y)),
        "views": [{"id": "log.displacement", "length": signed()}],
        "expect": {"differs_from": "log.tangent"},
    })
    states = grid_rows([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0], lambda x, y: (0.3, 0.2 * (y - 2.0) + 0.1))
    for k, (state, reason) in {
        1: ("exact_zero", None), 2: ("missing", None), 4: ("failed_derivative", "the adjoint solve failed"),
        5: ("failed_metric", "the metric is not numerically positive definite"),
        6: ("unsupported", "no derivative on this structure"), 7: ("unqualified", "the profile did not converge"),
        9: ("excluded", "outside the declared region"), 10: ("out_of_bounds", "past a declared bound"),
        11: ("masked_by_source", "masked by its source"),
    }.items():
        states[k]["state"] = state
        if reason:
            states[k]["reason"] = reason
        states[k]["components"] = [0.0, 0.0] if state == "exact_zero" else (states[k]["components"] if state == "unqualified" else None)
    out.append({
        "name": "states", "title": "Every state a row can be in",
        "description": "twelve rows, three valid and one in each other state: only valid rows are arrows, every other state keeps its rows, its marks and its count",
        "x": axis("a", [0.0, 5.0]), "y": axis("b", [0.0, 4.0]), "declaration": tangent(),
        "rows": states,
        "views": [
            {"id": "states.all", "length": {"kind": "fixed_length", "length_px": 24.0}},
            {"id": "states.stride", "length": {"kind": "fixed_length", "length_px": 24.0},
             "selection": {"kind": "grid_stride", "stride": [2, 1], "offset": [0, 0]}},
            {"id": "states.ranked", "length": {"kind": "fixed_length", "length_px": 24.0},
             "selection": {"kind": "seeded_rank_v1", "seed": 11, "budget": 6}},
            {"id": "states.unknown_id", "length": signed(),
             "selection": {"kind": "ids", "ids": ["nope"]}, "expect_refusal": "supplies no vector `nope`"},
        ],
    })
    out.append({
        "name": "edges", "title": "Arrows the panel cuts, cannot see, or cannot show",
        "description": "one arrow inside, one crossing the edge, one beyond it, one a billionth of a unit long, one exactly zero: five display outcomes, kept apart",
        "x": axis("a", [0.0, 10.0]), "y": axis("b", [0.0, 10.0]), "declaration": tangent(sampled=False),
        "rows": [
            {"id": "inside", "base": [5.0, 5.0], "components": [1.0, 1.0]},
            {"id": "cut", "base": [9.0, 5.0], "components": [3.0, 0.0]},
            {"id": "beyond", "base": [20.0, 5.0], "components": [1.0, 0.0]},
            {"id": "tiny", "base": [4.0, 4.0], "components": [1e-9, 0.0]},
            {"id": "across", "base": [-2.0, 8.0], "components": [14.0, 0.0]},
        ],
        "views": [{"id": "edges.signed", "length": signed()}],
        "expect": {"outcomes": {"inside": "drawn", "cut": "clipped", "beyond": "outside_view",
                                "tiny": "zero_pixels", "across": "clipped"}},
    })
    out.append({
        "name": "axes", "title": "Eigenaxes: lines with no direction",
        "description": "three unsigned axes through their base points: a headless line centred on the base, the same drawing for a vector and its negative",
        "x": axis("a", [0.0, 6.0]), "y": axis("b", [0.0, 6.0]),
        "declaration": {"kind": "eigenaxis", "sense": "unsigned", "quantity": "an eigendirection"},
        "rows": [
            {"id": "e0", "base": [2.0, 3.0], "components": [0.6, 0.8]},
            {"id": "e0_negated", "base": [4.0, 3.0], "components": [-0.6, -0.8]},
            {"id": "e1", "base": [3.0, 1.5], "components": [0.8, -0.6]},
        ],
        "views": [{"id": "axes.middle", "length": {"kind": "fixed_length", "length_px": 40.0}, "anchor": "middle"}],
        "expect": {"headless": True, "same_line": ["e0", "e0_negated"]},
    })
    out.append({
        "name": "covector", "title": "A differential is not an arrow by default",
        "description": "the same rows declared a covector: refused as a tangent, drawn only under the declared Euclidean reading of the chart",
        "x": axis("a", [0.0, 6.0]), "y": axis("b", [0.0, 6.0]),
        "declaration": {"kind": "covector", "sense": "signed", "quantity": "d(f)", "restriction": "restricted",
                        "representation": "identity_chart_euclidean", "sampled_field": True},
        "rows": grid_rows([1.0, 3.0, 5.0], [1.0, 3.0, 5.0], lambda x, y: (0.4 * (x - 3.0), 0.4 * (y - 3.0))),
        "views": [{"id": "covector.euclidean", "length": signed()}],
    })
    # Raising: the issue's cross-term fixture, a change of chart, and metrics that do not factor.
    g3 = [[2.0, 0.0, 1.0], [0.0, 3.0, 0.0], [1.0, 0.0, 2.0]]
    a = [[0.6 * 4.0, -0.8 * 0.5, 0.2], [0.8 * 4.0, 0.6 * 0.5, -0.1], [0.3, 0.0, 1.5]]
    g_spd = [[5.0, 1.5, 0.5], [1.5, 2.0, -0.25], [0.5, -0.25, 3.0]]
    b = [0.75, -2.0, 1.25]
    at = np.array(a).T
    out.append({
        "name": "raising", "title": "Raising a differential with a metric",
        "description": "the cross-term metric of the issue (restricting first gives zero, projecting after gives (-1/3, 0)), a change of chart x = A y (the tangent, its norm and its pairing are one object in both charts), and metrics that do not factor",
        "raise": [
            {"id": "cross.restricted", "b": [0.0, 0.0, 1.0], "g": g3, "selected": [0, 1], "how": "restricted_then_raised", "sense": "ascent"},
            {"id": "cross.projected", "b": [0.0, 0.0, 1.0], "g": g3, "selected": [0, 1], "how": "projected_ambient", "sense": "ascent"},
            {"id": "cross.descent", "b": [0.0, 0.0, 1.0], "g": g3, "selected": [0, 1], "how": "projected_ambient", "sense": "descent"},
            {"id": "chart.x", "b": b, "g": g_spd, "selected": [0, 1, 2], "how": "full_chart", "sense": "ascent"},
            {"id": "chart.y", "b": (at @ np.array(b)).tolist(), "g": (at @ np.array(g_spd) @ np.array(a)).tolist(),
             "selected": [0, 1, 2], "how": "full_chart", "sense": "ascent", "chart_of": "chart.x", "a": a},
            {"id": "chart.x_slice", "b": b, "g": g_spd, "selected": [2, 0], "how": "restricted_then_raised", "sense": "descent"},
            {"id": "indefinite", "b": [1.0, 1.0], "g": [[1.0, 2.0], [2.0, 1.0]], "selected": [0, 1], "how": "full_chart",
             "sense": "ascent", "expect_refusal": "not numerically positive definite"},
            {"id": "singular", "b": [1.0, 1.0], "g": [[1.0, 1.0], [1.0, 1.0]], "selected": [0, 1], "how": "full_chart",
             "sense": "ascent", "expect_refusal": "not numerically positive definite"},
            {"id": "unsigned", "b": [1.0, 1.0], "g": [[1.0, 0.0], [0.0, 1.0]], "selected": [0, 1], "how": "full_chart",
             "sense": "signed", "expect_refusal": "an ascent or a descent direction"},
        ],
    })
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


def derivative(kind, v):
    if v is None or not math.isfinite(v):
        return None
    if kind == "log10":
        return 1.0 / (v * math.log(10.0)) if v > 0 else None
    if kind == "sqrt":
        return 0.5 / math.sqrt(v) if v > 0 else None
    return 1.0


def panel_box(root):
    rect = root.find(f".//{SVG_NS}clipPath[@id='clip-0']/{SVG_NS}rect")
    return tuple(float(rect.get(k)) for k in ("x", "y", "width", "height"))


class Page:
    """The panel's map from data to CSS pixels, from the figure's scales and the panel's box."""

    def __init__(self, figure, box):
        self.box = box
        self.scales = []
        for name in ("x", "y"):
            s = figure[name]
            kind = s.get("transform", "linear")
            lo, hi = (transform(kind, v) for v in s["limits"])
            self.scales.append((kind, lo, hi, s.get("reverse", False)))

    def unit(self, k):
        """Pixels per unit of axis k's transformed coordinate."""
        _, lo, hi, reverse = self.scales[k]
        x, y, w, h = self.box
        if k == 0:
            return (-w if reverse else w) / (hi - lo)
        return (h if reverse else -h) / (hi - lo)

    def at(self, k, value):
        kind, lo, hi, reverse = self.scales[k]
        t = transform(kind, value)
        if t is None:
            return None
        f = (t - lo) / (hi - lo)
        x, y, w, h = self.box
        if k == 0:
            return x + (1.0 - f if reverse else f) * w
        return y + (f if reverse else 1.0 - f) * h

    def tangent(self, base, components):
        out = []
        for k in range(2):
            d = derivative(self.scales[k][0], base[k])
            if d is None:
                return None
            out.append(self.unit(k) * d * components[k])
        return out


def crosses(p, q, a, b):
    """Whether the segments p-q and a-b meet (closed)."""
    def side(u, v, w):
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    d1, d2, d3, d4 = side(a, b, p), side(a, b, q), side(p, q, a), side(p, q, b)
    return (d1 * d2 <= 0) and (d3 * d4 <= 0)


def view_of(tail, tip, box):
    """drawn, clipped or outside_view, by the arrow's ends and the panel's four edges."""
    x, y, w, h = box
    inside = lambda p: x <= p[0] <= x + w and y <= p[1] <= y + h  # noqa: E731
    if inside(tail) and inside(tip):
        return "drawn"
    if inside(tail) or inside(tip):
        return "clipped"
    corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    edges = list(zip(corners, corners[1:] + corners[:1]))
    return "clipped" if any(crosses(tail, tip, a, b) for a, b in edges) else "outside_view"


def oracle_arrow(page, layer, row):
    """The outcome and, where drawn, the tail, tip, shaft end and head of one table row."""
    v = layer["vector"]
    display = v["display"]
    base_value = (row["x"], row["y"])
    base = (page.at(0, row["x"]), page.at(1, row["y"]))
    if None in base:
        return {"outcome": "not_placed"}
    if v["kind"] == "displacement":
        end = (page.at(0, row.get("xend")), page.at(1, row.get("yend")))
        if None in end:
            return {"outcome": "not_placed"}
        p = [end[0] - base[0], end[1] - base[1]]
    else:
        if row.get("u") is None or row.get("v") is None:
            return {"outcome": "not_placed"}
        if row["u"] == 0.0 and row["v"] == 0.0:
            return {"outcome": "zero_vector"}
        p = page.tangent(base_value, (row["u"], row["v"]))
        if p is None:
            return {"outcome": "not_placed"}
    size = math.hypot(*p)
    if size == 0.0:
        return {"outcome": "zero_vector"}
    length = display["length"]
    if length["kind"] == "signed_raw":
        p = [length["scale"] * p[0], length["scale"] * p[1]]
    else:
        p = [length["length_px"] * p[0] / size, length["length_px"] * p[1] / size]
    drawn = math.hypot(*p)
    if drawn < 0.01:
        return {"outcome": "zero_pixels"}
    back = {"tail": 0.0, "middle": 0.5, "tip": 1.0}[display.get("anchor", "tail")]
    tail = (base[0] - back * p[0], base[1] - back * p[1])
    tip = (tail[0] + p[0], tail[1] + p[1])
    out = {"outcome": view_of(tail, tip, page.box), "tail": tail, "tip": tip, "length": drawn}
    if out["outcome"] == "outside_view":
        return out
    head_px = display["head_px"]
    if display["head"] == "arrow" and head_px > 0:
        e = (p[0] / drawn, p[1] / drawn)
        h = min(head_px, drawn)
        foot = (tip[0] - h * e[0], tip[1] - h * e[1])
        n = (-e[1] * 0.35 * h, e[0] * 0.35 * h)
        out["head"] = [tip, (foot[0] + n[0], foot[1] + n[1]), (foot[0] - n[0], foot[1] - n[1])]
        out["shaft"] = [tail, foot] if drawn > head_px else None
    else:
        out["head"] = None
        out["shaft"] = [tail, tip]
    return out


# ---- reading what was drawn --------------------------------------------------------------------


def column(figure, table, name):
    t = next(t for t in figure["tables"] if t["id"] == table)
    c = next((c for c in t["columns"] if c["name"] == name), None)
    if c is None:
        return None
    values = c["values"]
    if values["kind"] == "category":
        return [None if k is None else values["levels"][k] for k in values["codes"]]
    return values["data"]


def table_rows(figure, table):
    t = next(t for t in figure["tables"] if t["id"] == table)
    names = [c["name"] for c in t["columns"]]
    columns = {n: column(figure, table, n) for n in names}
    return [{n: columns[n][r] for n in names} for r in range(len(columns[names[0]]))]


def path_points(d):
    numbers = [float(t) for t in d.replace("M", " ").replace("L", " ").replace("Z", " ").split()]
    return list(zip(numbers[0::2], numbers[1::2]))


def drawn_arrows(root):
    """Each vector group of the SVG by its row id: shaft, head, casing and outcome."""
    out = {}
    for g in root.iter(f"{SVG_NS}g"):
        if g.get("class") != "vector":
            continue
        parts = {}
        for p in g.findall(f"{SVG_NS}path"):
            key = p.get("data-part") or ("casing" if p.get("data-casing") else "other")
            parts[key] = p
        out[g.get("data-id")] = {"outcome": g.get("data-outcome"), "row": int(g.get("data-row")), "parts": parts}
    return out


def near(a, b, tolerance=PIXEL):
    return abs(a[0] - b[0]) <= tolerance and abs(a[1] - b[1]) <= tolerance


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def check_figure(fixture, view, figure, record, svg_bytes, png_path, failures):
    fid = view["id"]
    root = ElementTree.fromstring(svg_bytes)
    box = panel_box(root)
    page = Page(figure, box)
    layer = next(l for l in figure["layers"] if l["geom"]["kind"] == "vector")
    rows = table_rows(figure, layer["table"])
    drawn = drawn_arrows(root)
    recorded = {g["id"]: g["outcome"] for g in record.get("glyphs", []) if g["layer"] == layer["id"]}
    image = Image.open(png_path).convert("RGB")
    rec = {"id": fid, "kind": layer["vector"]["kind"], "length": layer["vector"]["display"]["length"]["kind"],
           "anchor": layer["vector"]["display"].get("anchor", "tail"), "rows": len(rows),
           "outcomes": {}, "vertices_checked": 0, "largest_vertex_error": 0.0, "png_samples": 0,
           "png_max_channel_difference": 0, "drawn_lengths": []}
    seen_error = 0.0

    def compare(found, expected, what):
        nonlocal seen_error
        if len(found) != len(expected):
            failures.append(f"{fid} {what}: {len(found)} vertices for {len(expected)}")
            return
        for f, e in zip(found, expected):
            rec["vertices_checked"] += 1
            seen_error = max(seen_error, abs(f[0] - e[0]), abs(f[1] - e[1]))
            if not near(f, e):
                failures.append(f"{fid} {what}: {f} is not the oracle's {e}")

    for row in rows:
        rid = row["id"]
        expected = oracle_arrow(page, layer, row)
        outcome = expected["outcome"]
        rec["outcomes"][outcome] = rec["outcomes"].get(outcome, 0) + 1
        if recorded.get(rid) != outcome:
            failures.append(f"{fid} `{rid}`: recorded {recorded.get(rid)!r}, the oracle says {outcome!r}")
        if outcome not in ("drawn", "clipped"):
            if rid in drawn:
                failures.append(f"{fid} `{rid}`: drawn though it is {outcome}")
            continue
        group = drawn.get(rid)
        if group is None:
            failures.append(f"{fid} `{rid}`: not drawn")
            continue
        if group["outcome"] != outcome:
            failures.append(f"{fid} `{rid}`: the SVG says {group['outcome']}, the oracle {outcome}")
        rec["drawn_lengths"].append(round(expected["length"], 6))
        parts = group["parts"]
        if expected["shaft"] is None:
            if "shaft" in parts:
                failures.append(f"{fid} `{rid}`: a shaft on an arrow no longer than its head")
        else:
            if "shaft" not in parts:
                failures.append(f"{fid} `{rid}`: no shaft")
            else:
                compare(path_points(parts["shaft"].get("d")), expected["shaft"], f"`{rid}` shaft")
        if expected["head"] is None:
            if "head" in parts:
                failures.append(f"{fid} `{rid}`: a head on a headless axis")
        elif "head" not in parts:
            failures.append(f"{fid} `{rid}`: no head")
        else:
            compare(path_points(parts["head"].get("d")), expected["head"], f"`{rid}` head")
        # The PNG is the same scene: the shaft's middle is in the shaft's colour.
        if outcome == "drawn" and expected["shaft"] is not None and "shaft" in parts:
            (x0, y0), (x1, y1) = expected["shaft"]
            if math.hypot(x1 - x0, y1 - y0) >= 6.0:
                colour = hex_rgb(parts["shaft"].get("stroke"))
                mx, my = 0.5 * (x0 + x1) * SCALE, 0.5 * (y0 + y1) * SCALE
                pixel = image.getpixel((int(mx), int(my)))
                difference = max(abs(a - b) for a, b in zip(pixel, colour))
                rec["png_samples"] += 1
                rec["png_max_channel_difference"] = max(rec["png_max_channel_difference"], difference)
    rec["largest_vertex_error"] = round(seen_error, 6)
    stray = set(drawn) - {r["id"] for r in rows}
    if stray:
        failures.append(f"{fid}: arrows drawn for rows the table does not hold: {sorted(stray)}")
    expect = fixture.get("expect", {})
    if "outcomes" in expect:
        for rid, outcome in expect["outcomes"].items():
            if recorded.get(rid) != outcome:
                failures.append(f"{fid} `{rid}`: {recorded.get(rid)!r} where the fixture states {outcome!r}")
    if "orthogonal_to_radius" in expect:
        centre = (page.at(0, expect["orthogonal_to_radius"][0]), page.at(1, expect["orthogonal_to_radius"][1]))
        worst = 0.0
        for row in rows:
            e = oracle_arrow(page, layer, row)
            if e["outcome"] != "drawn":
                continue
            radius = (e["tail"][0] - centre[0], e["tail"][1] - centre[1])
            along = (e["tip"][0] - e["tail"][0], e["tip"][1] - e["tail"][1])
            cosine = (radius[0] * along[0] + radius[1] * along[1]) / (math.hypot(*radius) * math.hypot(*along))
            worst = max(worst, abs(cosine))
        rec["largest_cosine_to_radius"] = worst
        x, y, w, h = box
        rec["panel_unit_ratio"] = (w / 6.0) / (h / 6.0)
    if expect.get("headless"):
        rec["heads_drawn"] = sum(1 for g in drawn.values() if "head" in g["parts"])
    if "same_line" in expect:
        a, b = (oracle_arrow(page, layer, next(r for r in rows if r["id"] == rid)) for rid in expect["same_line"])
        da = (a["tip"][0] - a["tail"][0], a["tip"][1] - a["tail"][1])
        db = (b["tip"][0] - b["tail"][0], b["tip"][1] - b["tail"][1])
        rec["negated_axis_is_the_same_line"] = near(da, (-db[0], -db[1]), 1e-9)
    # The states the figure keeps, as its own table and stat say.
    states = column(figure, layer["stat"]["source_table"], "state")
    rec["states"] = {s: states.count(s) for s in sorted(set(states))}
    rec["stat"] = {k: layer["stat"]["parameters"][k] for k in ("supplied", "eligible", "selected", "drawn")}
    rec["algorithm"] = layer["stat"]["algorithm"]
    rec["state_layers"] = sorted(l["id"] for l in figure["layers"] if l["geom"]["kind"] == "point")
    rec["legend_says_length"] = layer["vector"]["display"]["length"]["kind"] != "signed_raw" and any(
        word in svg_bytes.decode() for word in ("(direction only)", "(fixed length)"))
    rec["rendered_notes"] = record.get("rendered_notes", [])
    return rec


# ---- raising ------------------------------------------------------------------------------------


def check_raising(fixture, raised, failures):
    by_id = {r["id"]: r for r in raised}
    cases = {c["id"]: c for c in fixture["raise"]}
    out = []
    for cid, case in cases.items():
        got = by_id[cid]
        rec = {"id": cid, "how": case["how"], "sense": case["sense"], "refusal": got.get("refusal")}
        if "expect_refusal" in case:
            rec["refused_by_name"] = got.get("refusal") is not None and case["expect_refusal"] in got["refusal"]
            if not rec["refused_by_name"]:
                failures.append(f"raise {cid}: {got.get('refusal')!r} does not name {case['expect_refusal']!r}")
            # numpy agrees the metric is not positive definite.
            if "positive definite" in case["expect_refusal"]:
                rec["numpy_smallest_eigenvalue"] = float(np.linalg.eigvalsh(np.array(case["g"])).min())
            out.append(rec)
            continue
        g, b, on = np.array(case["g"]), np.array(case["b"]), case["selected"]
        sign = 1.0 if case["sense"] == "ascent" else -1.0
        if case["how"] == "restricted_then_raised":
            v = np.linalg.solve(g[np.ix_(on, on)], b[on])
            expected, omitted, norm = sign * v, np.array([]), math.sqrt(max(float(b[on] @ v), 0.0))
        else:
            v = np.linalg.solve(g, b)
            rest = [i for i in range(len(b)) if i not in on]
            expected, omitted, norm = sign * v[on], sign * v[rest], math.sqrt(float(b @ v))
        error = max(
            float(np.max(np.abs(np.array(got["components"]) - expected))) if len(expected) else 0.0,
            float(np.max(np.abs(np.array(got["omitted"]) - omitted))) if len(omitted) else 0.0,
            abs(got["norm"] - norm))
        rec.update({"components": got["components"], "omitted": got["omitted"], "norm": got["norm"],
                    "error_against_numpy": error})
        if error > 1e-12:
            failures.append(f"raise {cid}: {error:.2e} from numpy.linalg.solve")
        out.append(rec)
    # One tangent in two charts: y components are A^-1 x components; norm and pairing agree.
    for cid, case in cases.items():
        if "chart_of" not in case:
            continue
        x, y = by_id[case["chart_of"]], by_id[cid]
        a = np.array(case["a"])
        pushed = np.linalg.solve(a, np.array(x["components"]))
        rec = next(r for r in out if r["id"] == cid)
        rec["chart_change"] = {
            "component_error": float(np.max(np.abs(pushed - np.array(y["components"])))),
            "norm_difference": abs(x["norm"] - y["norm"]),
            "pairing_difference": abs(float(np.array(cases[case["chart_of"]]["b"]) @ np.array(x["components"]))
                                      - float(np.array(case["b"]) @ np.array(y["components"]))),
        }
        if max(rec["chart_change"].values()) > 1e-12:
            failures.append(f"raise {cid}: the tangent differs between charts: {rec['chart_change']}")
    return out


# ---- real artifacts -----------------------------------------------------------------------------


def real_artifacts(root, layer_dir, binary, scratch, failures):
    """`mantra plot vectors` on an exploration and a geometry report run here."""
    figures_dir = layer_dir / "figures"
    out = {}

    def plot(fid, *args):
        spec = figures_dir / f"{fid}.figure.json"
        run(binary, "plot", "vectors", *args, "--output", spec, cwd=root)
        return json.loads(spec.read_text())

    # A scrambled-Sobol' exploration with its differentials retained: the frozen bundle the
    # figures are built from (a bundle carries its run's id and time), held to a run of the same
    # request made now.
    fx = layer_dir / "fixtures"
    bundle = Path("validation/vectors/fixtures/activity.bundle")
    live = scratch / "activity.bundle"
    run(binary, "explore", fx / "simple.model.json", fx / "simple.events.json",
        layer_dir / "fixtures" / "activity.request.json", "--bundle", live, "--overwrite", cwd=root)
    run(binary, "verify-bundle", bundle, cwd=root)

    def read_points(directory):
        return [json.loads(l) for l in (directory / "points.ndjson").read_text().splitlines() if "stream_header" not in l]

    report = json.loads((root / bundle / "report.json").read_text())
    points = read_points(root / bundle)
    drift = 0.0
    for frozen, now in zip(points, read_points(live)):
        for a, b in zip(frozen["axis_gradient"] + frozen["axis_values"] + [frozen["value"]],
                        now["axis_gradient"] + now["axis_values"] + [now["value"]]):
            drift = max(drift, abs(a - b) / max(1.0, abs(a)))
    out["frozen_bundle"] = {"points": len(points), "largest_relative_difference_from_a_run_now": drift}
    if drift > 1e-9 or len(points) != len(read_points(live)):
        failures.append(f"real: the frozen exploration is not what the request gives now ({drift:.2e})")
    names = [a["coordinate"] for a in report["axes"]]
    ia, ib = names.index("log_CL"), names.index("log_V")
    # The geometry report whose information raises them: the same model and events.
    geometry_path = scratch / "geometry.json"
    run(binary, "geometry", fx / "simple.model.json", fx / "simple.events.json", "--request",
        layer_dir / "fixtures" / "geometry.request.json", "--output", geometry_path, cwd=root)
    geometry = json.loads(geometry_path.read_text())

    refusal = subprocess.run([str(binary), "plot", "vectors", str(bundle), "--from", "gradients", "--axes", "log_CL,log_V"],
                             capture_output=True, cwd=root)
    out["bare_covector_refused"] = refusal.returncode != 0 and "a differential is not a tangent" in refusal.stderr.decode()
    if not out["bare_covector_refused"]:
        failures.append("real: a bare covector was drawn")

    euclid = plot("real.gradients", bundle, "--from", "gradients", "--axes", "log_CL,log_V",
                  "--representation", "identity-chart-euclidean")
    rows = table_rows(euclid, "vectors")
    worst = 0.0
    for row, point in zip(rows, sorted(points, key=lambda p: p["point_id"])):
        g = point.get("axis_gradient")
        if g is None:
            continue
        worst = max(worst, abs(row["u"] - g[ia]), abs(row["v"] - g[ib]),
                    abs(row["x"] - point["axis_values"][ia]), abs(row["y"] - point["axis_values"][ib]))
    layer = euclid["layers"][0]
    out["gradients"] = {
        "design": report["design"], "points": len(points), "rows": len(rows),
        "largest_difference_from_the_point_table": worst,
        "kind": layer["vector"]["kind"], "representation": layer["vector"].get("representation"),
        "restriction": layer["vector"]["restriction"], "objective": euclid["provenance"].get("objective"),
        "quantity": layer["vector"]["quantity"], "chart": layer["vector"]["chart"],
        "notes_name_the_treatments": any(report["nuisance_treatment"] in n and report["random_effect_treatment"] in n
                                         for n in euclid["notes"]),
        "sources": [s["kind"] for s in euclid["provenance"]["sources"]],
        "stat": {k: layer["stat"]["parameters"][k] for k in ("supplied", "eligible", "selected", "drawn")},
    }
    if worst != 0.0 or len(rows) != len(points):
        failures.append(f"real gradients: the table differs from the point table ({worst})")

    # The same exploration with rows it cannot qualify: failed, without a gradient, not converged.
    edited = scratch / "edited.bundle"
    edited.mkdir()
    lines = (root / bundle / "points.ndjson").read_text().splitlines()
    header, body = lines[0], [json.loads(l) for l in lines[1:]]
    body[1].update({"status": "evaluation_failed", "value": None, "failure": "a mode search failed"})
    body[1].pop("axis_gradient", None)
    body[2].pop("axis_gradient", None)
    body[2]["gradient_failure"] = "the adjoint solve failed"
    body[3]["status"] = "profile_not_converged"
    text = "\n".join([header] + [json.dumps(p, separators=(",", ":")) for p in body]) + "\n"
    (edited / "points.ndjson").write_bytes(text.encode())
    edited_report = copy.deepcopy(report)
    edited_report["point_table"]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    (edited / "report.json").write_bytes(json.dumps(edited_report).encode())
    kept = plot("real.gradients_states", edited / "report.json", "--from", "gradients", "--axes", "log_CL,log_V",
                "--representation", "identity-chart-euclidean", "--points", edited / "points.ndjson")
    states = column(kept, "vectors", "state")
    out["gradient_states"] = {
        "rows": len(states), "states": {s: states.count(s) for s in sorted(set(states))},
        "arrows": len(table_rows(kept, "arrows")),
        "note": kept["notes"][0],
    }
    if out["gradient_states"]["states"] != {"failed_derivative": 2, "unqualified": 1, "valid": len(points) - 3} \
            or out["gradient_states"]["arrows"] != len(points) - 3 or len(states) != len(points):
        failures.append(f"real gradients: states {out['gradient_states']}")

    raised = plot("real.gradients_raised", bundle, "--from", "gradients", "--axes", "log_CL,log_V",
                  "--metric", geometry_path, "--sense", "descent")
    info = geometry["information"]
    ga, gb = info["parameters"].index("log_CL"), info["parameters"].index("log_V")
    block = np.array(info["values"])[np.ix_([ga, gb], [ga, gb])]
    worst, worst_norm = 0.0, 0.0
    for row, point in zip(table_rows(raised, "vectors"), sorted(points, key=lambda p: p["point_id"])):
        b = np.array([point["axis_gradient"][ia], point["axis_gradient"][ib]])
        v = -np.linalg.solve(block, b)
        size = max(1.0, float(np.max(np.abs(v))))
        worst = max(worst, abs(row["u"] - v[0]) / size, abs(row["v"] - v[1]) / size)
        worst_norm = max(worst_norm, abs(row["full_norm"] - math.sqrt(float(-b @ v))) / max(1.0, row["full_norm"]))
    layer = raised["layers"][0]
    out["raised"] = {
        "largest_relative_difference_from_numpy": worst, "largest_relative_norm_difference": worst_norm,
        "kind": layer["vector"]["kind"], "sense": layer["vector"]["sense"],
        "restriction": layer["vector"]["restriction"], "metric": layer["vector"]["metric"],
        "quantity": layer["vector"]["quantity"],
        "never_called_natural_gradient": "natural gradient" not in json.dumps(raised).lower(),
        "sources": [s["kind"] for s in raised["provenance"]["sources"]],
    }
    if worst > 1e-10 or worst_norm > 1e-10 or not out["raised"]["never_called_natural_gradient"]:
        failures.append(f"real raised: {out['raised']}")

    # Geodesic initial tangents: unit metric norm, kept when the path from one fails.
    g = np.array(info["values"])
    chart = [c["parameter"] for c in geometry["evaluation_coordinates"]]
    probes = geometry["geodesic_probes"]["probes"]
    norms = [float(np.array(b["initial_tangent"]) @ g @ np.array(b["initial_tangent"])) for p in probes for b in p["branches"]]
    tangents = plot("real.tangents", geometry_path, "--from", "tangents", "--axes", "log_CL,log_V")
    ca, cb = chart.index("log_CL"), chart.index("log_V")
    worst = 0.0
    by_id = {r["id"]: r for r in table_rows(tangents, "vectors")}
    for p in probes:
        for b in p["branches"]:
            row = by_id[f"direction {p['direction_index']}{'-' if b['sign'] < 0 else '+'}"]
            worst = max(worst, abs(row["u"] - b["initial_tangent"][ca]), abs(row["v"] - b["initial_tangent"][cb]),
                        abs(row["x"] - b["initial_coordinates"][ca]), abs(row["y"] - b["initial_coordinates"][cb]))
    failed = copy.deepcopy(geometry)
    first = failed["geodesic_probes"]["probes"][0]["branches"][0]
    first["status"] = "failed"
    first["termination"] = {"reason": "metric_failure", "time": 0.0, "coordinates": None,
                            "message": "the metric lost positive definiteness"}
    failed_path = scratch / "failed.json"
    failed_path.write_bytes((json.dumps(failed)).encode())
    after = plot("real.tangents_failed_path", failed_path, "--from", "tangents", "--axes", "log_CL,log_V")
    out["tangents"] = {
        "branches": len(norms), "largest_departure_of_the_metric_norm_from_one": max(abs(n - 1.0) for n in norms),
        "largest_difference_from_the_report": worst,
        "kind": tangents["layers"][0]["vector"]["kind"], "omitted_axes": tangents["layers"][0]["vector"]["omitted_axes"],
        "restriction": tangents["layers"][0]["vector"]["restriction"],
        "arrows_after_a_path_failed": len(table_rows(after, "arrows")),
        "failed_path_is_noted": any("ended as `metric_failure`" in n and "is drawn" in n for n in after["notes"]),
    }
    if worst != 0.0 or out["tangents"]["arrows_after_a_path_failed"] != len(norms) \
            or not out["tangents"]["failed_path_is_noted"] or out["tangents"]["largest_departure_of_the_metric_norm_from_one"] > 1e-9:
        failures.append(f"real tangents: {out['tangents']}")

    # Natural-scale tangents: an approximation of the log chart's pushforward exp(c) v.
    natural = plot("real.natural_tangents", geometry_path, "--from", "natural-tangents", "--axes", "CL,V")
    worst = 0.0
    by_id = {r["id"]: r for r in table_rows(natural, "vectors")}
    for p in probes:
        for b in p["branches"]:
            row = by_id[f"direction {p['direction_index']}{'-' if b['sign'] < 0 else '+'}"]
            for name, key, k in (("u", "x", ca), ("v", "y", cb)):
                exact = math.exp(b["initial_coordinates"][k]) * b["initial_tangent"][k]
                worst = max(worst, abs(row[name] - exact) / abs(exact))
                worst = max(worst, abs(row[key] - math.exp(b["initial_coordinates"][k])) / row[key])
    unavailable = copy.deepcopy(geometry)
    branches = unavailable["geodesic_probes"]["probes"][0]["branches"]
    branches[0]["natural_scale_tangent"] = []
    branches[0]["natural_scale_tangent_failure"] = "the chart map failed at the shifted point"
    branches[1]["natural_scale_tangent"] = []
    unavailable_path = scratch / "unavailable.json"
    unavailable_path.write_bytes((json.dumps(unavailable)).encode())
    partial = plot("real.natural_tangents_unavailable", unavailable_path, "--from", "natural-tangents", "--axes", "CL,V")
    states = column(partial, "vectors", "state")
    out["natural_tangents"] = {
        "largest_relative_difference_from_the_exact_pushforward": worst,
        "approximate": natural["layers"][0]["vector"].get("approximate"),
        "states_when_unavailable": {s: states.count(s) for s in sorted(set(states))},
        "unavailable_rows_have_no_components": all(
            r["u"] is None and r["v"] is None for r in table_rows(partial, "vectors") if r["state"] != "valid"),
    }
    if worst > 1e-6 or not out["natural_tangents"]["approximate"] \
            or out["natural_tangents"]["states_when_unavailable"] != {"failed_derivative": 1, "missing": 1, "valid": len(norms) - 2} \
            or not out["natural_tangents"]["unavailable_rows_have_no_components"]:
        failures.append(f"real natural tangents: {out['natural_tangents']}")

    # Weak-direction steps: displacements to the report's point plus the step.
    steps = plot("real.displacements", geometry_path, "--from", "displacements", "--axes", "log_CL,log_V")
    worst, count = 0.0, 0
    arrows = {r["id"]: r for r in table_rows(steps, "arrows")}
    point = [c["value"] for c in geometry["evaluation_coordinates"]]
    for p in geometry["weak_direction_probes"]:
        for b in p["branches"]:
            row = arrows[f"direction {p['direction_index']} {p['scaling']}{'-' if b['sign'] < 0 else '+'}"]
            count += 1
            worst = max(worst, abs(row["xend"] - (point[ca] + b["chart_delta"][ca])),
                        abs(row["yend"] - (point[cb] + b["chart_delta"][cb])))
    out["displacements"] = {"steps": count, "largest_difference_from_the_report": worst,
                            "kind": steps["layers"][0]["vector"]["kind"],
                            "length": steps["layers"][0]["vector"]["display"]["length"]}
    if worst > 1e-15 or out["displacements"]["kind"] != "displacement":
        failures.append(f"real displacements: {out['displacements']}")

    # Eigendirections against numpy, each a headless axis.
    axes = plot("real.eigenaxes", geometry_path, "--from", "eigenaxes", "--axes", "log_CL,log_V",
                "--anchor", "middle", "--length-px", "44")
    values, vectors = np.linalg.eigh(g)
    worst = 0.0
    for row in table_rows(axes, "vectors"):
        k = int(np.argmin(np.abs(values - row["magnitude"])))
        v = vectors[:, k]
        mine = np.array([row["u"], row["v"]])
        theirs = np.array([v[ca], v[cb]])
        worst = max(worst, min(float(np.max(np.abs(mine - theirs))), float(np.max(np.abs(mine + theirs)))),
                    abs(values[k] - row["magnitude"]) / values[k])
    out["eigenaxes"] = {"directions": len(values), "largest_difference_from_numpy_up_to_sign": worst,
                        "head": axes["layers"][0]["vector"]["display"]["head"],
                        "sense": axes["layers"][0]["vector"]["sense"]}
    if worst > 1e-8 or out["eigenaxes"]["head"] != "headless":
        failures.append(f"real eigenaxes: {out['eigenaxes']}")
    return out


# ---- grid differentials over their surface (milestone 4) ----------------------------------------


def grid_differentials(root, layer_dir, binary, scratch, failures):
    """A tensor grid's `grid_differential` drawn over its own surface by `mantra plot slice --vectors`."""
    figures_dir = layer_dir / "figures"
    fx = layer_dir / "fixtures"
    out = {}

    def slice_plot(fid, source, *args):
        spec = figures_dir / f"{fid}.figure.json"
        run(binary, "plot", "slice", source, *args, "--output", spec, cwd=root)
        return json.loads(spec.read_text())

    def read_points(directory):
        return [json.loads(l) for l in (directory / "points.ndjson").read_text().splitlines()
                if "stream_header" not in l]

    # The frozen bundle the figures are drawn from, held to a run of its request made now; and the
    # same request without the summary, whose table is the same with no gradient in it.
    bundle = Path("validation/vectors/fixtures/grid.bundle")
    run(binary, "verify-bundle", bundle, cwd=root)
    live = scratch / "grid.bundle"
    run(binary, "explore", fx / "simple.model.json", fx / "simple.events.json", fx / "grid.request.json",
        "--bundle", live, "--overwrite", cwd=root)
    request = json.loads((fx / "grid.request.json").read_text())
    request["summaries"] = []
    bare_request = scratch / "grid_bare.request.json"
    bare_request.write_bytes(json.dumps(request).encode())
    bare = scratch / "grid_bare.bundle"
    run(binary, "explore", fx / "simple.model.json", fx / "simple.events.json", bare_request,
        "--bundle", bare, "--overwrite", cwd=root)
    report = json.loads((root / bundle / "report.json").read_text())
    points = read_points(root / bundle)
    now, without = read_points(live), read_points(bare)
    drift = 0.0
    for frozen, fresh in zip(points, now):
        for a, b in zip(frozen["axis_gradient"] + frozen["axis_values"] + [frozen["value"]],
                        fresh["axis_gradient"] + fresh["axis_values"] + [fresh["value"]]):
            drift = max(drift, abs(a - b) / max(1.0, abs(a)))
    stripped = [{k: v for k, v in p.items() if k not in ("axis_gradient", "gradient_failure")} for p in now]
    summary = next(x for x in report["summaries"] if x["kind"] == "grid_differential")
    out["bundle"] = {
        "design": report["design"], "points": len(points),
        "largest_relative_difference_from_a_run_now": drift,
        "summary": {k: summary[k] for k in ("coordinates", "points_total", "points_with_gradient",
                                             "points_gradient_failed", "points_failed")},
        "gradient": summary["gradient"],
        "opt_out_table_is_the_table_without_gradients": stripped == without,
        "opt_out_has_no_gradient": not any("axis_gradient" in p or "gradient_failure" in p for p in without),
    }
    if drift > 1e-9 or len(now) != len(points):
        failures.append(f"grid: the frozen exploration is not what the request gives now ({drift:.2e})")
    if not (out["bundle"]["opt_out_table_is_the_table_without_gradients"] and out["bundle"]["opt_out_has_no_gradient"]):
        failures.append("grid: the summary changed the point table beyond adding gradients")

    # The oracle: the derivative of the plotted surface, from the grid's own values. A central
    # difference over two steps has four times the error of one over one step (second order), and
    # their Richardson combination removes that leading term, leaving at most a tenth of it (what
    # remains is the next term and the values' own rounding): a retained
    # gradient that were not the surface's derivative would not converge to it.
    values = [np.array(report["axes"][k]["values"]) for k in (0, 1)]
    n = len(values[0])
    f = np.zeros((n, n))
    g = np.zeros((n, n, 2))
    for p in points:
        i, j = p["grid_index"]
        f[i, j] = p["value"]
        g[i, j] = p["axis_gradient"]
    convergence = []
    for k in (0, 1):
        one = two = rich = 0.0
        for i in range(2, n - 2):
            for j in range(n):
                at = (lambda d: (i + d, j)) if k == 0 else (lambda d: (j, i + d))
                h = values[k][i + 1] - values[k][i]
                d1 = (f[at(1)] - f[at(-1)]) / (2 * h)
                d2 = (f[at(2)] - f[at(-2)]) / (4 * h)
                exact = g[at(0)][k]
                size = max(1.0, abs(exact))
                one = max(one, abs(d1 - exact) / size)
                two = max(two, abs(d2 - exact) / size)
                rich = max(rich, abs((4 * d1 - d2) / 3 - exact) / size)
        convergence.append({"axis": report["axes"][k]["coordinate"], "step": float(values[k][1] - values[k][0]),
                            "one_step_error": one, "two_step_error": two, "ratio": two / one,
                            "richardson_error": rich})
        if not (3.8 < two / one < 4.2) or rich > 1e-4 or rich > one / 10:
            failures.append(f"grid: the retained gradient is not the surface's derivative along axis {k}: {convergence[-1]}")
    out["central_differences"] = convergence

    # Over the surface: each arrow at its own grid point, joined by point id.
    names = [a["coordinate"] for a in report["axes"]]
    overlay = slice_plot("real.grid_overlay", bundle, "--view", "filled-contours", "--vectors",
                         "--representation", "identity-chart-euclidean")
    by_id = {p["point_id"]: p for p in points}
    worst, joined = 0.0, 0
    for row in table_rows(overlay, "vectors"):
        p = by_id.get(int(row["id"]))
        if p is None:
            continue
        joined += 1
        worst = max(worst, abs(row["x"] - p["axis_values"][0]), abs(row["y"] - p["axis_values"][1]),
                    abs(row["u"] - p["axis_gradient"][0]), abs(row["v"] - p["axis_gradient"][1]))
    padded = [[float(v[0] - (v[1] - v[0]) / 2), float(v[-1] + (v[-1] - v[-2]) / 2)] for v in values]
    layer = next(l for l in overlay["layers"] if l["geom"]["kind"] == "vector")
    out["overlay"] = {
        "rows": len(table_rows(overlay, "vectors")), "joined_by_point_id": joined,
        "largest_difference_from_the_point_table": worst,
        "panel_reaches_half_a_step_past_the_grid": [overlay["x"].get("limits"), overlay["y"].get("limits")] == padded,
        "anchor": layer["vector"]["display"]["anchor"], "length": layer["vector"]["display"]["length"]["kind"],
        "axes": names,
        "notes_once": len(overlay["notes"]) == len(set(overlay["notes"])),
    }
    if worst != 0.0 or joined != len(points) or not out["overlay"]["panel_reaches_half_a_step_past_the_grid"] \
            or out["overlay"]["anchor"] != "middle" or not out["overlay"]["notes_once"]:
        failures.append(f"grid overlay: {out['overlay']}")
    # Drawn in the theme's ink over a halo: every shaft in the text colour.
    svg = scratch / "grid_overlay.svg"
    run(binary, "plot", "render", figures_dir / "real.grid_overlay.figure.json", "--format", "svg",
        "--output", svg, cwd=root)
    tree = ElementTree.parse(svg)
    shafts = [e for e in tree.iter(f"{SVG_NS}path") if e.get("data-part") == "shaft"]
    halos = [e for e in tree.iter(f"{SVG_NS}path") if e.get("data-halo") == "true"]
    out["overlay"]["shaft_colours"] = sorted({e.get("stroke") for e in shafts})
    out["overlay"]["halos"] = len(halos)
    if out["overlay"]["shaft_colours"] != ["#1A1A1A"] or len(halos) != len(shafts):
        failures.append(f"grid overlay ink: {out['overlay']['shaft_colours']}, {len(halos)} halos for {len(shafts)} shafts")

    # A point whose gradient failed keeps its row and its reason, drawn as a mark over the surface;
    # a thinned overlay keeps every row in the table.
    edited = scratch / "grid_edited.bundle"
    edited.mkdir()
    lines = (root / bundle / "points.ndjson").read_text().splitlines()
    header, body = lines[0], [json.loads(l) for l in lines[1:]]
    body[40].pop("axis_gradient", None)
    body[40]["gradient_failure"] = "the adjoint solve failed"
    text = "\n".join([header] + [json.dumps(p, separators=(",", ":")) for p in body]) + "\n"
    (edited / "points.ndjson").write_bytes(text.encode())
    edited_report = copy.deepcopy(report)
    edited_report["point_table"]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    (edited / "report.json").write_bytes(json.dumps(edited_report).encode())
    failed = slice_plot("real.grid_failed_gradient", edited / "report.json", "--points", edited / "points.ndjson",
                        "--view", "contours", "--vectors", "--representation", "identity-chart-euclidean",
                        "--stride", "2,2")
    states = column(failed, "vectors", "state")
    out["failed_gradient"] = {
        "rows": len(states), "states": {s: states.count(s) for s in sorted(set(states))},
        "arrows": len(table_rows(failed, "arrows")),
        "failed_row_kept_with_its_reason": any(
            r["state"] == "failed_derivative" and r["id"] == "40" for r in table_rows(failed, "vectors")),
    }
    # A stride of 2 keeps grid indices 0, 2, 4, 6, 8 on each axis: 25 rows, the failed one (4, 4) among them.
    if out["failed_gradient"]["states"] != {"failed_derivative": 1, "valid": len(points) - 1} \
            or out["failed_gradient"]["arrows"] != 24 or not out["failed_gradient"]["failed_row_kept_with_its_reason"]:
        failures.append(f"grid failed gradient: {out['failed_gradient']}")
    return out


# ---- main ---------------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    parser.add_argument("--example", default="./target/release/examples/vector_evidence")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    binary, example = (root / args.binary).resolve(), (root / args.example).resolve()
    layer = root / "validation" / "vectors"
    for sub in ["fixtures", "figures", "assets", "reports"]:
        (layer / sub).mkdir(parents=True, exist_ok=True)
    for old in (layer / "figures").glob("*.figure.json"):
        old.unlink()
    fx = fixtures()
    for f in fx:
        (layer / "fixtures" / f"{f['name']}.vectors.json").write_bytes((json.dumps(f, indent=1) + "\n").encode())
    run(example, layer / "fixtures", layer / "figures")
    built = json.loads((layer / "figures" / "builds.json").read_text())
    (layer / "figures" / "builds.json").unlink()
    builds = {b["id"]: b for b in built["builds"]}
    failures, records, refusals = [], [], []
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)

        def render(fid):
            spec = layer / "figures" / f"{fid}.figure.json"
            rel = str(spec.relative_to(root))
            renders, record = {}, None
            for fmt in ["svg", "png"]:
                a, c = scratch / f"{fid}-1.{fmt}", scratch / f"{fid}-2.{fmt}"
                for target in (a, c):
                    record = json.loads(run(binary, "plot", "render", rel, "--format", fmt, "--dpi", int(DPI),
                                            "--output", target, cwd=root))
                renders[fmt] = {"bytes": a.stat().st_size, "identical_on_rerun": a.read_bytes() == c.read_bytes()}
                if fid in GALLERY and fmt == "png":
                    (layer / "assets" / f"{fid.replace('.', '_')}.png").write_bytes(a.read_bytes())
            return rel, renders, record

        for f in fx:
            for view in f.get("views", []):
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
                rel, renders, record = render(view["id"])
                figure = json.loads((root / rel).read_text())
                validated = json.loads(run(binary, "plot", "validate", rel, cwd=root))
                migrated = json.loads(run(binary, "plot", "migrate", rel, cwd=root))
                rec = check_figure(f, view, figure, record, (scratch / f"{view['id']}-1.svg").read_bytes(),
                                   scratch / f"{view['id']}-1.png", failures)
                masked = b["masked_selected_ids"]
                rec.update({
                    "fixture": f["name"],
                    "valid": validated["valid"],
                    "round_trips": migrated == figure,
                    "row_order_invariant": b["digest"] == b["permuted_digest"] == validated["digest"],
                    "selection_ignores_values": b["resized_selected_ids"] == b["selected_ids"],
                    "selection_ignores_a_mask": masked == b["selected_ids"],
                    "selected_ids": b["selected_ids"],
                    "renders": renders,
                })
                for key, what in [("valid", "is not valid"), ("round_trips", "does not round-trip"),
                                  ("row_order_invariant", "depends on the row order"),
                                  ("selection_ignores_values", "selects by the rows' values"),
                                  ("selection_ignores_a_mask", "moves its selection when a row is masked")]:
                    if not rec[key]:
                        failures.append(f"{view['id']} {what}")
                if not all(r["identical_on_rerun"] for r in renders.values()):
                    failures.append(f"{view['id']}: a second render differs")
                if rec["png_max_channel_difference"] > 2:
                    failures.append(f"{view['id']}: a PNG shaft pixel is {rec['png_max_channel_difference']} from its colour")
                records.append(rec)
        by_id = {r["id"]: r for r in records}
        # A covector declared without its reading is refused by the specification itself.
        bare = json.loads((layer / "figures" / "covector.euclidean.figure.json").read_text())
        for l in bare["layers"]:
            if "vector" in l:
                l["vector"].pop("representation", None)
        bare_path = scratch / "bare.figure.json"
        bare_path.write_bytes((json.dumps(bare)).encode())
        # `plot validate` prints its verdict and exits non-zero on an invalid figure.
        refused = subprocess.run([str(binary), "plot", "validate", str(bare_path)], capture_output=True, cwd=root)
        verdict = json.loads(refused.stdout.decode()) if refused.stdout else {"valid": True, "problems": []}
        verdict["exit_code"] = refused.returncode
        ok = (not verdict["valid"] and verdict["exit_code"] != 0
              and any("a covector is not a tangent" in p for p in verdict.get("problems", [])))
        refusals.append({"id": "covector.bare", "refusal": "; ".join(verdict.get("problems", [])),
                         "expected": "a covector is not a tangent", "refused_by_name": ok})
        if not ok:
            failures.append(f"a bare covector validated: {verdict}")
        # The tangent and the displacement of the same numbers end at different points.
        t, d = by_id.get("log.tangent"), by_id.get("log.displacement")
        raising = check_raising(next(f for f in fx if f["name"] == "raising"), built["raised"], failures)
        real = real_artifacts(root, layer, binary, scratch, failures)
        real["grid"] = grid_differentials(root, layer, binary, scratch, failures)
        for fid in [p.name[:-len(".figure.json")] for p in sorted((layer / "figures").glob("real.*.figure.json"))]:
            _, renders, record = render(fid)
            real.setdefault("renders", {})[fid] = {
                "identical_on_rerun": all(r["identical_on_rerun"] for r in renders.values()),
                "outcomes": sorted({g["outcome"] for g in record.get("glyphs", [])}),
                "arrows": len(record.get("glyphs", [])),
            }
            if not real["renders"][fid]["identical_on_rerun"]:
                failures.append(f"{fid}: a second render differs")
    report = {
        "schema": "mantra.vectors-evidence/v1alpha1",
        "fixtures": [{"name": f["name"], "title": f["title"], "description": f["description"],
                      "rows": len(f.get("rows", [])), "views": [v["id"] for v in f.get("views", [])]} for f in fx],
        "figures": records,
        "refusals": refusals,
        "raising": raising,
        "real": real,
        "tangent_and_displacement_lengths_differ": bool(t and d and t["drawn_lengths"] != d["drawn_lengths"]),
        "gallery": GALLERY,
        "dpi": DPI,
    }
    evidence_provenance.stamp(report, root)
    (layer / "reports" / "vectors.json").write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    if failures:
        raise SystemExit("vector evidence:\n  " + "\n  ".join(failures))
    print(f"vector evidence: {len(records)} figures, {len(refusals)} refusals, {len(raising)} raises, "
          f"{len(real['renders'])} real-artifact figures, all checks hold")


if __name__ == "__main__":
    main()
