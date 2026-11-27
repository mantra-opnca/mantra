#!/usr/bin/env python3
"""The contour-view evidence of issue #351 (`validation/contours/README.md`).

Writes the analytical grid fixtures (`validation/contours/fixtures/*.grid.json`), builds every view
of them with the production builder (the `contour_evidence` example, `mantra_plot::contour`), and
holds each figure to an oracle written here with NumPy that shares no code with the production
statistic: the crossings of every grid edge, the isoline segments from the classic sixteen-case
table with the asymptotic decider, their components by a graph search, and every band's area as the
difference of the two superlevel sets' areas, each from the case table's polygons. It checks the
analytical facts each fixture states (positions, enclosed areas, component and hole counts), that
every serialized band piece is simple, counterclockwise and that the pieces tile the grid, that the
figure is the same whatever order the grid's rows come in, that the canonical JSON round-trips
through `mantra plot migrate` and validates, and that the SVG and PNG drawn from it carry the
contract: band fills and line colours from the declared palette (computed here), the colour bar's
level ticks and extension marks, the field's gradient stops equal to the oracle's bilinear colours,
and PNG pixels sampled inside the bands and the field equal to the same colours. Writes
`validation/contours/reports/contours.json`, the figures under `validation/contours/figures/` and the
gallery under `validation/contours/assets/`, and fails on any claim the README makes that the run
does not hold.

    python3 validation/scripts/contours_evidence.py [ROOT] [--binary <path>] [--example <path>]
"""

import argparse
import hashlib
import json
import math
import re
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
GALLERY = [
    "circle.filled", "nested.filled", "diverging.gradient", "masked.filled",
    "transformed.gradient", "boundary.contours", "saddle.filled", "diverging.tiles",
]
SVG_NS = "{http://www.w3.org/2000/svg}"


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def run(binary, *args):
    completed = subprocess.run([binary, *args], capture_output=True)
    if completed.returncode != 0:
        raise SystemExit(f"{binary} {' '.join(args)}: {completed.stderr.decode().strip()}")
    return completed.stdout.decode()


# ---- fixtures ----------------------------------------------------------------------------------


def lin(a, b, n):
    return [a + (b - a) * k / (n - 1) for k in range(n)]


def vertices(xs, ys, f):
    return [[x, y, f(x, y)] for y in ys for x in xs]


def fixtures():
    """Each fixture: the grid, its views, and the analytical facts it states."""
    out = []
    plane = lin(0.0, 1.0, 11)
    out.append({
        "name": "plane", "title": "A plane: parallel straight isolines",
        "description": "f = 0.6 x + 0.3 y: every isoline is the straight line 0.6 x + 0.3 y = c, open at the grid's sides",
        "vertices": vertices(plane, lin(0.0, 1.0, 9), lambda x, y: 0.6 * x + 0.3 * y),
        "views": [{"id": "plane.contours", "view": "contours", "levels": "0.15,0.3,0.45,0.6,0.75"}],
        "expect": {"line": "0.6*x+0.3*y", "levels": {"0.15": [1, 0], "0.3": [1, 0], "0.45": [1, 0],
                                                       "0.6": [1, 0], "0.75": [1, 0]}},
    })
    circle = lin(-1.0, 1.0, 21)
    # The radial fixtures declare an equal aspect (issue #360): their rings are drawn as circles.
    circle_views = [
        {"id": "circle.filled", "view": "filled_contours", "levels": "0.2,0.45,0.8", "aspect": "equal"},
        {"id": "circle.contours", "view": "contours", "levels": "0.2,0.45,0.8", "aspect": "equal"},
        {"id": "circle.gradient", "view": "gradient_contours", "levels": "0.2,0.45,0.8", "aspect": "equal"},
    ]
    out.append({
        "name": "circle", "title": "A paraboloid: closed rings",
        "description": "f = x^2 + y^2: each level c < 1 is one closed ring around the minimum, enclosing nearly pi c",
        "vertices": vertices(circle, circle, lambda x, y: x * x + y * y),
        "views": circle_views,
        "expect": {"disc_area": True, "levels": {"0.2": [1, 1], "0.45": [1, 1], "0.8": [1, 1]},
                   "bands": [[1, 0], [1, 1], [1, 1], [1, 1]]},
    })
    rev = vertices(circle, circle, lambda x, y: x * x + y * y)
    rev.reverse()
    out.append({
        "name": "reversed", "title": "The paraboloid on reversed axes",
        "description": "the paraboloid's vertices listed in descending order and both scales drawn high to low: the same statistic, mirrored on the page",
        "x": {"label": "x", "reverse": True}, "y": {"label": "y", "reverse": True},
        "vertices": rev,
        "views": [{"id": "reversed.filled", "view": "filled_contours", "levels": "0.2,0.45,0.8"},
                  {"id": "reversed.gradient", "view": "gradient_contours", "levels": "0.2,0.45,0.8"}],
        "expect": {"same_as": "circle", "levels": {"0.2": [1, 1], "0.45": [1, 1], "0.8": [1, 1]},
                   "bands": [[1, 0], [1, 1], [1, 1], [1, 1]]},
    })
    third = [-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0]
    out.append({
        "name": "saddle", "title": "A bilinear saddle: both decider outcomes",
        "description": "f = x y: the central cell's saddle value is 0, below the level 0.05 (its above corners kept apart) and above -0.05 (joined)",
        "vertices": vertices(third, third, lambda x, y: x * y),
        "views": [{"id": "saddle.contours", "view": "contours", "levels": "-0.05,0.05"},
                  {"id": "saddle.filled", "view": "filled_contours", "levels": "-0.05,0.05",
                   "palette": "diverging", "midpoint": 0.0}],
        "expect": {"levels": {"-0.05": [2, 0], "0.05": [2, 0]}, "bands": [[2, 0], [1, 0], [2, 0]]},
    })
    xs = [0.0, 0.1, 0.3, 0.7, 1.5, 3.1]
    ys = [0.0, 0.2, 0.5, 1.1, 2.3]
    out.append({
        "name": "nonuniform", "title": "Nonuniform axes",
        "description": "f = sin x + y / 2 on x = 0, 0.1, 0.3, 0.7, 1.5, 3.1 and y = 0, 0.2, 0.5, 1.1, 2.3",
        "vertices": vertices(xs, ys, lambda x, y: math.sin(x) + 0.5 * y),
        "views": [{"id": "nonuniform.contours", "view": "contours", "levels": "0.3,0.8,1.3"},
                  {"id": "nonuniform.filled", "view": "filled_contours", "levels": "0.3,0.8,1.3"}],
        "expect": {},
    })
    ints = [0.0, 1.0, 2.0, 3.0, 4.0]
    out.append({
        "name": "exact", "title": "Vertices and an edge exactly on a level",
        "description": "f = min(x + y, 4) on integers: the levels 2 and 4 pass through vertices, and 4 is a plateau's whole edge",
        "vertices": vertices(ints, ints, lambda x, y: min(x + y, 4.0)),
        "views": [{"id": "exact.contours", "view": "contours", "levels": "2,4"},
                  {"id": "exact.filled", "view": "filled_contours", "levels": "2,4"}],
        "expect": {"levels": {"2": [1, 0], "4": [1, 0]}, "bands": [[1, 0], [1, 0], [1, 0]]},
    })
    out.append({
        "name": "degenerate", "title": "A ridge exactly on a level",
        "description": "f = 1 - |x - 2| / 2: the ridge x = 2 is exactly the level 1, so its band has zero area and is dropped and counted",
        "vertices": vertices(ints, [0.0, 1.0, 2.0], lambda x, y: 1.0 - abs(x - 2.0) / 2.0),
        "views": [{"id": "degenerate.contours", "view": "contours", "levels": "0.5,1"},
                  {"id": "degenerate.filled", "view": "filled_contours", "levels": "0.5,1"}],
        "expect": {"levels": {"0.5": [2, 0], "1": [2, 0]}, "zero_band": 2},
    })
    s = lin(-2.0, 2.0, 21)

    def bumps(x, y):
        return sum(math.exp(-3.0 * ((x - cx) ** 2 + (y - cy) ** 2)) for cx, cy in [(-1.0, -0.8), (1.0, -0.8), (0.0, 1.0)])
    out.append({
        "name": "disconnected", "title": "Three bumps: disconnected components",
        "description": "three Gaussian bumps, apart even at 0.1: the band below 0.1 is one component with three holes, the one between three rings, the one above 0.5 three discs",
        "vertices": vertices(s, s, bumps),
        "views": [{"id": "disconnected.filled", "view": "filled_contours", "levels": "0.1,0.5"}],
        "expect": {"bands": [[1, 3], [3, 3], [3, 0]]},
    })
    n = lin(-1.1, 1.1, 37)
    out.append({
        "name": "nested", "title": "Concentric waves: nested rings and holes",
        "description": "f = cos(2 pi r) on [-1.1, 1.1]^2: discs, annuli and the square's corners alternate",
        "vertices": vertices(n, n, lambda x, y: math.cos(2.0 * math.pi * math.hypot(x, y))),
        "views": [{"id": "nested.filled", "view": "filled_contours", "levels": "-0.5,0.5", "aspect": "equal"}],
        "expect": {"bands": [[5, 1], [6, 2], [2, 1]]},
    })
    t = lin(0.0, 1.5, 13)
    out.append({
        "name": "transformed", "title": "A log10 value scale",
        "description": "f = 10^(x + y) on a log10 value scale: interpolated on it, the level 10 is exactly x + y = 1",
        "value_label": "concentration", "unit": "mg/L",
        "vertices": vertices(t, t, lambda x, y: 10.0 ** (x + y)),
        "views": [{"id": "transformed.gradient", "view": "gradient_contours", "levels": "3,10,30,100,300",
                   "value_transform": "log10"},
                  {"id": "transformed.filled", "view": "filled_contours", "levels": "3,10,30,100,300",
                   "value_transform": "log10"}],
        "expect": {"line": "log10:x+y", "levels": {"3": [1, 0], "10": [1, 0], "30": [1, 0], "100": [1, 0],
                                                   "300": [1, 0]}},
    })
    m = lin(-1.0, 1.0, 17)
    masked = vertices(m, m, lambda x, y: x * x + y * y)
    for k in (8 * 17 + 8, 3 * 17 + 12, 13 * 17 + 2):
        masked[k][2] = None
    out.append({
        "name": "masked", "title": "Masked cells",
        "description": "the paraboloid with three vertices without a value: refused by default, their twelve cells masked and counted when the request says so",
        "vertices": masked,
        "views": [{"id": "masked.filled", "view": "filled_contours", "levels": "0.2,0.45,0.8", "missing": "mask"},
                  {"id": "masked.contours", "view": "contours", "levels": "0.2,0.45,0.8", "missing": "mask"},
                  {"id": "masked.gradient", "view": "gradient_contours", "levels": "0.2,0.45,0.8",
                   "missing": "mask"},
                  {"id": "masked.refused", "view": "contours", "levels": "0.2,0.45,0.8",
                   "expect_refusal": "--contour-missing mask"}],
        "expect": {"masked_cells": 12},
    })
    b = lin(-1.0, 1.0, 21)
    out.append({
        "name": "boundary", "title": "Open contours at every side, clipped bands",
        "description": "f = x^2 - y^2: the level 0.5 leaves through the left and right sides, -0.5 through the top and bottom; the bands beyond the limits are clipped",
        "vertices": vertices(b, b, lambda x, y: x * x - y * y),
        "views": [{"id": "boundary.contours", "view": "contours", "levels": "-0.5,0,0.5",
                   "palette": "diverging", "midpoint": 0.0},
                  {"id": "boundary.clipped", "view": "filled_contours", "levels": "-0.25,0,0.25",
                   "limits": [-0.5, 0.5], "palette": "diverging", "midpoint": 0.0, "out_of_range": "clip"}],
        "expect": {"levels": {"-0.5": [2, 0], "0.5": [2, 0]}, "sides": {"0.5": ["left", "right"],
                                                                       "-0.5": ["bottom", "top"]}},
    })
    d = lin(-1.0, 1.0, 21)
    out.append({
        "name": "diverging", "title": "A diverging palette with fixed limits",
        "description": "f = x y with limits [-1, 1] and midpoint 0; the zero level runs along the axes through vertices exactly on it",
        "vertices": vertices(d, d, lambda x, y: x * y),
        "views": [{"id": f"diverging.{v}", "view": view, "levels": "-0.6,-0.3,0,0.3,0.6", "palette": "diverging",
                   "midpoint": 0.0, "limits": [-1.0, 1.0]}
                  for v, view in [("filled", "filled_contours"), ("gradient", "gradient_contours"),
                                  ("contours", "contours"), ("tiles", "tiles_contours")]],
        "expect": {},
    })
    q = lin(0.0, 2.0, 15)
    out.append({
        "name": "extended", "title": "A sequential palette with limits inside the values",
        "description": "f = x + y with limits [0.5, 3] and the extend rule: values beyond take the end colours, the colour bar marks both ends",
        "vertices": vertices(q, q, lambda x, y: x + y),
        "views": [{"id": "extended.filled", "view": "filled_contours", "levels": "1,1.5,2,2.5",
                   "limits": [0.5, 3.0]},
                  {"id": "extended.gradient", "view": "gradient_contours", "levels": "1,1.5,2,2.5",
                   "limits": [0.5, 3.0]}],
        "expect": {},
    })
    scattered = [[round(math.sin(1.7 * k) * 2.0, 6), round(math.cos(2.3 * k) * 2.0, 6), float(k)] for k in range(40)]
    out.append({
        "name": "scattered", "title": "Scattered points",
        "description": "forty scattered evaluations (an optimizer's archive): refused by name, never triangulated",
        "vertices": scattered,
        "views": [{"id": "scattered.refused", "view": "contours", "levels": "10,20",
                   "expect_refusal": "irregular or scattered"},
],
        "expect": {},
    })
    out.append({
        "name": "requests", "title": "Requests refused by name",
        "description": "a diverging palette without its midpoint, and a level outside the declared limits",
        "vertices": vertices(plane, plane, lambda x, y: x - y),
        "views": [{"id": "requests.midpoint", "view": "filled_contours", "levels": "0", "palette": "diverging",
                   "expect_refusal": "needs its midpoint"},
                  {"id": "requests.limits", "view": "contours", "levels": "0.9", "limits": [-0.5, 0.5],
                   "expect_refusal": "outside the limits"}],
        "expect": {},
    })
    for f in out:
        f.setdefault("x", {"label": "x"})
        f.setdefault("y", {"label": "y"})
        f.setdefault("value_label", "f")
        f["schema"] = "mantra.contour-grid-fixture/v1"
    return out


# ---- the oracle --------------------------------------------------------------------------------


def apply(transform, v):
    if transform == "log10":
        return math.log10(v) if v > 0 else None
    if transform == "sqrt":
        return math.sqrt(v) if v >= 0 else None
    return v


def oracle_grid(fixture, view):
    xs = sorted({v[0] for v in fixture["vertices"]})
    ys = sorted({v[1] for v in fixture["vertices"]})
    W = np.full((len(ys), len(xs)), np.nan)
    t = view.get("value_transform", "linear")
    for x, y, v in fixture["vertices"]:
        if v is not None:
            W[ys.index(y), xs.index(x)] = apply(t, v)
    return np.array(xs), np.array(ys), W


# The classic table: the crossed edges each case joins (edges 0 bottom, 1 right, 2 top, 3 left;
# corner bits 1 lower left, 2 lower right, 4 upper right, 8 upper left). Saddles 5 and 10 below.
TABLE = {0: [], 15: [], 1: [(3, 0)], 2: [(0, 1)], 3: [(3, 1)], 4: [(1, 2)], 6: [(0, 2)], 7: [(3, 2)],
         8: [(2, 3)], 9: [(0, 2)], 11: [(1, 2)], 12: [(1, 3)], 13: [(0, 1)], 14: [(3, 0)]}


def cell_values(W, i, j):
    return [W[j, i], W[j, i + 1], W[j + 1, i + 1], W[j + 1, i]]


def edge_key(i, j, k):
    return [("h", i, j), ("v", i + 1, j), ("h", i, j + 1), ("v", i, j)][k]


def edge_point(xs, ys, W, key, c):
    kind, i, j = key
    a = W[j, i]
    b = W[j, i + 1] if kind == "h" else W[j + 1, i]
    t = (c - a) / (b - a)
    if kind == "h":
        return (xs[i] + t * (xs[i + 1] - xs[i]), ys[j])
    return (xs[i], ys[j] + t * (ys[j + 1] - ys[j]))


def cell_segments(W, i, j, c):
    w = cell_values(W, i, j)
    case = sum(1 << k for k in range(4) if w[k] >= c)
    if case in (5, 10):
        saddle = (w[0] * w[2] - w[1] * w[3]) / (w[0] + w[2] - w[1] - w[3])
        joined = saddle >= c
        if case == 5:
            return [(0, 1), (2, 3)] if joined else [(3, 0), (1, 2)]
        return [(3, 0), (1, 2)] if joined else [(0, 1), (2, 3)]
    return TABLE[case]


def masked(W, i, j):
    return any(np.isnan(v) for v in cell_values(W, i, j))


def oracle_lines(xs, ys, W, c):
    """Components (closed?, distinct points) of the level `c`, by a graph search over the edge
    keys the segments join."""
    adjacency = {}
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            if masked(W, i, j):
                continue
            for a, b in cell_segments(W, i, j, c):
                ka, kb = edge_key(i, j, a), edge_key(i, j, b)
                adjacency.setdefault(ka, []).append(kb)
                adjacency.setdefault(kb, []).append(ka)
    seen, components = set(), []
    for start in sorted(adjacency):
        if start in seen:
            continue
        stack, nodes = [start], []
        seen.add(start)
        while stack:
            k = stack.pop()
            nodes.append(k)
            for nb in adjacency[k]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        closed = all(len(adjacency[k]) == 2 for k in nodes)
        points = {tuple(np.round(edge_point(xs, ys, W, k, c), 12)) for k in nodes}
        if len(points) >= 2:
            components.append((closed, points))
    return components


def superlevel_area(xs, ys, W, c):
    """The area of {w >= c} under the chord approximation: per cell, the case table's polygons
    (the boundary walk keeping above corners and crossings, the separated saddle split in two)."""
    if c is None:
        return 0.0
    total = 0.0
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            if masked(W, i, j):
                continue
            w = cell_values(W, i, j)
            corners = [(xs[i], ys[j]), (xs[i + 1], ys[j]), (xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1])]
            above = [v >= c for v in w]
            if not any(above):
                continue
            crossing = {}
            for k in range(4):
                if above[k] != above[(k + 1) % 4]:
                    crossing[k] = edge_point(xs, ys, W, edge_key(i, j, k), c)
            if len(crossing) == 4:
                pairs = cell_segments(W, i, j, c)
                cut = [p for p in pairs if above[(p[0] + 1) % 4]]
                if cut:  # the above corners apart: a triangle at each
                    for a, b in cut:
                        k = (a + 1) % 4
                        total += shoelace([crossing[a], corners[k], crossing[b]])
                    continue
            ring = []
            for k in range(4):
                if above[k]:
                    ring.append(corners[k])
                if k in crossing:
                    ring.append(crossing[k])
            total += shoelace(ring)
    return total


def shoelace(points):
    s = 0.0
    for k in range(len(points)):
        (a, b), (c, d) = points[k], points[(k + 1) % len(points)]
        s += a * d - c * b
    return 0.5 * s


def cell_area(xs, ys, W):
    return sum((xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j])
               for j in range(len(ys) - 1) for i in range(len(xs) - 1) if not masked(W, i, j))


def bilinear(xs, ys, W, x, y):
    """The bilinear interpolant at (x, y); on a cell edge, from whichever adjacent cell has
    every vertex (NaN where none has). A point read off the page a rounding outside the grid is
    taken at its edge."""
    x = min(max(x, xs[0]), xs[-1])
    y = min(max(y, ys[0]), ys[-1])
    i0 = min(max(int(np.searchsorted(xs, x, side="right")) - 1, 0), len(xs) - 2)
    j0 = min(max(int(np.searchsorted(ys, y, side="right")) - 1, 0), len(ys) - 2)
    value = float("nan")
    # A stop is written to 0.01 CSS px: a few 1e-5 of the grid off its cell edge.
    ex, ey = 2e-4 * (xs[-1] - xs[0]), 2e-4 * (ys[-1] - ys[0])
    for i in (i0, i0 - 1, i0 + 1):
        for j in (j0, j0 - 1, j0 + 1):
            if not (0 <= i < len(xs) - 1 and 0 <= j < len(ys) - 1):
                continue
            if not (xs[i] - ex <= x <= xs[i + 1] + ex and ys[j] - ey <= y <= ys[j + 1] + ey):
                continue
            s = (x - xs[i]) / (xs[i + 1] - xs[i])
            t = (y - ys[j]) / (ys[j + 1] - ys[j])
            w = cell_values(W, i, j)
            value = (1 - s) * (1 - t) * w[0] + s * (1 - t) * w[1] + s * t * w[2] + (1 - s) * t * w[3]
            if not np.isnan(value):
                return value
    return value


# ---- colours, as the theme declares them -------------------------------------------------------


class Palette:
    def __init__(self, stops, lo, hi, mid):
        self.stops = [tuple(int(h[k:k + 2], 16) for k in (1, 3, 5)) for h in stops]
        self.lo, self.hi, self.mid = lo, hi, mid

    def position(self, w):
        lo, hi, m = self.lo, self.hi, self.mid
        if m is not None and lo < m < hi:
            return 0.5 * (w - lo) / (m - lo) if w < m else 0.5 + 0.5 * (w - m) / (hi - m)
        return (w - lo) / (hi - lo)

    def colour(self, w):
        t = min(max(self.position(w), 0.0), 1.0)
        n = len(self.stops)
        x = t * (n - 1)
        i = min(int(math.floor(x)), n - 2)
        f = x - i
        return tuple(min(max(int(math.floor(a + (b - a) * f + 0.5)), 0), 255)
                     for a, b in zip(self.stops[i], self.stops[i + 1]))


def hex_rgb(h):
    return tuple(int(h[k:k + 2], 16) for k in (1, 3, 5))


def palette_of(figure, theme):
    fill = figure["fill"]
    t = fill.get("transform", "linear")
    stops = theme["palette"]["diverging" if fill["palette"] == "diverging" else "sequential"]
    lo, hi = fill["limits"]
    mid = fill.get("midpoint")
    return Palette(stops, apply(t, lo), apply(t, hi), None if mid is None else apply(t, mid)), t


# ---- reading a figure and its renderings -------------------------------------------------------


def column(figure, table, name):
    t = next(t for t in figure["tables"] if t["id"] == table)
    c = next(c for c in t["columns"] if c["name"] == name)
    return c["values"]["data"]


def pieces(figure):
    xs, ys, ids = column(figure, "bands", "x"), column(figure, "bands", "y"), column(figure, "bands", "piece")
    band = column(figure, "bands", "band")
    out = {}
    for x, y, p, b in zip(xs, ys, ids, band):
        out.setdefault(p, {"band": int(b), "points": []})["points"].append((x, y))
    return list(out.values())


def proper_cross(a, b, c, d):
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0


def is_simple(points):
    n = len(points)
    for i in range(n):
        for j in range(i + 1, n):
            if (j + 1) % n == i or (i + 1) % n == j:
                continue
            if proper_cross(points[i], points[(i + 1) % n], points[j], points[(j + 1) % n]):
                return False
    return True


def point_in_polygon(points, x, y):
    """Even-odd point in polygon."""
    hit = False
    n = len(points)
    for k in range(n):
        (x1, y1), (x2, y2) = points[k], points[(k + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def segment_distance(p, segment):
    (ax, ay), (bx, by) = segment
    dx, dy = bx - ax, by - ay
    length = dx * dx + dy * dy
    t = 0.0 if length == 0 else min(max(((p[0] - ax) * dx + (p[1] - ay) * dy) / length, 0.0), 1.0)
    return math.hypot(p[0] - ax - t * dx, p[1] - ay - t * dy)


def parse_path_points(d):
    numbers = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", d)]
    return list(zip(numbers[0::2], numbers[1::2]))


def svg_layer(root, layer_id):
    for g in root.iter(f"{SVG_NS}g"):
        if g.get("id") == f"layer-{layer_id}-all":
            return g
    return None


def grid_box(root, figure):
    """The grid's extent on the page (CSS px): the band pieces' or the field strips' bounding box,
    or the vertices' through the isolines' layer otherwise."""
    pts = []
    bands = svg_layer(root, "bands")
    if bands is not None:
        for p in bands.iter(f"{SVG_NS}path"):
            pts += parse_path_points(p.get("d"))
    field = svg_layer(root, "field")
    if field is not None:
        for r in field.iter(f"{SVG_NS}rect"):
            x, y, w, h = (float(r.get(k)) for k in ("x", "y", "width", "height"))
            # Every strip but the last overlaps the next by half a pixel: the last one's bottom is
            # the grid's.
            pts += [(x, y), (x + w, y), (x, y + h)]
    if not pts:
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), max(xs), min(ys), max(ys)


def page_mapping(box, fixture, gx, gy, strips=None):
    """Data to page and back for a linear-axis grid whose extent on the page is `box`."""
    x0, x1, y0, y1 = box
    if strips is not None:
        y1 = strips
    rx, ry = fixture["x"].get("reverse", False), fixture["y"].get("reverse", False)
    lo_x, hi_x, lo_y, hi_y = gx[0], gx[-1], gy[0], gy[-1]

    def to_page(x, y):
        fx = (x - lo_x) / (hi_x - lo_x)
        fy = (y - lo_y) / (hi_y - lo_y)
        px = x0 + (1 - fx if rx else fx) * (x1 - x0)
        py = y0 + (fy if ry else 1 - fy) * (y1 - y0)
        return px, py

    def to_data(px, py):
        fx = (px - x0) / (x1 - x0)
        fy = (py - y0) / (y1 - y0)
        x = lo_x + (1 - fx if rx else fx) * (hi_x - lo_x)
        y = lo_y + (fy if ry else 1 - fy) * (hi_y - lo_y)
        return x, y
    return to_page, to_data


def check_figure(fixture, view, figure, theme, svg_bytes, png_path, failures):
    """Every check of one built figure; returns the record the report keeps."""
    fid = view["id"]
    xs, ys, W = oracle_grid(fixture, view)
    span = max(xs[-1] - xs[0], ys[-1] - ys[0])
    tol = 1e-12 * span
    palette, vt = palette_of(figure, theme)
    layers = {l["id"]: l for l in figure["layers"]}
    rec = {"id": fid, "view": view["view"], "grid": [len(xs), len(ys)]}
    root = ElementTree.fromstring(svg_bytes)
    stat = next(l["stat"] for l in figure["layers"] if l.get("stat", {}).get("transform") in
                ("isolines", "isobands", "bilinear_field"))
    rec["levels"] = stat["parameters"]["levels"]
    rec["masked_cells"] = stat["parameters"]["grid"]["masked_cells"]
    exp = fixture.get("expect", {})
    if "masked_cells" in exp and rec["masked_cells"] != exp["masked_cells"]:
        failures.append(f"{fid}: {rec['masked_cells']} masked cells, the fixture states {exp['masked_cells']}")

    # Isolines against the oracle.
    if "isolines" in layers:
        per_level = layers["isolines"]["stat"]["parameters"]["per_level"]
        lx, ly = column(figure, "isolines", "x"), column(figure, "isolines", "y")
        lc, ll = column(figure, "isolines", "component"), column(figure, "isolines", "level")
        rec["lines"] = []
        for entry in per_level:
            level = entry["level"]
            c = apply(vt, level)
            comps = oracle_lines(xs, ys, W, c)
            points = {tuple(np.round((x, y), 12)) for x, y, lev in zip(lx, ly, ll) if lev == level}
            oracle_points = set().union(*[p for _, p in comps]) if comps else set()
            # Every production point is an oracle crossing, and every crossing is drawn.
            unmatched = sum(1 for p in points if min((math.dist(p, q) for q in oracle_points), default=1.0) > 1e-9 * span)
            missed = sum(1 for q in oracle_points if min((math.dist(p, q) for p in points), default=1.0) > 1e-9 * span)
            closed = sum(1 for cl, _ in comps if cl)
            row = {"level": level, "components": entry["components"], "oracle_components": len(comps),
                   "closed": entry["closed"], "oracle_closed": closed, "points": len(points),
                   "unmatched_points": unmatched, "missed_crossings": missed}
            rec["lines"].append(row)
            if (entry["components"], entry["closed"]) != (len(comps), closed) or unmatched or missed:
                failures.append(f"{fid} level {level}: production {entry['components']}/{entry['closed']} vs oracle {len(comps)}/{closed}, {unmatched} unmatched, {missed} missed")
            want = exp.get("levels", {}).get(f"{level:g}")
            if want and [entry["components"], entry["closed"]] != want:
                failures.append(f"{fid} level {level}: {entry['components']} components ({entry['closed']} closed), the fixture states {want}")
            # Endpoints of open lines on the grid's sides the fixture names.
            sides = exp.get("sides", {}).get(f"{level:g}")
            if sides:
                found = set()
                for comp in sorted(set(c_ for c_, lev in zip(lc, ll) if lev == level)):
                    pts = [(x, y) for x, y, c_ in zip(lx, ly, lc) if c_ == comp]
                    for x, y in (pts[0], pts[-1]):
                        for name, hit in [("left", abs(x - xs[0]) < tol), ("right", abs(x - xs[-1]) < tol),
                                          ("bottom", abs(y - ys[0]) < tol), ("top", abs(y - ys[-1]) < tol)]:
                            if hit:
                                found.add(name)
                row["sides"] = sorted(found)
                if sorted(found) != sorted(sides):
                    failures.append(f"{fid} level {level}: ends on {sorted(found)}, the fixture states {sides}")
        # Analytical lines: every point on the declared line.
        if exp.get("line"):
            worst = 0.0
            for x, y, lev in zip(lx, ly, ll):
                if exp["line"] == "0.6*x+0.3*y":
                    worst = max(worst, abs(0.6 * x + 0.3 * y - lev))
                else:
                    worst = max(worst, abs(x + y - math.log10(lev)))
            rec["line_error"] = worst
            if worst > 1e-12:
                failures.append(f"{fid}: an isoline point is {worst:.2e} off its analytical line")
        # The SVG: one path per component, stroked in the level's colour (coloured view) or ink.
        g = svg_layer(root, "isolines")
        # The coloured view draws an ink casing under each line: the lines are the other paths.
        paths = [q for q in g.iter(f"{SVG_NS}path") if q.get("data-casing") is None] if g is not None else []
        rec["svg_line_casings"] = sum(1 for q in g.iter(f"{SVG_NS}path") if q.get("data-casing")) if g is not None else 0
        rec["svg_line_paths"] = len(paths)
        total = sum(e["components"] for e in per_level)
        if len(paths) != total:
            failures.append(f"{fid}: {len(paths)} isoline paths in the SVG for {total} components")
        if layers["isolines"]["mapping"].get("fill"):
            want_colours = {palette.colour(apply(vt, e["level"])) for e in per_level if e["components"]}
            got = {hex_rgb(p.get("stroke")) for p in paths}
            rec["line_colours_match"] = got == want_colours
            if got != want_colours:
                failures.append(f"{fid}: isoline colours {got} are not the levels' {want_colours}")

    # Bands against the oracle.
    if "bands" in layers:
        params = layers["bands"]["stat"]["parameters"]
        domain = cell_area(xs, ys, W)
        rec["bands"] = []
        worst = 0.0
        for b in params["bands"]:
            lo = None if b["lower"] is None else apply(vt, b["lower"])
            hi = None if b["upper"] is None else apply(vt, b["upper"])
            area = (domain if lo is None else superlevel_area(xs, ys, W, lo)) - superlevel_area(xs, ys, W, hi)
            worst = max(worst, abs(area - b["area"]) / domain)
            rec["bands"].append({k: b[k] for k in ("lower", "upper", "range", "drawn", "pieces", "components",
                                                   "holes", "area", "degenerate_pieces")} | {"oracle_area": area})
        rec["band_area_error"] = worst
        if worst > 1e-12:
            failures.append(f"{fid}: a band's area differs from the oracle's by {worst:.2e} of the grid")
        total = sum(b["area"] for b in params["bands"])
        rec["area_sum_error"] = abs(total - domain) / domain
        if rec["area_sum_error"] > 1e-12:
            failures.append(f"{fid}: the bands cover {total} of {domain}")
        want = exp.get("bands")
        got = [[b["components"], b["holes"]] for b in params["bands"]]
        if want and got != want:
            failures.append(f"{fid}: bands' components and holes {got}, the fixture states {want}")
        if "zero_band" in exp:
            z = params["bands"][exp["zero_band"]]
            if z["area"] != 0 or z["pieces"] != 0 or z["degenerate_pieces"] == 0:
                failures.append(f"{fid}: the band on the ridge is not dropped and counted")
        if exp.get("disc_area"):
            rec["disc_area_relative_error"] = []
            for b in params["bands"]:
                if b["lower"] is None:
                    rel = abs(b["area"] - math.pi * b["upper"]) / (math.pi * b["upper"])
                    rec["disc_area_relative_error"].append(rel)
                    if rel > 0.03:
                        failures.append(f"{fid}: the disc below {b['upper']} is {rel:.3%} from pi c")
        # The serialized pieces: simple, counterclockwise, summing to each drawn band's area.
        ps = pieces(figure)
        simple = sum(1 for p in ps if is_simple(p["points"]))
        ccw = sum(1 for p in ps if shoelace(p["points"]) > 0)
        rec["pieces"] = {"count": len(ps), "simple": simple, "counterclockwise": ccw}
        if simple != len(ps) or ccw != len(ps):
            failures.append(f"{fid}: {simple} simple and {ccw} counterclockwise of {len(ps)} pieces")
        for k, b in enumerate(params["bands"]):
            s = sum(shoelace(p["points"]) for p in ps if p["band"] == k)
            if b["drawn"] and abs(s - b["area"]) > 1e-9 * domain:
                failures.append(f"{fid}: band {k}'s pieces sum to {s}, its record says {b['area']}")
        # The SVG: one path per drawn band colour, in band order, in the palette's colour.
        g = svg_layer(root, "bands")
        fills = [hex_rgb(p.get("data-fill")) for p in g.iter(f"{SVG_NS}path")]
        expected = []
        for b in params["bands"]:
            if b["drawn"] and b["pieces"]:
                c = palette.colour(apply(vt, b["fill_value"]))
                if c not in expected:
                    expected.append(c)
        rec["svg_fill_order_matches"] = fills == expected
        if fills != expected:
            failures.append(f"{fid}: SVG band fills {fills} are not the bands' colours {expected} in order")

    # The colour bar: a tick per level inside the limits, extension marks under `extend`.
    breaks = [e for e in root.iter() if e.get("data-break") is not None]
    inside = [lv for lv in figure["fill"]["breaks"] if figure["fill"]["limits"][0] <= lv <= figure["fill"]["limits"][1]]
    rec["colour_bar_ticks"] = len(breaks)
    if sorted(float(e.get("data-break")) for e in breaks) != sorted(inside):
        failures.append(f"{fid}: colour bar ticks {[e.get('data-break') for e in breaks]} for levels {inside}")
    ext = [e for e in root.iter() if e.get("data-extension") == "true"]
    rec["extension_marks"] = len(ext)
    want_ext = 2 if figure["fill"].get("out_of_range") == "extend" else 0
    if len(ext) != want_ext:
        failures.append(f"{fid}: {len(ext)} extension marks, the rule `{figure['fill'].get('out_of_range')}` gives {want_ext}")
    # Every level inside the limits labelled on the colour bar (issue #360): moved apart and
    # joined to its tick by a leader where two are close, never dropped while the bar holds them.
    legend = next(g for g in root.iter(f"{SVG_NS}g") if g.get("id") == "legend")
    shown = []
    for t in legend.iter(f"{SVG_NS}text"):
        try:
            shown.append(float((t.text or "").replace("\u2212", "-")))
        except ValueError:
            pass
    labelled = [lv for lv in inside if any(abs(v - lv) <= 1e-6 * max(1.0, abs(lv)) for v in shown)]
    leaders = [e for e in legend.iter() if e.get("data-leader") is not None]
    rec["colour_bar_labels"] = {"levels": len(inside), "labelled": len(labelled), "leaders": len(leaders)}
    if len(labelled) != len(inside):
        failures.append(f"{fid}: the colour bar labels {len(labelled)} of its {len(inside)} levels")
    if leaders and len(leaders) != len(inside):
        failures.append(f"{fid}: {len(leaders)} leaders for {len(inside)} labels moved apart")

    # The field: every gradient stop the oracle's bilinear colour on its strip's centre line.
    box = grid_box(root, figure)
    # The aspect (issue #360): a declared equal aspect draws a unit of x as long as a unit of y,
    # read from the grid's extent on the page and, for lines alone, from each closed ring's.
    declared = figure.get("aspect") == "equal"
    aspect = {"declared": declared}
    if box is not None:
        px_x = (box[1] - box[0]) / (xs[-1] - xs[0])
        px_y = (box[3] - box[2]) / (ys[-1] - ys[0])
        aspect["grid_unit_ratio"] = px_x / px_y
    rings = []
    g = svg_layer(root, "isolines")
    if g is not None:
        for q in g.iter(f"{SVG_NS}path"):
            if q.get("data-casing") is not None:
                continue
            pts = parse_path_points(q.get("d"))
            closed = (q.get("d") or "").rstrip().endswith("Z") or (len(pts) > 3 and math.dist(pts[0], pts[-1]) < 0.02)
            if closed:
                w = max(p[0] for p in pts) - min(p[0] for p in pts)
                h = max(p[1] for p in pts) - min(p[1] for p in pts)
                rings.append(w / h)
    if rings and fixture["name"] == "circle":
        aspect["ring_width_to_height"] = [min(rings), max(rings)]
    rec["aspect"] = aspect
    if declared:
        ratio = aspect.get("grid_unit_ratio")
        if ratio is not None and abs(ratio - 1.0) > 0.005:
            failures.append(f"{fid}: a unit of x is drawn {ratio:.4f} times a unit of y under an equal aspect")
        if fixture["name"] == "circle" and "isolines" in layers:
            if not rings or max(abs(r - 1.0) for r in rings) > 0.01:
                failures.append(f"{fid}: the rings' widths to heights are {rings}, not 1 within 1%")
    if "field" in layers:
        g = svg_layer(root, "field")
        rects = {r.get("fill")[5:-1]: r for r in g.iter(f"{SVG_NS}rect")}
        strip_h = layers["field"]["geom"]["strip_height"]
        top = min(float(r.get("y")) for r in rects.values())
        bottom = max(float(r.get("y")) + float(r.get("height")) for r in rects.values())
        to_page, to_data = page_mapping(box, fixture, xs, ys, strips=None)
        # The strips run from the grid's top to its bottom; the box's y extent is theirs.
        worst, stops_checked, clipped = 0, 0, 0
        for grad in g.iter(f"{SVG_NS}linearGradient"):
            gid = grad.get("id")
            k = int(gid.split("-")[-2])
            yc = top + (k + 0.5) * strip_h
            if yc > bottom:
                yc = 0.5 * (top + k * strip_h + bottom)
            x1, x2 = float(grad.get("x1")), float(grad.get("x2"))
            for stop in grad.iter(f"{SVG_NS}stop"):
                off = float(stop.get("offset"))
                px = x1 + off * (x2 - x1)
                x, y = to_data(px, yc)
                v = bilinear(xs, ys, W, x, y)
                if float(stop.get("stop-opacity", "1")) == 0.0:
                    clipped += 1
                    continue
                if np.isnan(v):
                    failures.append(f"{fid}: gradient {gid} has a stop at ({x:.4f}, {y:.4f}), in no cell with values")
                    continue
                diff = max(abs(a - b) for a, b in zip(hex_rgb(stop.get("stop-color")), palette.colour(v)))
                worst = max(worst, diff)
                stops_checked += 1
        rec["field"] = {"strips": len(rects), "stops_checked": stops_checked, "max_channel_difference": worst,
                        "clipped_stops": clipped}
        if worst > 1:
            failures.append(f"{fid}: a gradient stop is {worst} levels from the oracle's colour")

    # PNG: pixels sampled well inside the bands, and on the field, equal the oracle's colours.
    png = np.asarray(Image.open(png_path).convert("RGB")).astype(int)
    if box is not None and ("bands" in layers or "field" in layers):
        to_page, to_data = page_mapping(box, fixture, xs, ys)
        samples, worst, n = 0, 0, 24
        params = layers["bands"]["stat"]["parameters"] if "bands" in layers else None
        band_pieces = pieces(figure) if "bands" in layers else []
        # The isolines on the page, to keep field samples clear of their ink.
        line_segments = []
        if "isolines" in layers:
            lx, ly = column(figure, "isolines", "x"), column(figure, "isolines", "y")
            lc = column(figure, "isolines", "component")
            for k in range(len(lx) - 1):
                if lc[k] == lc[k + 1]:
                    line_segments.append((to_page(lx[k], ly[k]), to_page(lx[k + 1], ly[k + 1])))

        def band_at(x, y):
            for p in band_pieces:
                if point_in_polygon(p["points"], x, y):
                    return p["band"]
            return None

        for a in range(1, n):
            for c_ in range(1, n):
                x = xs[0] + (xs[-1] - xs[0]) * a / n
                y = ys[0] + (ys[-1] - ys[0]) * c_ / n
                px, py = to_page(x, y)
                # A neighbourhood of three CSS pixels: one band's pieces (or a defined field clear
                # of every isoline) throughout.
                around = [to_data(px + dx, py + dy) for dx in (-3, 0, 3) for dy in (-3, 0, 3)]
                if any(np.isnan(bilinear(xs, ys, W, *q)) for q in around):
                    continue
                v = bilinear(xs, ys, W, x, y)
                if "bands" in layers:
                    ks = {band_at(*q) for q in around}
                    if len(ks) != 1 or None in ks:
                        continue
                    b = params["bands"][ks.pop()]
                    want = palette.colour(apply(vt, b["fill_value"]))
                    tolerance = 1
                else:
                    lo_t, hi_t = palette.lo, palette.hi
                    if figure["fill"].get("out_of_range") == "clip" and not (lo_t <= v <= hi_t):
                        continue
                    if any(segment_distance((px, py), s) < 5.0 for s in line_segments):
                        continue
                    # The strip holding the pixel is evaluated on its centre line.
                    strip_h = layers["field"]["geom"]["strip_height"]
                    k = math.floor((py - box[2]) / strip_h)
                    yc = box[2] + (k + 0.5) * strip_h
                    want = palette.colour(bilinear(xs, ys, W, *to_data(px, yc)))
                    tolerance = 3
                got = tuple(int(c) for c in png[int(py * SCALE), int(px * SCALE)])
                diff = max(abs(p - q) for p, q in zip(got, want))
                worst = max(worst, diff)
                samples += 1
                if diff > tolerance:
                    failures.append(f"{fid}: PNG pixel at ({x:.3f}, {y:.3f}) is {got}, the oracle's colour {want}")
                    break
        rec["png"] = {"samples": samples, "max_channel_difference": worst}
        if samples < 20:
            failures.append(f"{fid}: only {samples} PNG samples inside the bands or field")
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    parser.add_argument("--example", default="./target/release/examples/contour_evidence")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    layer = root / "validation" / "contours"
    for sub in ["fixtures", "figures", "assets", "reports"]:
        (layer / sub).mkdir(parents=True, exist_ok=True)
    for old in (layer / "figures").glob("*.figure.json"):
        old.unlink()
    fx = fixtures()
    for f in fx:
        (layer / "fixtures" / f"{f['name']}.grid.json").write_bytes((json.dumps(f, indent=1) + "\n").encode())
    run(args.example, str(layer / "fixtures"), str(layer / "figures"))
    builds = {b["id"]: b for b in json.loads((layer / "figures" / "builds.json").read_text())}
    (layer / "figures" / "builds.json").unlink()
    theme = json.loads(run(args.binary, "plot", "theme", "light"))
    failures, records, refusals = [], [], []
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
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
                rel = str(spec.relative_to(root))
                figure = json.loads(spec.read_text())
                validated = json.loads(run(args.binary, "plot", "validate", rel))
                migrated = json.loads(run(args.binary, "plot", "migrate", rel))
                renders = {}
                for fmt in ["svg", "png"]:
                    a, c = scratch / f"{view['id']}-1.{fmt}", scratch / f"{view['id']}-2.{fmt}"
                    for target in (a, c):
                        run(args.binary, "plot", "render", rel, "--format", fmt, "--dpi", str(int(DPI)),
                            "--output", str(target))
                    renders[fmt] = {"bytes": a.stat().st_size, "identical_on_rerun": a.read_bytes() == c.read_bytes()}
                    if view["id"] in GALLERY and fmt == "png":
                        (layer / "assets" / f"{view['id'].replace('.', '_')}.png").write_bytes(a.read_bytes())
                svg_bytes = (scratch / f"{view['id']}-1.svg").read_bytes()
                rec = check_figure(f, view, figure, theme, svg_bytes, scratch / f"{view['id']}-1.png", failures)
                rec.update({
                    "fixture": f["name"],
                    "valid": validated["valid"],
                    "round_trips": migrated == figure,
                    "figure_bytes": spec.stat().st_size,
                    "row_order_invariant": b["digest"] == b["permuted_digest"] == validated["digest"],
                    "renders": renders,
                })
                for key, what in [("valid", "is not valid"), ("round_trips", "does not round-trip"),
                                  ("row_order_invariant", "depends on the row order")]:
                    if not rec[key]:
                        failures.append(f"{view['id']} {what}")
                if not all(r["identical_on_rerun"] for r in renders.values()):
                    failures.append(f"{view['id']}: a second render differs")
                # The terminal's flat view refuses the figure by name (checked in the Rust tests);
                # here the reversed fixture states the same statistic as the circle's.
                same = f.get("expect", {}).get("same_as")
                if same:
                    twin_id = view["id"].replace(f["name"], same)
                    twin = json.loads((layer / "figures" / f"{twin_id}.figure.json").read_text())
                    mine = [l["stat"]["parameters"].get("bands") or l["stat"]["parameters"].get("per_level")
                            for l in figure["layers"] if l.get("stat", {}).get("transform") in ("isobands", "isolines")]
                    theirs = [l["stat"]["parameters"].get("bands") or l["stat"]["parameters"].get("per_level")
                              for l in twin["layers"] if l.get("stat", {}).get("transform") in ("isobands", "isolines")]
                    rec["same_statistic_as"] = {"figure": twin_id, "equal": mine == theirs}
                    if mine != theirs:
                        failures.append(f"{view['id']}: its statistic is not {twin_id}'s")
                records.append(rec)
    report = {
        "schema": "mantra.contours-evidence/v1alpha1",
        "fixtures": [{"name": f["name"], "title": f["title"], "description": f["description"],
                      "vertices": len(f["vertices"]), "views": [v["id"] for v in f["views"]]} for f in fx],
        "figures": records,
        "refusals": refusals,
        "gallery": GALLERY,
        "dpi": DPI,
    }
    evidence_provenance.stamp(report, root)
    (layer / "reports" / "contours.json").write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    if failures:
        raise SystemExit("contour evidence:\n  " + "\n  ".join(failures))
    print(f"contour evidence: {len(records)} figures, {len(refusals)} refusals, all checks hold")


if __name__ == "__main__":
    main()
