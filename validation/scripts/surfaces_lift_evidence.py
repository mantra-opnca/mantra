#!/usr/bin/env python3
"""Glyphs lifted onto a surface (issue #361; `validation/surfaces/README.md`, "On the surface").

Builds analytical surfaces with the production builder (the `surface_evidence` example), lifts
tangents of their graphs onto them (each row's `w` the function's own derivative along it, written
here), draws every scene through `mantra plot render`, and draws a real exploration's retained
differentials on its own surface through `mantra plot surface --vectors`. The oracle is the surface
study's own (`surfaces_evidence.Scene`: each axis's display map and the camera, in NumPy, sharing no
code with the renderer), and holds:

- **The tangent.** An arrow's direction in the box is the display map's derivative at its vertex,
  taken here by central differences of the oracle's own map, applied to the row's `(u, v, w)`; its
  length is the declared one (pixels at the page's scale, which is fitted from the drawn triangles
  by least squares). Every piece of every drawn shaft lies on the oracle's projected line within
  0.02 px, the first starts where the oracle's segment enters the box, and the head's apex is the
  oracle's projected tip.
- **Tangency.** `w` is the graph's derivative along `(u, v)`: the fixtures' closed forms, and on the
  real grid the point's retained gradient times the drawn components (exactly) and the grid's own
  values' Richardson-extrapolated central differences along the arrow (to 1e-3 of `max(1, |w|)`).
- **Hiding.** From 200 points along each arrow's 3-D segment, and from each mark, a ray is cast
  toward the eye (orthographic or perspective) through every triangle of the mesh. An arrow the page
  calls `drawn` or `clipped` is more than 90% unobstructed, `hidden` less than 10%, `partly_hidden`
  less than 99.5%; one fully unobstructed is never called hidden, one fully obstructed always is. A
  mark is `hidden` exactly where its ray is blocked.
- **Frames and the page.** A frame's glyphs are its own rows, a frame with none draws none, and an
  HTML page carries each frame's pieces on the oracle's segment at the viewer's own scale.

    python3 validation/scripts/surfaces_lift_evidence.py [ROOT] [--binary <path>] [--example <path>]
"""

import argparse
import copy
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
import surfaces_evidence as sx  # noqa: E402

DPI = sx.DPI
GALLERY = ["lift.hill_low", "lift.bowl_hidden", "lift.bowl_biased", "lift.real_grid", "lift.real_grid_failed"]
SAMPLES = 200
# The real explorations' figures carry a dozen notes: drawn on a larger page, so every note is printed
# on the figure (the default page keeps the scene's minimum and moves the rest to metadata, issue #373).
LARGE = ("--width", "900", "--height", "760")


# ---- fixtures ----------------------------------------------------------------------------------


def surfaces():
    """The analytical surfaces, each with its function, its partial derivatives and its lifts."""
    out = []
    g = sx.lin(0.0, 4.0, 9)
    out.append({
        "name": "plane", "f": lambda x, y: 2.0 * x + 3.0 * y, "fx": lambda x, y: 2.0, "fy": lambda x, y: 3.0,
        "x": sx.axis("x"), "y": sx.axis("y"), "z": sx.axis("z"), "xs": g, "ys": g,
        "description": "s = 2x + 3y: a tangent (1, -2) climbs w = 2 - 6 = -4, (1, 1) climbs 5; it lies in the plane, on its triangles",
        "views": [
            {"id": "lift.plane", "camera": sx.camera(-60, 30), "length": {"kind": "signed_raw", "scale": 0.4},
             "rows": [(2, 6, 1.0, -2.0), (4, 2, 1.0, 1.0), (6, 4, -1.0, 0.5)]},
            {"id": "lift.plane_perspective", "camera": sx.camera(-150, 25, distance=3.0),
             "length": {"kind": "fixed_length", "length_px": 40.0},
             "rows": [(2, 6, 1.0, -2.0), (4, 2, 1.0, 1.0), (6, 4, -1.0, 0.5)]},
        ],
    })
    lg = [10 ** (k / 4) for k in range(9)]
    out.append({
        "name": "log_axes", "f": lambda x, y: 2.0 * x + 3.0 * y + 1.0, "fx": lambda x, y: 2.0, "fy": lambda x, y: 3.0,
        "x": sx.axis("x", transform="log10"), "y": sx.axis("y", reverse=True), "z": sx.axis("z", transform="log10"),
        "xs": lg, "ys": sx.lin(0.0, 8.0, 9),
        "description": "the same plane on a log x, a reversed y and a log z: the display map's derivative bends each arrow as the axes do",
        "views": [
            {"id": "lift.log_axes", "camera": sx.camera(-50, 30), "length": {"kind": "fixed_length", "length_px": 40.0},
             "rows": [(2, 6, 1.0, -2.0), (5, 3, 1.0, 1.0), (6, 5, -4.0, 1.0)]},
        ],
    })
    bg = sx.lin(-1.0, 1.0, 13)
    bowl_rows = [(9, 6, 1.0, 0.0), (6, 9, 0.0, 1.0), (4, 4, -1.0, -1.0), (8, 3, 1.0, -1.0), (3, 8, -1.0, 1.0)]
    bowl = {
        "name": "bowl", "f": lambda x, y: x * x + y * y, "fx": lambda x, y: 2.0 * x, "fy": lambda x, y: 2.0 * y,
        "x": sx.axis("x"), "y": sx.axis("y"), "z": sx.axis("z"), "xs": bg, "ys": bg,
        "description": "x^2 + y^2 seen from above: its tangents lie under the mesh's chords and are drawn hidden; a declared bias lifts them off the graph",
        "views": [
            {"id": "lift.bowl_hidden", "camera": sx.camera(-60, 55), "length": {"kind": "fixed_length", "length_px": 36.0},
             "rows": bowl_rows},
            {"id": "lift.bowl_biased", "camera": sx.camera(-60, 55), "length": {"kind": "fixed_length", "length_px": 36.0},
             "rows": bowl_rows, "bias_px": 10.0},
        ],
    }
    out.append(bowl)
    hg = sx.lin(-2.0, 2.0, 13)
    hill_rows = [(i, j, *((0.0, 1.0) if (i + j) % 2 == 0 else (1.0, 0.3)))
                 for i in range(1, 12, 2) for j in range(1, 12, 3)]
    # Off the grid's outer edge, where a tangent along it lies on the mesh's boundary.
    hill_marks = [(1, 6), (11, 6), (2, 2), (10, 9), (6, 11)]

    def hill(x, y):
        return 1.6 * math.exp(-(x * x + y * y))
    out.append({
        "name": "hill", "f": hill, "fx": lambda x, y: -2.0 * x * hill(x, y), "fy": lambda x, y: -2.0 * y * hill(x, y),
        "x": sx.axis("x"), "y": sx.axis("y"), "z": sx.axis("z"), "xs": hg, "ys": hg,
        "description": "a hill seen low from four cameras, two projections: glyphs behind it are hidden, beside it drawn, across its flank partly",
        "views": [
            {"id": "lift.hill_low", "camera": sx.camera(8, 12), "length": {"kind": "signed_raw", "scale": 0.4},
             "rows": hill_rows, "marks": hill_marks},
            {"id": "lift.hill_side", "camera": sx.camera(130, 20), "length": {"kind": "signed_raw", "scale": 0.4},
             "rows": hill_rows, "marks": hill_marks},
            {"id": "lift.hill_perspective", "camera": sx.camera(8, 15, distance=3.0),
             "length": {"kind": "signed_raw", "scale": 0.4}, "rows": hill_rows, "marks": hill_marks},
            {"id": "lift.hill_perspective_side", "camera": sx.camera(-100, 25, distance=2.5),
             "length": {"kind": "signed_raw", "scale": 0.4}, "rows": hill_rows, "marks": hill_marks},
        ],
    })
    # Two frames of the bowl, deepening; arrows in the first frame only: the second draws none.
    fg = sx.lin(-1.0, 1.0, 9)
    out.append({
        "name": "frames", "f": None, "x": sx.axis("x"), "y": sx.axis("y"), "z": sx.axis("z"), "xs": fg, "ys": fg,
        "framed": [("shallow", 0.5), ("deep", 2.0)],
        "description": "k (x^2 + y^2) as two frames, arrows lifted in the first only: a frame with no rows draws no glyph",
        "views": [
            {"id": "lift.frames", "camera": sx.camera(-60, 30), "length": {"kind": "fixed_length", "length_px": 30.0},
             "rows": [(6, 4, 1.0, 0.0), (2, 5, 0.0, -1.0)], "row_frame": "shallow", "bias_px": 6.0},
        ],
    })
    return out


def fixture_json(s):
    """The surface fixture the `surface_evidence` example builds from."""
    if s.get("framed"):
        smp = []
        for fid, k in s["framed"]:
            for sample in sx.samples(s["xs"], s["ys"], lambda x, y, k=k: k * (x * x + y * y)):
                sample["id"] = f"{fid}_{sample['id']}"
                sample["frame"] = fid
                smp.append(sample)
        frame_axis = {"label": "depth", "frames": [{"id": fid, "value": {"kind": "number", "value": k}}
                                                   for fid, k in s["framed"]]}
    else:
        smp, frame_axis = sx.samples(s["xs"], s["ys"], s["f"]), None
    out = {"name": s["name"], "title": f"Tangents on {s['name']}", "quantity": s["name"], "objective": None,
           "description": s["description"], "x": s["x"], "y": s["y"], "z": s["z"], "samples": smp,
           "views": [{"id": v["id"], "camera": v["camera"]} for v in s["views"]]}
    if frame_axis:
        out["frame_axis"] = frame_axis
    return out


# ---- lifting rows onto a built figure ----------------------------------------------------------


def number(name, values):
    return {"name": name, "values": {"kind": "number", "data": values}}


def text(name, role, values):
    return {"name": name, "role": role, "values": {"kind": "text", "data": values}}


def vector_semantics(length, anchor="tail"):
    return {"kind": "point_tangent", "sense": "signed", "quantity": "a tangent of the graph", "chart": "identity",
            "axes": ["x", "y"], "restriction": "full_chart", "qualification": {"state": "qualified"},
            "display": {"length": length, "anchor": anchor, "head": "arrow", "head_px": 7.0, "geometry": "arrow_v1"}}


def lift(figure, s, view):
    """Appends the view's lifted arrows (and marks) to a built surface figure."""
    layer = figure["layers"][0]
    table = layer["table"]
    ids, xs, ys, zs = (sx.column(figure, table, k) for k in ("id", "x", "y", "z"))
    frames = sx.column(figure, table, "frame") if "frame" in layer["mapping"] else None
    gx, gy = sorted(set(xs)), sorted(set(ys))

    def vertex(i, j, frame=None):
        for k in range(len(ids)):
            if xs[k] == gx[i] and ys[k] == gy[j] and (frame is None or frames[k] == frame):
                return k
        raise SystemExit(f"{view['id']}: no vertex ({i}, {j})")
    rows = []
    for i, j, u, v in view["rows"]:
        k = vertex(i, j, view.get("row_frame"))
        x, y = xs[k], ys[k]
        if s.get("framed"):
            depth = dict(s["framed"])[frames[k]]
            w = depth * (2.0 * x * u + 2.0 * y * v)
        else:
            w = s["fx"](x, y) * u + s["fy"](x, y) * v
        rows.append((ids[k], x, y, zs[k], u, v, w, frames[k] if frames else None))
    columns = [text("id", "source_row", [r[0] for r in rows])] + [
        number(n, [r[c] for r in rows]) for c, n in enumerate(["x", "y", "z", "u", "v", "w"], start=1)]
    mapping = {"x": "x", "y": "y", "z": "z", "u": "u", "v": "v", "w": "w", "id": "id"}
    if frames:
        columns.append(text("frame", "value", [r[7] for r in rows]))
        mapping["frame"] = "frame"
    figure["tables"].append({"id": "arrows", "columns": columns})
    graph_lift = {"surface": layer["id"], "height_derivative": "the function's own derivative along the arrow"}
    if view.get("bias_px"):
        graph_lift["bias_px"] = view["bias_px"]
    figure["layers"].append({"id": "vector", "name": "tangent", "role": "estimate", "geom": {"kind": "vector"},
                             "table": "arrows", "mapping": mapping,
                             "vector": vector_semantics(view["length"]), "graph_lift": graph_lift})
    marks = []
    for i, j in view.get("marks", []):
        k = vertex(i, j)
        marks.append((ids[k], xs[k], ys[k], zs[k]))
    if marks:
        figure["tables"].append({"id": "marks", "columns": [text("id", "source_row", [m[0] for m in marks])] + [
            number(n, [m[c] for m in marks]) for c, n in enumerate(["x", "y", "z"], start=1)]})
        figure["layers"].append({"id": "failed", "name": "derivative failed", "role": "failed",
                                 "geom": {"kind": "point"}, "table": "marks",
                                 "mapping": {"x": "x", "y": "y", "z": "z", "id": "id"},
                                 "graph_lift": {"surface": layer["id"]}})
    return rows, marks


# ---- the oracle --------------------------------------------------------------------------------


def page_map(scene, svg):
    """The page's scale and offset, fitted over every whole triangle's vertices (as `check` does)."""
    rows, rhs = [], []
    for t in sx.svg_triangles(svg):
        pts, _ = scene.triangle(t["cell"], t["half"])
        if any(p is None for p in pts) or scene.classify(pts) != "inside":
            continue
        for p, (px, py) in zip(pts, t["points"]):
            sxp, syp = scene.project(p)
            rows += [[sxp, 1.0, 0.0], [-syp, 0.0, 1.0]]
            rhs += [px, py]
    (s, cx, cy), *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    return float(s), float(cx), float(cy)


def boxed(scene, v):
    return np.array([scene.boxed(k, v[k]) for k in range(3)])


def derivative(scene, v, d):
    """The display map's derivative at `v` applied to `d`, by central differences of the oracle's map."""
    out = np.zeros(3)
    for k in range(3):
        h = 1e-7 * max(1.0, abs(v[k]))
        out[k] = (scene.boxed(k, v[k] + h) - scene.boxed(k, v[k] - h)) / (2.0 * h) * d[k]
    return out


def clip(a, b, half):
    t0, t1 = 0.0, 1.0
    for k in range(3):
        d = b[k] - a[k]
        for p, q in ((-d, a[k] + half[k]), (d, half[k] - a[k])):
            if p == 0.0:
                if q < 0.0:
                    return None
            else:
                r = q / p
                if p < 0.0:
                    t0 = max(t0, r)
                else:
                    t1 = min(t1, r)
    return (t0, t1) if t0 < t1 else None


def segment(scene, row, length, bias_box, anchor="tail"):
    """The oracle's tail and tip of a lifted row in the box."""
    _, x, y, z, u, v, w = row[:7]
    base = boxed(scene, (x, y, z)) + np.array([0.0, 0.0, bias_box])
    t = derivative(scene, (x, y, z), (u, v, w))
    if length["kind"] == "signed_raw":
        vec = length["scale"] * t
    else:
        vec = length["box"] * t / np.linalg.norm(t)
    back = {"tail": 0.0, "middle": 0.5, "tip": 1.0}[anchor]
    tail = base - back * vec
    return tail, tail + vec


def mesh(scene):
    out = []
    for i in range(len(scene.xs) - 1):
        for j in range(len(scene.ys) - 1):
            for half in ("lower", "upper"):
                pts, _ = scene.triangle((i, j), half)
                if all(p is not None for p in pts):
                    out.append(np.array(pts))
    return np.array(out)


def blocked(scene, q, triangles):
    """Whether the ray from `q` toward the eye meets a triangle (Moller-Trumbore, all at once)."""
    if scene.distance is None:
        d, reach = scene.toward, np.inf
    else:
        d = scene.distance * scene.toward - q
        reach = 1.0
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    e1, e2 = b - a, c - a
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-14
    det = np.where(ok, det, 1.0)
    s = q - a
    u = np.einsum("ij,ij->i", s, p) / det
    qv = np.cross(s, e1)
    v = (qv @ d) / det
    t = np.einsum("ij,ij->i", e2, qv) / det
    hit = ok & (u > 1e-9) & (v > 1e-9) & (u + v < 1.0 - 1e-9) & (t > 1e-6) & (t < reach)
    return bool(hit.any())


def glyph_lines(svg, layer):
    out = {}
    for line in svg.splitlines():
        if f'data-glyph="{layer}"' not in line:
            continue
        gid = re.search(r'data-id="([^"]+)"', line).group(1)
        part = re.search(r'data-part="(\w+)"', line).group(1)
        piece = re.search(r'data-piece="(\d+)"', line)
        nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", re.search(r' d="([^"]+)"', line).group(1))]
        out.setdefault(gid, []).append((part, list(zip(nums[0::2], nums[1::2])), int(piece.group(1)) if piece else None))
    return out


def hold(figure, svg, record, rows, marks, length, bias, failures, label, anchor="tail"):
    """Holds one rendering's lifted glyphs to the oracle."""
    scene = sx.Scene(figure)
    s, cx, cy = page_map(scene, svg)

    def page(p):
        X, Y = scene.project(np.asarray(p))
        return np.array([cx + s * X, cy - s * Y])
    half = 0.5 * np.array(scene.aspect)
    length = dict(length, box=length.get("length_px", 0.0) / s)
    bias_box = (bias or 0.0) / s
    triangles = mesh(scene)
    outcomes = {(g["layer"], g["id"]): g["outcome"] for g in record.get("glyphs", [])}
    drawn = glyph_lines(svg, "vector")
    out = {"id": label, "arrows": len(rows), "marks": len(marks), "page_scale": s, "classes": {},
           "line_distance_px": 0.0, "start_distance_px": 0.0, "apex_distance_px": 0.0, "class_disagreements": 0}
    for row in rows:
        gid = row[0]
        got = outcomes.get(("vector", gid))
        out["classes"][got] = out["classes"].get(got, 0) + 1
        tail, tip = segment(scene, row, length, bias_box, anchor)
        span = clip(tail, tip, half)
        if span is None:
            if got != "outside_view":
                failures.append(f"{label} {gid}: wholly outside the box, but {got}")
            continue
        start, end = tail + span[0] * (tip - tail), tail + span[1] * (tip - tail)
        a, b = page(start), page(end)
        n = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
        pieces = drawn.get(gid, [])
        shafts = [(pts, k) for part, pts, k in pieces if part == "shaft"]
        for pts, _ in shafts:
            for q in pts:
                out["line_distance_px"] = max(out["line_distance_px"], abs(float((np.array(q) - a) @ n)))
        # The pieces are painted in the painter's order; the first along the arrow is piece 0.
        first = [pts for pts, k in shafts if k == 0]
        if first:
            out["start_distance_px"] = max(out["start_distance_px"], float(np.linalg.norm(np.array(first[0][0]) - a)))
        heads = [pts for part, pts, _ in pieces if part == "head"]
        if heads and span[1] >= 1.0:
            out["apex_distance_px"] = max(out["apex_distance_px"], float(np.linalg.norm(np.array(heads[0][0]) - page(tip))))
        # Hiding: rays toward the eye from points along the segment inside the box.
        ts = np.linspace(span[0], span[1], SAMPLES + 2)[1:-1]
        visible = sum(not blocked(scene, tail + t * (tip - tail), triangles) for t in ts) / len(ts)
        agree = {"drawn": visible > 0.9, "clipped": visible > 0.9, "hidden": visible < 0.1,
                 "partly_hidden": visible < 0.995}.get(got, False)
        if visible > 0.995 and got not in ("drawn", "clipped"):
            agree = False
        if visible < 0.005 and got != "hidden":
            agree = False
        # Cut by the box is said of an arrow otherwise drawn whole; hiding takes precedence.
        if got in ("drawn", "clipped") and (got == "clipped") != (span[0] > 0.0 or span[1] < 1.0):
            agree = False
        if not agree:
            out["class_disagreements"] += 1
            failures.append(f"{label} {gid}: the page says {got}, rays see {visible:.3f} of it")
    for gid, x, y, z in marks:
        p = boxed(scene, (x, y, z)) + np.array([0.0, 0.0, bias_box])
        want = "hidden" if blocked(scene, p, triangles) else "drawn"
        got = outcomes.get(("failed", gid))
        out["classes"]["mark " + str(got)] = out["classes"].get("mark " + str(got), 0) + 1
        if got != want:
            out["class_disagreements"] += 1
            failures.append(f"{label} mark {gid}: the page says {got}, its ray says {want}")
    for key, what in (("line_distance_px", "a shaft piece is off the tangent's line"),
                      ("start_distance_px", "a shaft does not start where the segment enters the box"),
                      ("apex_distance_px", "a head's apex is not the tip")):
        if out[key] > 0.02:
            failures.append(f"{label}: {what} by {out[key]:.3f} px")
    return out


# ---- the run -----------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    parser.add_argument("--example", default="./target/release/examples/surface_evidence")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    binary, example = (root / args.binary).resolve(), (root / args.example).resolve()
    layer = root / "validation" / "surfaces"
    figures_dir = layer / "figures"
    for old in figures_dir.glob("lift.*.figure.json"):
        old.unlink()
    failures, scenes = [], []
    report = {"schema": "mantra.surface-lifts-evidence/v1alpha1"}
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        fixtures_dir, built = scratch / "fixtures", scratch / "figures"
        fixtures_dir.mkdir()
        built.mkdir()
        fx = surfaces()
        for s in fx:
            (fixtures_dir / f"{s['name']}.surface.json").write_bytes(json.dumps(fixture_json(s)).encode())
        sx.run(example, fixtures_dir, built)

        def render(spec, fid, *extra):
            rel = spec.relative_to(root)
            outs = {}
            for fmt in ("svg", "png"):
                a, b = scratch / f"{fid}-1.{fmt}", scratch / f"{fid}-2.{fmt}"
                for target in (a, b):
                    record = json.loads(sx.run(binary, "plot", "render", rel, "--format", fmt, "--dpi", int(DPI),
                                               "--output", target, *extra, cwd=root))
                outs[fmt] = a.read_bytes() == b.read_bytes()
                if fid in GALLERY and fmt == "png":
                    (layer / "assets" / f"{fid.replace('.', '_')}.png").write_bytes(a.read_bytes())
                if not outs[fmt]:
                    failures.append(f"{fid}: a second {fmt} render differs")
            return record, (scratch / f"{fid}-1.svg").read_text(), outs

        # Analytical surfaces.
        for s in fx:
            for view in s["views"]:
                figure = json.loads((built / f"{view['id']}.figure.json").read_text())
                rows, marks = lift(figure, s, view)
                spec = figures_dir / f"{view['id']}.figure.json"
                spec.write_bytes((json.dumps(figure, indent=1) + "\n").encode())
                valid = json.loads(sx.run(binary, "plot", "validate", spec.relative_to(root), cwd=root))["valid"]
                if not valid:
                    failures.append(f"{view['id']}: not valid")
                    continue
                if s.get("framed"):
                    frames = {}
                    for fid, _ in s["framed"]:
                        record, svg, outs = render(spec, f"{view['id']}.{fid}", "--frame", fid)
                        selected = sx.select_frame(figure, fid)
                        here = [r for r in rows if r[7] == fid]
                        rec = hold(selected, svg, record, here, [], view["length"], view.get("bias_px"), failures,
                                   f"{view['id']} {fid}")
                        rec["glyphs_recorded"] = len(record.get("glyphs", []))
                        frames[fid] = rec
                        if rec["glyphs_recorded"] != len(here):
                            failures.append(f"{view['id']} {fid}: {rec['glyphs_recorded']} glyphs for {len(here)} rows")
                        if not here and "behind the surface" in " ".join(record.get("rendered_notes", [])):
                            failures.append(f"{view['id']} {fid}: a frame with no rows speaks of glyphs")
                    page = html_page(binary, root, spec, scratch, figure, rows, view, failures)
                    scenes.append({"id": view["id"], "fixture": s["name"], "description": s["description"],
                                   "frames": frames, "page": page})
                    continue
                record, svg, outs = render(spec, view["id"])
                rec = hold(figure, svg, record, rows, marks, view["length"], view.get("bias_px"), failures, view["id"])
                rec.update({"fixture": s["name"], "description": s["description"], "renders_repeat": outs,
                            "projection": view["camera"].get("distance") and "perspective" or "orthographic",
                            "bias_px": view.get("bias_px"),
                            "notes": [n for n in record.get("rendered_notes", []) if n.startswith(("tangent", "derivative"))]})
                # Tangency in closed form: the normal (-fx, -fy, 1) is orthogonal to (u, v, w).
                if s.get("fx"):
                    rec["tangency"] = max(abs(-s["fx"](r[1], r[2]) * r[4] - s["fy"](r[1], r[2]) * r[5] + r[6])
                                          for r in rows)
                scenes.append(rec)
        # Expected outcomes the prose states.
        bowl = {r["id"]: r for r in scenes}
        hidden_plain = bowl["lift.bowl_hidden"]["classes"]
        if hidden_plain.get("drawn", 0) != 0:
            failures.append(f"bowl from above: a tangent drawn whole without a bias ({hidden_plain})")
        if bowl["lift.bowl_biased"]["classes"] != {"drawn": 5}:
            failures.append(f"bowl with a bias: {bowl['lift.bowl_biased']['classes']}")
        hills = ("lift.hill_low", "lift.hill_side", "lift.hill_perspective", "lift.hill_perspective_side")
        for v in hills:
            c = bowl[v]["classes"]
            if not (c.get("hidden") and c.get("drawn")):
                failures.append(f"{v}: the hill should draw and hide ({c})")
        if not all(any(bowl[v]["classes"].get(k) for v in hills) for k in ("drawn", "hidden", "partly_hidden")):
            failures.append("the hill's cameras should between them draw, hide and partly hide")
        report["scenes"] = scenes
        report["real"] = real(binary, root, layer, scratch, render, failures)
    report["gallery"] = GALLERY
    report["dpi"] = DPI
    evidence_provenance.stamp(report, root)
    (layer / "reports" / "lifts.json").write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    if failures:
        raise SystemExit("surface lift evidence:\n  " + "\n  ".join(failures))
    print(f"surface lift evidence: {len(scenes)} scenes, real grid and its failed gradient, all checks hold")


def html_page(binary, root, spec, scratch, figure, rows, view, failures):
    """The page's glyphs: each frame's own, their pieces on the oracle's segment at the viewer's scale."""
    a, b = scratch / "lift-1.html", scratch / "lift-2.html"
    for target in (a, b):
        sx.run(binary, "plot", "render", spec.relative_to(root), "--format", "html", "--output", target, cwd=root)
    html = a.read_text()
    match = re.search(r'<script type="application/json" id="mantra-figure">(.*?)</script>', html, re.S)
    payload = json.loads(match.group(1).replace("\\u003c", "<"))
    out = {"identical_on_rerun": a.read_bytes() == b.read_bytes(), "frames": {}, "box_distance": 0.0}
    for frame in payload["frames"]:
        fid = frame["id"]
        selected = sx.select_frame(figure, fid)
        scene = sx.Scene(selected)
        # The viewer's own scale: the declared camera fitting the box on the whole canvas.
        corners = [np.array([sx_ * h for sx_, h in zip(c, frame["half"])])
                   for c in [(i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]]
        xy = np.array([scene.project(c) for c in corners])
        w, h = payload["width"] - 2 * payload["margin"], payload["height"] - 2 * payload["margin"]
        scale = min(w / (xy[:, 0].max() - xy[:, 0].min()), h / (xy[:, 1].max() - xy[:, 1].min()))
        here = [r for r in rows if r[7] == fid]
        glyphs = frame.get("glyphs", [])
        out["frames"][fid] = len(glyphs)
        if [g["id"] for g in glyphs] != [r[0] for r in here]:
            failures.append(f"page {fid}: glyphs {[g['id'] for g in glyphs]} for rows {[r[0] for r in here]}")
            continue
        length = dict(view["length"], box=view["length"].get("length_px", 0.0) / scale)
        for g, row in zip(glyphs, here):
            tail, tip = segment(scene, row, length, (view.get("bias_px") or 0.0) / scale)
            d = (tip - tail) / np.linalg.norm(tip - tail)
            pieces = g["shape"]["pieces"]
            for p in pieces:
                for q in (np.array(p[4:7]), np.array(p[7:10])):
                    off = (q - tail) - ((q - tail) @ d) * d
                    out["box_distance"] = max(out["box_distance"], float(np.linalg.norm(off)))
            out["box_distance"] = max(out["box_distance"], float(np.linalg.norm(np.array(pieces[0][4:7]) - tail)))
    if out["box_distance"] > 1e-9 or not out["identical_on_rerun"]:
        failures.append(f"page: pieces {out['box_distance']:.2e} from the oracle's segment, rerun {out['identical_on_rerun']}")
    return out


def real(binary, root, layer, scratch, render, failures):
    """A real exploration's retained differentials on its own surface, by `plot surface --vectors`."""
    bundle = Path("validation/vectors/fixtures/grid.bundle")
    points = [json.loads(l) for l in (root / bundle / "points.ndjson").read_text().splitlines()
              if "stream_header" not in l]
    out = {}

    def plot(fid, source, *extra):
        spec = layer / "figures" / f"{fid}.figure.json"
        sx.run(binary, "plot", "surface", source, "--azimuth", "-55", "--elevation", "28", "--vectors",
               "--representation", "identity-chart-euclidean", "--stride", "2,2", "--offset", "1,1",
               "--length-px", "30", *extra, "--output", spec.relative_to(root), cwd=root)
        return spec, json.loads(spec.read_text())

    for fid, extra in (("lift.real_grid", ("--bias-px", "8")), ("lift.real_grid_plain", ())):
        spec, figure = plot(fid, bundle, *extra)
        vector = next(l for l in figure["layers"] if l["geom"]["kind"] == "vector")
        t = vector["table"]
        ids, xs, ys, zs, us, vs, ws = (sx.column(figure, t, k) for k in ("id", "x", "y", "z", "u", "v", "w"))
        by_id = {p["point_id"]: p for p in points}
        rows = list(zip(ids, xs, ys, zs, us, vs, ws))
        # The join and the exploration's own derivative, exactly.
        exact = all(z == by_id[int(i)]["value"] and w == by_id[int(i)]["axis_gradient"][0] * u
                    + by_id[int(i)]["axis_gradient"][1] * v for i, _, _, z, u, v, w in rows)
        # And the grid's own values' Richardson central differences along each arrow.
        grid = {tuple(p["grid_index"]): p for p in points}
        steps = [figure_steps(points, k) for k in (0, 1)]
        worst, checked = 0.0, 0
        n = max(p["grid_index"][0] for p in points)
        for i, _, _, _, u, v, w in rows:
            gi, gj = by_id[int(i)]["grid_index"]
            # Two steps from every edge, where the two-step difference exists.
            if not (2 <= gi <= n - 2 and 2 <= gj <= n - 2):
                continue
            checked += 1
            dd = 0.0
            for k, (c, step) in enumerate(zip((u, v), steps)):
                at = (lambda m, k=k: grid[(gi + m, gj)]["value"] if k == 0 else grid[(gi, gj + m)]["value"])
                d1 = (at(1) - at(-1)) / (2 * step)
                d2 = (at(2) - at(-2)) / (4 * step)
                dd += c * ((4 * d1 - d2) / 3)
            worst = max(worst, abs(dd - w) / max(1.0, abs(w)))
        record, svg, outs = render(spec, fid, *LARGE)
        rec = hold(figure, svg, record, [r + (None,) for r in rows], [], {"kind": "direction_only", "length_px": 30.0},
                   8.0 if extra else None, failures, fid, anchor="middle")
        rec.update({"exact_join_and_derivative": exact, "richardson_relative": worst,
                    "richardson_rows": checked, "renders_repeat": outs,
                    "notes": [n for n in record.get("rendered_notes", []) if n.startswith("differential")]})
        if not exact or worst > 1e-3 or checked == 0:
            failures.append(f"{fid}: join and derivative {exact}, Richardson {worst:.1e}")
        out[fid.split(".")[1]] = rec
    # A failed gradient: kept as a mark on the surface.
    edited = scratch / "grid_failed.bundle"
    edited.mkdir()
    lines = (root / bundle / "points.ndjson").read_text().splitlines()
    header, body = lines[0], [json.loads(l) for l in lines[1:]]
    failed = next(k for k, p in enumerate(body) if p["grid_index"] == [3, 5])
    body[failed].pop("axis_gradient", None)
    body[failed]["gradient_failure"] = "the adjoint solve failed"
    text_ = "\n".join([header] + [json.dumps(p, separators=(",", ":")) for p in body]) + "\n"
    (edited / "points.ndjson").write_bytes(text_.encode())
    edited_report = json.loads((root / bundle / "report.json").read_text())
    edited_report["point_table"]["sha256"] = hashlib.sha256(text_.encode()).hexdigest()
    (edited / "report.json").write_bytes(json.dumps(edited_report).encode())
    spec, figure = plot("lift.real_grid_failed", edited / "report.json", "--points", edited / "points.ndjson",
                        "--bias-px", "8")
    marks_layer = next(l for l in figure["layers"] if l["geom"]["kind"] == "point")
    t = marks_layer["table"]
    marks = list(zip(*(sx.column(figure, t, k) for k in ("id", "x", "y", "z"))))
    vector = next(l for l in figure["layers"] if l["geom"]["kind"] == "vector")
    vt = vector["table"]
    rows = [r + (None,) for r in zip(*(sx.column(figure, vt, k) for k in ("id", "x", "y", "z", "u", "v", "w")))]
    record, svg, outs = render(spec, "lift.real_grid_failed", *LARGE)
    # The mark is the marks layer's; relabel it for the oracle.
    for g in record.get("glyphs", []):
        if g["layer"] == marks_layer["id"]:
            g["layer"] = "failed"
    rec = hold(figure, svg, record, rows, marks, {"kind": "direction_only", "length_px": 30.0}, 8.0, failures,
               "lift.real_grid_failed", anchor="middle")
    rec.update({"marks": len(marks), "failed_id": marks[0][0] if marks else None, "renders_repeat": outs,
                "mark_lifted": marks_layer.get("graph_lift") is not None})
    if len(marks) != 1 or not rec["mark_lifted"]:
        failures.append(f"real failed gradient: {len(marks)} marks, lifted {rec['mark_lifted']}")
    out["failed_gradient"] = rec
    return out


def figure_steps(points, k):
    values = sorted({p["axis_values"][k] for p in points})
    return values[1] - values[0]


if __name__ == "__main__":
    main()
