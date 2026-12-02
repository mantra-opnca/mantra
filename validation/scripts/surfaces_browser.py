#!/usr/bin/env python3
"""The viewer's browser evidence of issue #361 (`validation/surfaces/README.md`, "The viewer in a
browser"), on demand: `just on-demand surface-browser`.

Draws the committed framed scenes as HTML pages with `mantra plot render --format html` and opens
each in headless Chromium through Playwright. The geometry the viewer paints is held to an oracle
written here with NumPy from the page's own payload and camera, sharing no code with the viewer:

- **Projection.** Every painted triangle's camera-plane points must be the oracle's projection of
  its box points, to 1e-9.
- **Order and sides.** At the declared camera the painted order must be the poster SVG's, triangle
  for triangle, with the same fills. At three turned cameras (one from below, one from
  straight above, and through a perspective where the page declares one), at a lattice of points the triangle painted last of those covering a point must be
  the one nearest the eye, and every fill must be the top's colour where the oracle's normal faces
  the eye and the underside's where it does not.
- **Pixels.** Canvas pixels well inside the top triangle, and clear of every lifted glyph, must be
  its fill.
- **Lifted glyphs.** On pages with glyphs on the surface, every piece the payload carries is painted
  once, at the oracle's projection of its box points (through the page map the painted triangles
  fix) at every camera; at the declared camera each piece, head and mark of an arrow drawn
  `signed_raw` falls between the same triangles as in the poster SVG.
- **Behaviour.** Paused on the poster when loaded; the step, scrub, play and loop controls; keys only
  while the scene has focus; under reduced motion, play shows the next frame and never runs; the
  camera kept across frames and reset without changing the frame; with scripts disabled, the poster,
  summary and data and no viewer.

Writes `validation/surfaces/reports/browser.json` and a screenshot per page, and fails on any check.

    uv run --group browser python3 validation/scripts/surfaces_browser.py [ROOT] [--binary <path>]
"""

import argparse
import importlib.metadata
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

PAGES = ["frames.global", "frames.per_frame", "levels.global", "ellipsoid.below", "saddle.perspective",
         "lift.frames", "lift.hill_perspective", "lift.hill_low"]
# Glyphs drawn `signed_raw` are cut into the same pieces on the poster and in the viewer (a length in
# pixels is each rendering's own page scale): their order among the triangles is the poster's.
SAME_PIECES = {"lift.hill_perspective", "lift.hill_low"}
# One from below, one from behind, and straight down as "View from above" sets it.
TURNED = [{"azimuth_deg": 30.0, "elevation_deg": -25.0}, {"azimuth_deg": -140.0, "elevation_deg": 40.0},
          {"azimuth_deg": -90.0, "elevation_deg": 90.0}]


def run(binary, *args, cwd=None):
    done = subprocess.run([str(binary), *[str(a) for a in args]], capture_output=True, cwd=cwd)
    if done.returncode != 0:
        raise SystemExit(f"{binary} {' '.join(map(str, args))}: {done.stderr.decode().strip()}")
    return done.stdout.decode()


class Camera:
    """The declared camera, read here from the payload."""

    def __init__(self, c):
        a, e, r = (math.radians(c[k]) for k in ("azimuth_deg", "elevation_deg", "roll_deg"))
        self.toward = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        right0 = np.array([-math.sin(a), math.cos(a), 0.0])
        up0 = np.array([-math.sin(e) * math.cos(a), -math.sin(e) * math.sin(a), math.cos(e)])
        self.right = math.cos(r) * right0 + math.sin(r) * up0
        self.up = math.cos(r) * up0 - math.sin(r) * right0
        self.distance = c["distance"] if c["projection"] == "perspective" else None

    def plane(self, p):
        if self.distance is None:
            return np.array([p @ self.right, p @ self.up])
        w = self.distance - p @ self.toward
        return self.distance * np.array([p @ self.right, p @ self.up]) / w

    def nearness(self, p):
        along = p @ self.toward
        return along if self.distance is None else 1.0 / (self.distance - along)

    def top_seen(self, normal, p):
        if self.distance is None:
            return float(normal @ self.toward) >= 0.0
        return float(normal @ (self.distance * self.toward - p)) >= 0.0


def triangles(frame):
    """(layer, cell, half) -> (top, underside, normal, points) from a payload frame."""
    out = {}
    for s in frame["surfaces"]:
        for c in s["cells"]:
            for slot, half in ((4, "lower"), (5, "upper")):
                t = c[slot]
                if t is None:
                    continue
                pts = np.array(t[5:], dtype=float).reshape(-1, 3)
                # The oracle's own normal from the cell's corners, up the box.
                q = np.array(c[3], dtype=float).reshape(4, 3)
                a, b, d = (q[0], q[1], q[2]) if half == "lower" else (q[0], q[3], q[2])
                n = np.cross(b - a, d - a)
                n = n if n[2] > 0 else -n
                out[(s["layer"], (c[0], c[1]), half)] = (t[0], t[1], n, pts)
    return out


def inside(p, poly):
    """Barycentric weights of p in a triangle, or None; with a margin in plane units."""
    (ax, ay), (bx, by), (cx, cy) = poly[:3]
    det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(det) < 1e-15:
        return None
    l1 = ((by - cy) * (p[0] - cx) + (cx - bx) * (p[1] - cy)) / det
    l2 = ((cy - ay) * (p[0] - cx) + (ax - cx) * (p[1] - cy)) / det
    l3 = 1.0 - l1 - l2
    return (l1, l2, l3) if min(l1, l2, l3) > 1e-6 else None


def hold_geometry(painted, frame, camera, label, failures):
    """Projection, depth order and sides of what the viewer painted."""
    tris = triangles(frame)
    worst = 0.0
    sides_wrong = 0
    for p in painted:
        top, under, normal, pts = tris[(p["layer"], tuple(p["cell"]), p["tri"])]
        plane = np.array(p["plane"])
        want = np.array([camera.plane(q) for q in pts])
        worst = max(worst, float(np.max(np.abs(plane - want))))
        expected = top if camera.top_seen(normal, pts[0]) else under
        sides_wrong += p["fill"] != expected
    # The lattice: of the whole triangles covering a point, the last painted is the nearest.
    whole = [(k, np.array([camera.plane(q) for q in tris[(p["layer"], tuple(p["cell"]), p["tri"])][3]]),
              [camera.nearness(q) for q in tris[(p["layer"], tuple(p["cell"]), p["tri"])][3]])
             for k, p in enumerate(painted) if len(p["plane"]) == 3]
    allp = np.concatenate([w[1] for w in whole]) if whole else np.zeros((1, 2))
    lo, hi = allp.min(0), allp.max(0)
    boxes = np.array([[w[1][:, 0].min(), w[1][:, 1].min(), w[1][:, 0].max(), w[1][:, 1].max()] for w in whole])
    points = overlapping = wrong = 0
    n = 70
    for a in range(n):
        for b in range(n):
            q = lo + (hi - lo) * (np.array([a, b]) + 0.5) / n
            near = np.nonzero((boxes[:, 0] <= q[0]) & (boxes[:, 2] >= q[0]) & (boxes[:, 1] <= q[1]) & (boxes[:, 3] >= q[1]))[0]
            covering = []
            for k in near:
                w = inside(q, whole[k][1])
                if w is not None:
                    covering.append(sum(wi * di for wi, di in zip(w, whole[k][2])))
            if not covering:
                continue
            points += 1
            overlapping += len(covering) > 1
            if covering[-1] < max(covering) - 1e-9 * max(1.0, abs(max(covering))):
                wrong += 1
    out = {"triangles": len(painted), "plane_difference": worst, "sides_wrong": sides_wrong,
           "lattice": {"points": points, "overlapping": overlapping, "wrong": wrong}}
    if worst > 1e-9:
        failures.append(f"{label}: painted points {worst:.1e} from the oracle's projection")
    if sides_wrong:
        failures.append(f"{label}: {sides_wrong} triangles in the wrong side's colour")
    if wrong:
        failures.append(f"{label}: at {wrong} of {points} points the triangle painted last is not the nearest")
    return out


def pixels(page, painted, label, failures):
    """Canvas pixels well inside a triangle no later triangle reaches, and clear of every lifted glyph's
    ink, must be its fill."""
    samples = []
    ink = [np.array(g["page"]) for g in page.evaluate("window.mantraViewer.glyphs ? window.mantraViewer.glyphs() : []")]
    ink_boxes = np.array([[q[:, 0].min() - 8, q[:, 1].min() - 8, q[:, 0].max() + 8, q[:, 1].max() + 8] for q in ink]) \
        if ink else np.zeros((0, 4))
    pages = [np.array(p["page"]) for p in painted]
    boxes = np.array([[q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()] for q in pages])
    for k, q in enumerate(pages):
        if len(q) != 3:
            continue
        c = q.mean(0)
        dist = []
        for m in range(3):
            a, b = q[m], q[(m + 1) % 3]
            e = b - a
            length = float(np.hypot(*e))
            if length == 0.0:
                break
            dist.append(abs(e[0] * (c[1] - a[1]) - e[1] * (c[0] - a[0])) / length)
        if len(dist) < 3 or min(dist) < 3.0:
            continue
        later = boxes[k + 1:]
        if np.any((later[:, 0] - 3 <= c[0]) & (later[:, 2] + 3 >= c[0]) & (later[:, 1] - 3 <= c[1]) & (later[:, 3] + 3 >= c[1])):
            continue
        if np.any((ink_boxes[:, 0] <= c[0]) & (ink_boxes[:, 2] >= c[0]) & (ink_boxes[:, 1] <= c[1]) & (ink_boxes[:, 3] >= c[1])):
            continue
        samples.append([float(c[0]), float(c[1]), painted[k]["fill"]])
    got = page.evaluate("""(samples) => {
        const canvas = document.getElementById('mantra-canvas');
        const ctx = canvas.getContext('2d');
        const dpr = window.devicePixelRatio || 1;
        return samples.map(([x, y]) => Array.from(ctx.getImageData(Math.floor(x * dpr), Math.floor(y * dpr), 1, 1).data.slice(0, 3)));
    }""", samples)
    worst = 0
    for (_, _, fill), rgb in zip(samples, got):
        want = [int(fill[k:k + 2], 16) for k in (1, 3, 5)]
        worst = max(worst, max(abs(a - b) for a, b in zip(want, rgb)))
    if samples and worst > 3:
        failures.append(f"{label}: a canvas pixel is {worst} from its triangle's fill")
    return {"samples": len(samples), "max_channel_difference": worst}


def svg_order(svg):
    import re
    out = []
    for line in svg.splitlines():
        if "data-cell=" in line and "data-tri=" in line:
            cell = tuple(int(v) for v in re.search(r'data-cell="(\d+),(\d+)"', line).groups())
            out.append((cell, re.search(r'data-tri="(\w+)"', line).group(1), re.search(r' fill="(#[0-9A-Fa-f]{6})"', line).group(1)))
    return out


def svg_glyph_order(svg):
    """(id, part, piece) -> how many triangles the poster paints before it."""
    import re
    out, triangles = {}, 0
    for line in svg.splitlines():
        if "data-cell=" in line and "data-tri=" in line:
            triangles += 1
        elif "data-glyph=" in line:
            gid = re.search(r'data-id="([^"]+)"', line).group(1)
            part = re.search(r'data-part="(\w+)"', line).group(1)
            piece = re.search(r'data-piece="(\d+)"', line)
            out[(gid, part, int(piece.group(1)) if piece else None)] = triangles
    return out


def hold_glyphs(glyphs, painted, frame, camera, svg, label, failures):
    """The viewer's lifted glyphs: each piece once, at the oracle's projection of its box points through
    the page map the painted triangles fix, and (where the poster cuts the same pieces) between the
    same triangles as the poster."""
    rows, rhs = [], []
    for t in painted:
        for (x, y), (px, py) in zip(t["plane"], t["page"]):
            rows += [[x, 1.0, 0.0], [-y, 0.0, 1.0]]
            rhs += [px, py]
    (s, cx, cy), *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)

    def page(p):
        x, y = camera.plane(np.array(p))
        return np.array([cx + s * x, cy - s * y])
    want = {}
    for g in frame.get("glyphs", []):
        if g["shape"]["kind"] == "arrow":
            for k, q in enumerate(g["shape"]["pieces"]):
                want[(g["id"], k)] = (page(q[4:7]), page(q[7:10]))
    drawn = [g for g in glyphs if g["part"] == "piece"]
    worst = 0.0
    for g in drawn:
        a, b = want[(g["id"], g["piece"])]
        worst = max(worst, float(np.abs(np.array(g["page"][0]) - a).max()),
                    float(np.abs(np.array(g["page"][1]) - b).max()))
    out = {"pieces": len(drawn), "payload_pieces": len(want), "page_difference": worst,
           "marks": sum(g["part"] == "mark" for g in glyphs), "heads": sum(g["part"] == "head" for g in glyphs)}
    if len(drawn) != len(want) or len({(g["id"], g["piece"]) for g in drawn}) != len(drawn):
        failures.append(f"{label}: {len(drawn)} pieces painted for {len(want)} in the payload")
    if worst > 1e-6:
        failures.append(f"{label}: a piece is {worst:.1e} px from the oracle's projection")
    if svg is not None:
        poster = svg_glyph_order(svg)
        wrong = 0
        for g in glyphs:
            key = (g["id"], {"piece": "shaft"}.get(g["part"], g["part"]), g.get("piece"))
            if key in poster and poster[key] != g["after"]:
                wrong += 1
        out["placed_as_the_poster"] = sum(1 for g in glyphs
                                          if ({"piece": "shaft"}.get(g["part"], g["part"]) in ("shaft", "head", "mark"))
                                          and (g["id"], {"piece": "shaft"}.get(g["part"], g["part"]), g.get("piece")) in poster)
        out["placed_otherwise"] = wrong
        if wrong or not out["placed_as_the_poster"]:
            failures.append(f"{label}: {wrong} glyph parts painted between other triangles than the poster's")
    return out


def behaviour(browser, url, payload, label, failures):
    """The controls, keys, reduced motion, camera and the page without scripts."""
    out = {}
    n = len(payload["frames"])
    poster = payload["poster"]
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    state = lambda: page.evaluate("window.mantraViewer.state()")  # noqa: E731
    s0 = state()
    out["paused_on_poster"] = (not s0["playing"]) and s0["frame"] == poster
    out["poster_hidden_with_script"] = page.is_hidden("#mantra-poster") and page.is_visible("#mantra-canvas")
    camera0 = s0["camera"]
    # Keys act only while the scene has focus.
    page.focus("h1") if page.query_selector("h1[tabindex]") else page.evaluate("document.activeElement.blur()")
    page.keyboard.press("ArrowLeft")
    out["keys_ignored_without_focus"] = state()["camera"] == camera0
    page.focus("#mantra-canvas")
    page.keyboard.press("ArrowLeft")
    out["keys_turn_with_focus"] = abs(state()["camera"]["azimuth_deg"] - (camera0["azimuth_deg"] - 5)) < 1e-9
    if n > 1:
        turned = state()["camera"]
        page.keyboard.press(".")
        out["key_steps_frame"] = state()["frame"] == min(poster + 1, n - 1) or poster == n - 1
        page.click("#mantra-prev")
        page.click("#mantra-next")
        out["camera_kept_across_frames"] = state()["camera"] == turned
        before = state()["frame"]
        page.click("#mantra-reset")
        after = state()
        out["reset_keeps_frame"] = after["camera"] == camera0 and after["frame"] == before
        page.evaluate("(k) => { const s = document.getElementById('mantra-scrub'); s.value = String(k); s.dispatchEvent(new Event('input')); }", 0)
        out["scrub"] = state()["frame"] == 0 and page.get_attribute("#mantra-scrub", "aria-valuetext") == payload["frames"][0]["ticker"]
        out["ticker"] = page.inner_text("#mantra-ticker") == payload["frames"][0]["ticker"]
        # Play without a loop runs to the last frame and stops there.
        interval = payload["frame_axis"]["interval_ms"]
        page.select_option("#mantra-speed", "2")
        page.click("#mantra-play")
        playing = state()["playing"]
        page.wait_for_timeout(int(interval / 2 * (n - 1) + interval + 300))
        end = state()
        out["plays_to_the_end_and_stops"] = playing and end["frame"] == n - 1 and not end["playing"]
        # With the loop, it comes round again; pausing stops it.
        page.check("#mantra-loop")
        page.click("#mantra-play")
        seen = set()
        for _ in range(2 * n + 2):
            page.wait_for_timeout(int(interval / 2))
            seen.add(state()["frame"])
        page.click("#mantra-play")
        out["loops"] = seen == set(range(n)) and not state()["playing"]
    # "View from above" turns the camera straight down, x to the right, and keeps the frame.
    before = state()
    page.click("#mantra-above")
    above = state()
    out["view_from_above_keeps_frame"] = (above["camera"]["azimuth_deg"] == -90 and above["camera"]["elevation_deg"] == 90
                                          and above["camera"].get("roll_deg") == before["camera"].get("roll_deg")
                                          and above["frame"] == before["frame"])
    page.click("#mantra-reset")
    out["script_errors"] = errors
    page.close()
    # Reduced motion: play shows the next frame and never runs.
    if n > 1:
        context = browser.new_context(reduced_motion="reduce")
        page = context.new_page()
        page.goto(url)
        page.click("#mantra-play")
        s = page.evaluate("window.mantraViewer.state()")
        out["reduced_motion_steps"] = s["reducedMotion"] and not s["playing"] and s["frame"] == (poster + 1) % n
        context.close()
    # Without scripts: the poster, the summary and the data; no viewer.
    context = browser.new_context(java_script_enabled=False)
    page = context.new_page()
    page.goto(url)
    out["without_script"] = (page.is_visible("#mantra-poster svg") and page.is_hidden("#mantra-viewer")
                             and page.is_visible("#mantra-summary") and page.query_selector("#mantra-data table") is not None)
    context.close()
    for key, value in out.items():
        if value is False or (key == "script_errors" and value):
            failures.append(f"{label}: {key.replace('_', ' ')} fails ({value})")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    binary = (root / args.binary).resolve()
    layer = root / "validation" / "surfaces"
    from playwright.sync_api import sync_playwright
    failures, pages = [], []
    with tempfile.TemporaryDirectory() as scratch, sync_playwright() as p:
        scratch = Path(scratch)
        browser = p.chromium.launch()
        version = browser.version
        for fid in PAGES:
            spec = layer / "figures" / f"{fid}.figure.json"
            html = scratch / f"{fid}.html"
            svg = scratch / f"{fid}.svg"
            run(binary, "plot", "render", spec, "--format", "html", "--output", html, cwd=root)
            run(binary, "plot", "render", spec, "--format", "svg", "--output", svg, cwd=root)
            text = html.read_text()
            start = text.index('id="mantra-figure">') + len('id="mantra-figure">')
            payload = json.loads(text[start:text.index("</script>", start)])
            url = html.as_uri()
            rec = {"id": fid, "frames": len(payload["frames"])}
            page = browser.new_page(viewport={"width": 1100, "height": 900})
            page.goto(url)
            frame = payload["frames"][payload["poster"]]
            painted = page.evaluate("window.mantraViewer.painted()")
            camera = Camera(payload["camera"])
            rec["declared"] = hold_geometry(painted, frame, camera, f"{fid} declared", failures)
            order = [(tuple(q["cell"]), q["tri"], q["fill"]) for q in painted]
            rec["declared"]["same_order_and_fills_as_the_svg"] = order == svg_order(svg.read_text())
            if not rec["declared"]["same_order_and_fills_as_the_svg"]:
                failures.append(f"{fid}: the viewer's order or fills are not the poster SVG's")
            rec["declared"]["pixels"] = pixels(page, painted, f"{fid} declared", failures)
            if frame.get("glyphs"):
                rec["glyphs"] = hold_glyphs(page.evaluate("window.mantraViewer.glyphs()"), painted, frame, camera,
                                            svg.read_text() if fid in SAME_PIECES else None,
                                            f"{fid} declared", failures)
            page.screenshot(path=str(layer / "assets" / f"viewer_{fid.replace('.', '_')}.png"))
            rec["turned"] = []
            for c in TURNED:
                page.evaluate("(c) => window.mantraViewer.setCamera(c)", c)
                painted = page.evaluate("window.mantraViewer.painted()")
                label = f"{fid} at {c['azimuth_deg']:g}/{c['elevation_deg']:g}"
                held = hold_geometry(painted, frame, Camera(dict(payload["camera"], **c)), label, failures)
                held["camera"] = c
                held["pixels"] = pixels(page, painted, label, failures)
                if frame.get("glyphs"):
                    held["glyphs"] = hold_glyphs(page.evaluate("window.mantraViewer.glyphs()"), painted, frame,
                                                 Camera(dict(payload["camera"], **c)), None, label, failures)
                rec["turned"].append(held)
            page.close()
            rec["behaviour"] = behaviour(browser, url, payload, fid, failures)
            pages.append(rec)
        browser.close()
    report = {"schema": "mantra.surfaces-browser-evidence/v1alpha1", "chromium": version,
              "playwright": importlib.metadata.version("playwright"), "pages": pages}
    evidence_provenance.stamp(report, root)
    (layer / "reports" / "browser.json").write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    if failures:
        raise SystemExit("surface browser evidence:\n  " + "\n  ".join(failures))
    print(f"surface browser evidence: {len(pages)} pages, every check holds")


if __name__ == "__main__":
    main()
