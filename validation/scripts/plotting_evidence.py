#!/usr/bin/env python3
"""The plotting evidence of issue #87 (`validation/plotting/README.md`).

Builds every `mantra plot` builder's figure from committed artifacts (a frozen golden run bundle, the
oral event document, the oral simulation replicates), checks each one, renders each as SVG and
PNG under the three built-in themes, renders every one a second time and compares the bytes, and
reads the v1alpha1 fixture through the migration. Writes `validation/plotting/reports/plotting.json`,
the figures under `validation/plotting/figures/` and the light-theme images under
`validation/plotting/assets/`, and fails on any claim the README makes that the run does not hold.

    python3 validation/scripts/plotting_evidence.py [ROOT] [--binary PATH]
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402

THEMES = ["light", "dark", "print"]


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def run(binary, *args):
    completed = subprocess.run([binary, *args], capture_output=True, text=True)
    if completed.returncode != 0:
        raise SystemExit(f"mantra {' '.join(args)} failed: {completed.stderr.strip()}")
    return completed.stdout


def grid_simulations(binary, scratch):
    """Dense time-grid simulations (issue #87) for the ridgelines: large, so written to scratch;
    their seeds make them reproducible."""
    single = scratch / "single_grid.json"
    q12h = scratch / "q12h_grid.json"
    run(binary, "simulate", "validation/basic/fixtures/simple_truth.model.json",
        "validation/basic/fixtures/simple_population.events.json", "--replicates", "25", "--seed", "87",
        "--sample-grid", "0:24:0.25", "--output", str(single))
    run(binary, "simulate", "validation/basic/fixtures/simple_truth.model.json",
        "validation/plotting/fixtures/q12h.events.json", "--replicates", "25", "--seed", "87",
        "--sample-grid", "0:108:0.25", "--output", str(q12h))
    return single, q12h


def ridgelines(single, q12h):
    common = ["--time-unit", "h", "--unit", "mg/L", "--overlap", "4", "--points", "96"]
    pair = ["--source", f"first dose={q12h}", "--source", f"steady state={q12h}",
            "--window", "first dose=0:12", "--window", "steady state=96:108"]
    return [
        ("ridgeline", ["ridgeline", "--source", f"single dose={single}", *common]),
        ("ridgeline_first_vs_steady", ["ridgeline", *pair, *common]),
        ("ridgeline_panels", ["ridgeline", *pair, *common, "--panels"]),
    ]


def builds(root):
    # A frozen copy of the golden run bundle: `just validation` rewrites the original with a new
    # bundle id each run, which every footer and SVG metadata would carry.
    bundle = "validation/plotting/fixtures/golden_bundle"
    diagnostics = json.loads((root / bundle / "diagnostics.json").read_text())
    subject = diagnostics["subjects"][0]["subject"]
    events = "fixtures/one_compartment_oral.events.json"
    first = json.loads((root / events).read_text())["records"][0]["subject"]
    simulation = "validation/simulation/reports/oral_simulation_replicates.json"
    return [
        ("timeline", ["timeline", events, "--subject", first]),
        ("observations", ["observations", bundle, "--diagnostics", bundle, "--subject", subject]),
        ("cwres_vs_time", ["residuals", bundle, "--kind", "cwres", "--against", "time"]),
        ("cwres_vs_prediction", ["residuals", bundle, "--kind", "cwres", "--against", "prediction"]),
        ("shrinkage", ["shrinkage", bundle]),
        ("simulation", ["simulation", simulation, "--replicate", "0"]),
        ("fit_trace", ["trace", bundle]),
        ("residual_histogram", ["residual-histogram", bundle, "--kind", "cwres"]),
        ("residual_qq", ["residual-qq", bundle, "--kind", "cwres"]),
        ("forest", ["forest", bundle, "--level", "0.95"]),
        ("correlation", ["correlation", bundle]),
        ("spectrum", ["spectrum", bundle]),
        ("trajectories", ["trajectories", simulation, "--limit", "40"]),
        ("envelope", ["envelope", simulation, "--minimum", "10"]),
    ]


# --- An independent check of the themes' accessibility (WCAG 2.2, Machado et al. 2009) -------

def _linear(c):
    c = c / 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _rgb(hexcolor):
    h = hexcolor.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


def _luminance(hexcolor):
    r, g, b = (_linear(c) for c in _rgb(hexcolor))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    la, lb = _luminance(a), _luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


MACHADO = {
    "protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
    "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
    "tritan": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]],
}


def _lab(linear):
    r, g, b = linear
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883
    f = lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116  # noqa: E731
    return (116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z)))


def _simulate(hexcolor, vision):
    linear = [_linear(c) for c in _rgb(hexcolor)]
    if vision == "normal":
        return linear
    m = MACHADO[vision]
    return [min(1.0, max(0.0, sum(m[i][k] * linear[k] for k in range(3)))) for i in range(3)]


def min_delta_e(palette):
    worst = (float("inf"), None)
    for vision in ["normal", "protan", "deutan", "tritan"]:
        for i in range(len(palette)):
            for j in range(i + 1, len(palette)):
                a, b = _lab(_simulate(palette[i], vision)), _lab(_simulate(palette[j], vision))
                d = sum((p - q) ** 2 for p, q in zip(a, b)) ** 0.5
                if d < worst[0]:
                    worst = (d, f"{palette[i]} / {palette[j]} ({vision})")
    return worst


def accessibility(binary):
    out = []
    for theme in THEMES:
        t = json.loads(run(binary, "plot", "theme", theme))
        c, bg = t["colors"], t["colors"]["background"]
        palette = t["palette"]["qualitative"]
        distinct = list(dict.fromkeys(palette))
        worst = min_delta_e(distinct) if theme != "print" else (None, "greys only: told apart by shape and dash")
        out.append({
            "theme": theme,
            "background": bg,
            "text": round(contrast(c["text"], bg), 2),
            "muted": round(contrast(c["muted"], bg), 2),
            "axis": round(contrast(c["axis"], bg), 2),
            "palette_minimum": round(min(contrast(p, bg) for p in palette), 2),
            "palette_minimum_colour": min(palette, key=lambda p: contrast(p, bg)),
            "cvd_minimum_delta_e": None if worst[0] is None else round(worst[0], 1),
            "cvd_closest_pair": worst[1],
        })
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="./target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    os.chdir(root)
    layer = root / "validation" / "plotting"
    for sub in ["figures", "assets", "reports"]:
        (layer / sub).mkdir(parents=True, exist_ok=True)
    binary = args.binary
    figures = []
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        single, q12h = grid_simulations(binary, scratch)
        for name, command in builds(root) + ridgelines(single, q12h):
            # A ridgeline's figure is large; it is kept beside its gridded simulation in scratch.
            figure_dir = scratch if name.startswith("ridgeline") else layer / "figures"
            figure_path = figure_dir / f"{name}.figure.json"
            spec = str(figure_path.relative_to(root)) if figure_dir != scratch else str(figure_path)
            run(binary, "plot", *command, "--output", spec)
            figure = json.loads(figure_path.read_text())
            validated = json.loads(run(binary, "plot", "validate", spec))
            renders = []
            for theme in THEMES:
                for fmt in ["svg", "png"]:
                    first = scratch / f"{name}-{theme}-1.{fmt}"
                    second = scratch / f"{name}-{theme}-2.{fmt}"
                    size = ["--width", "720", "--height", "860"] if name.startswith("ridgeline") else []
                    record = json.loads(run(binary, "plot", "render", spec, *size,
                                            "--format", fmt, "--theme", theme, "--output", str(first)))
                    run(binary, "plot", "render", spec, *size,
                        "--format", fmt, "--theme", theme, "--output", str(second))
                    a, b = first.read_bytes(), second.read_bytes()
                    if theme == "light":
                        (layer / "assets" / f"{name}.{fmt}").write_bytes(a)
                    renders.append({
                        "theme": theme,
                        "format": fmt,
                        "bytes": len(a),
                        "byte_digest": digest(a),
                        "identical_on_rerun": a == b,
                        "record_digest_matches": record["byte_digest"] == digest(a),
                        "figure_digest": record["figure_digest"],
                        "theme_digest": record["theme_digest"],
                        "rendered_notes": record.get("rendered_notes", []),
                    })
            # Rows of the tables the layers draw: every record a mark stands for.
            drawn = {layer.get("table") for layer in figure["layers"] if layer.get("table")}
            rows = sum(
                len(table["columns"][0]["values"].get("data", table["columns"][0]["values"].get("codes", [])))
                for table in figure.get("tables", [])
                if table["id"] in drawn and table["columns"]
            )
            shown = [c.replace(str(scratch) + "/", "<grid simulation>/") for c in command]
            figures.append({
                "name": name,
                "command": "mantra plot " + " ".join(shown),
                "analysis": figure.get("analysis"),
                "title": figure["title"],
                "valid": validated["valid"],
                "figure_digest": validated["digest"],
                "layers": len(figure["layers"]),
                "tables": len(figure.get("tables", [])),
                "rows": rows,
                "notes": figure.get("notes", []),
                "sources": figure["provenance"].get("sources", []),
                "renders": renders,
            })
        # The catalog (issue #87, slice 2): figures written by the `plot_catalog` example from the
        # builders' API, each checked and rendered under every theme twice.
        subprocess.run(["./target/release/examples/plot_catalog"], check=True, capture_output=True)
        catalog = []
        for path in sorted((layer / "catalog").glob("*.figure.json")):
            name = path.name[: -len(".figure.json")]
            validated = json.loads(run(binary, "plot", "validate", str(path.relative_to(root))))
            identical = 0
            renders = 0
            for theme in THEMES:
                for fmt in ["svg", "png"]:
                    a_path, b_path = scratch / f"c-{name}-{theme}-1.{fmt}", scratch / f"c-{name}-{theme}-2.{fmt}"
                    for target in (a_path, b_path):
                        run(binary, "plot", "render", str(path.relative_to(root)), "--format", fmt,
                            "--theme", theme, "--output", str(target))
                    a, b = a_path.read_bytes(), b_path.read_bytes()
                    renders += 1
                    identical += a == b
                    if theme == "light" and fmt == "png":
                        (layer / "assets" / f"catalog_{name}.png").write_bytes(a)
            figure = json.loads(path.read_text())
            catalog.append({
                "name": name,
                "analysis": figure.get("analysis"),
                "title": figure["title"],
                "valid": validated["valid"],
                "layers": [f"{l['geom']['kind']}" for l in figure["layers"]],
                "stats": sorted({l["stat"]["transform"] for l in figure["layers"] if "stat" in l}),
                "positions": sorted({l["position"]["kind"] for l in figure["layers"] if "position" in l}),
                "fill": (figure.get("fill") or {}).get("kind"),
                "panels": validated.get("panels"),
                "renders": renders,
                "identical": identical,
            })
        # The v1alpha1 fixture, read through the migration.
        old = "validation/project/fixtures/plot_spec_event_timeline.v1alpha1.json"
        migrated_path = scratch / "migrated.json"
        run(binary, "plot", "migrate", old, "--output", str(migrated_path))
        migrated = json.loads(migrated_path.read_text())
        validated = json.loads(run(binary, "plot", "validate", old))
    report = {
        "schema": "mantra.plotting-evidence/v1alpha1",
        "figures": figures,
        "migration": {
            "source": old,
            "source_schema_version": validated["schema_version"],
            "migrated_schema_version": migrated["schema_version"],
            "valid": validated["valid"],
            "migrated": validated["migrated"],
            "layers": len(migrated["layers"]),
        },
        "themes": THEMES,
        "catalog": catalog,
        "accessibility": accessibility(binary),
    }
    evidence_provenance.stamp(report, root)
    # What the README states.
    failures = []
    for figure in figures:
        if not figure["valid"]:
            failures.append(f"{figure['name']} is not a valid figure")
        for r in figure["renders"]:
            if not r["identical_on_rerun"]:
                failures.append(f"{figure['name']} {r['theme']} {r['format']} differs on a second render")
            if not r["record_digest_matches"]:
                failures.append(f"{figure['name']} {r['theme']} {r['format']}: the record's digest is not the file's")
            if r["figure_digest"] != figure["figure_digest"]:
                failures.append(f"{figure['name']}: a render names another figure")
    for entry in catalog:
        if not entry["valid"] or entry["identical"] != entry["renders"]:
            failures.append(f"catalog {entry['name']}: valid {entry['valid']}, {entry['identical']}/{entry['renders']} identical")
    for a in report["accessibility"]:
        if a["text"] < 4.5 or a["muted"] < 4.5 or a["axis"] < 3.0 or a["palette_minimum"] < 3.0:
            failures.append(f"theme {a['theme']} misses a WCAG contrast minimum")
        if a["cvd_minimum_delta_e"] is not None and a["cvd_minimum_delta_e"] < 15.0:
            failures.append(f"theme {a['theme']}: palette colours closer than ΔE 15 under simulated CVD")
    if not report["migration"]["valid"] or report["migration"]["migrated_schema_version"] != "mantra.plot-spec/v1alpha2":
        failures.append("the v1alpha1 fixture does not migrate")
    (layer / "reports" / "plotting.json").write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    if failures:
        raise SystemExit("plotting evidence: " + "; ".join(failures))
    print(f"plotting evidence: {len(figures)} figures, {sum(len(f['renders']) for f in figures)} renders, all identical on rerun")


if __name__ == "__main__":
    main()
