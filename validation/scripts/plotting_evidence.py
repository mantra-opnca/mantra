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
    ]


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
        for name, command in builds(root):
            figure_path = layer / "figures" / f"{name}.figure.json"
            run(binary, "plot", *command, "--output", str(figure_path.relative_to(root)))
            figure = json.loads(figure_path.read_text())
            validated = json.loads(run(binary, "plot", "validate", str(figure_path.relative_to(root))))
            renders = []
            for theme in THEMES:
                for fmt in ["svg", "png"]:
                    first = scratch / f"{name}-{theme}-1.{fmt}"
                    second = scratch / f"{name}-{theme}-2.{fmt}"
                    record = json.loads(run(binary, "plot", "render", str(figure_path.relative_to(root)),
                                            "--format", fmt, "--theme", theme, "--output", str(first)))
                    run(binary, "plot", "render", str(figure_path.relative_to(root)),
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
            figures.append({
                "name": name,
                "command": "mantra plot " + " ".join(command),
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
    if not report["migration"]["valid"] or report["migration"]["migrated_schema_version"] != "mantra.plot-spec/v1alpha2":
        failures.append("the v1alpha1 fixture does not migrate")
    (layer / "reports" / "plotting.json").write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    if failures:
        raise SystemExit("plotting evidence: " + "; ".join(failures))
    print(f"plotting evidence: {len(figures)} figures, {sum(len(f['renders']) for f in figures)} renders, all identical on rerun")


if __name__ == "__main__":
    main()
