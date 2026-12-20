#!/usr/bin/env python3
"""The model map evidence of issue #334 (`validation/model_map/README.md`).

For each committed fixture it projects the model map through the binary (`mantra model show --view
map`) and reads it back from every rendering, here, with parsers of its own: the JSON, the flat
tables, the 7-bit ASCII and Unicode matrices, the tiled and the coordinate-list forms at narrow
widths, the figure (`mantra plot model-map`) and the SVG the plot renderer draws from it (each
cell's text placed against the axis labels by its coordinates). Every reading must be the JSON's
cells. The committed v1alpha1 documents of each fixture that predates v1alpha2 (`validation/model_map/fixtures/v1alpha1/`,
printed before `mantra.model-map/v1alpha2`) are drawn by the same command, which migrates them on
reading, and their figures' cells must be the JSON's too. It also reads the dependency profile's
matrix back from the text against the JSON's reads,
renders every figure twice as SVG and PNG and compares the bytes, and checks that the package is
untouched and the map names the package's own semantic hash. Writes
`validation/model_map/reports/model_map.json`, the ASCII renderings under `validation/model_map/maps/`
and the figures under `validation/model_map/assets/`, and fails on any claim the README makes that
the run does not hold.

    python3 validation/scripts/model_map_evidence.py [ROOT] [--binary PATH]
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_provenance  # noqa: E402
from evidence_tier import asset_name, report_path  # noqa: E402

# (name, fixture, columns per figure tile or None): one per component kind, the composed and
# event-driven generic_ode models, and the dose modifiers and effect levels the ledger states.
FIXTURES = [
    ("oral_one_compartment", "fixtures/one_compartment_oral.model.json", None),
    ("michaelis_menten", "fixtures/one_compartment_michaelis_menten_multi_dose.model.json", None),
    ("zero_order", "fixtures/one_compartment_zero_order_elimination_multi_dose.model.json", None),
    ("mammillary_multi_route", "fixtures/mammillary_multi_route_depot.model.json", None),
    ("mammillary_complex", "fixtures/mammillary_complex_transit_late_depot.model.json", None),
    ("transit_savic", "fixtures/two_compartment_transit_savic.model.json", None),
    ("enterohepatic", "fixtures/parent_metabolite_enterohepatic.model.json", None),
    ("tmdd", "validation/global_start/fixtures/full_tmdd.model.json", None),
    ("lagged_oral_ode", "validation/model_composition/fixtures/pk_oral_lagged.model.json", None),
    ("group_occasion", "fixtures/one_compartment_iv_bolus_group_iov.model.json", None),
    ("event_rescue", "validation/model_events/fixtures/reached.model.json", None),
    ("clock_readout", "validation/clocks/fixtures/one_value.model.json", None),
    ("platelet", "validation/model_events/fixtures/platelet.model.json", 7),
    # Declared reactions (#329): each species' flows to the species its reactions produce.
    ("receptor_network", "fixtures/reactions/ligand_receptor_signal.model.json", None),
]
# The figures the README shows.
GALLERY = ["oral_one_compartment", "enterohepatic", "tmdd", "platelet_tile_1", "receptor_network"]
NARROW = 60
# PNG resolution: 1.5 pixels per CSS pixel, so the ledger's small type stays sharp.
DPI = "144"
LIST_WIDTH = 20
# The committed v1alpha1 documents by fixture name (set in `main`).
V1ALPHA1_DIR = None
V1ALPHA1 = {}


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def run(binary, *args):
    completed = subprocess.run([binary, *args], capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(f"mantra {' '.join(args)}: {completed.stderr.decode().strip()}")
    return completed.stdout.decode()


# ---- readers -----------------------------------------------------------------------------------


def json_cells(m):
    index = {node["id"]: i for i, node in enumerate(m["nodes"])}
    cells = {}
    for r in m["relations"]:
        cells.setdefault((index[r["source"]], index[r["target"]]), []).append(r["display_id"])
    return {k: ",".join(v) for k, v in cells.items()}


def table_cells(t):
    cells = {}
    for r in t["relations"]:
        cells.setdefault((r["row"] - 1, r["column"] - 1), []).append(r["display_id"])
    return {k: ",".join(v) for k, v in cells.items()}


GLYPHS = {"ascii": ("|", ".", "-", "->"), "unicode": ("│", "·", "─", "→")}


def matrix_block(lines, start, bar, rule):
    """(header numbers, rows) of the matrix whose header is at `start`."""
    header = [int(n) - 1 for n in lines[start].split(bar, 1)[1].split()]
    assert set(lines[start + 1]) == {rule}, lines[start + 1]
    rows = []
    i = start + 2
    while i < len(lines) and bar in lines[i]:
        label, right = lines[i].split(bar, 1)
        rows.append((int(label.split()[0]) - 1, right.split()))
        i += 1
    return header, rows, i


def text_cells(text, charset):
    """The cells of a text map's matrix, its tiles or its coordinate list, by layout."""
    bar, empty, rule, arrow = GLYPHS[charset]
    lines = text.split("\n")
    body = lines[: lines.index("nodes:")]
    cells, layout = {}, "matrix"
    if any(line.startswith("the matrix is wider") and "coordinate list" in line for line in body):
        layout = "list"
        start = next(i for i, line in enumerate(body) if line.startswith("the matrix is wider")) + 1
        for line in body[start:]:
            if not line.strip():
                break
            coordinate, ids = line.rsplit(":", 1)
            source, target = coordinate.split(f" {arrow} ")
            cells[(int(source.split()[0]) - 1, int(target.split()[0]) - 1)] = ids.strip()
        return cells, layout
    starts = [i + 1 for i, line in enumerate(body) if line.startswith("tile ")]
    if starts:
        layout = f"{len(starts)} tiles"
    else:
        starts = [next(i for i, line in enumerate(body) if line.startswith(" ") and bar in line)]
    for start in starts:
        header, rows, _ = matrix_block(body, start, bar, rule)
        for row, values in rows:
            for k, value in enumerate(values):
                if header[k] != row and value != empty:
                    cells[(row, header[k])] = value
    return cells, layout


def dependency_cells(text):
    """(input row, column header) of every `x` in the dependency matrix, whole or tiled."""
    lines = text.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("dependencies ("))
    end = lines.index("inputs:")
    out, header = set(), []
    for line in lines[start:end]:
        if "|" not in line or line.startswith("dependencies"):
            continue
        label, right = line.split("|", 1)
        if not label.strip():
            header = right.split()
            continue
        for k, value in enumerate(right.split()):
            if value == "x":
                out.add((int(label.split()[0]) - 1, header[k]))
    return out


def svg_cells(svg, figure):
    """The cells the SVG draws: each cell text at the nearest column label by x and row label by
    y, the axis labels being the texts that spell a scale's level."""
    columns, rows = figure["x"]["levels"], figure["y"]["levels"]
    root = ElementTree.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    cell_texts = []
    for group in root.iter(f"{ns}g"):
        if group.get("data-table") == "labels":
            cell_texts = [(float(t.get("x")), float(t.get("y")), t.text) for t in group.iter(f"{ns}text")]
    xs, ys = [], []
    data = {id(t) for g in root.iter(f"{ns}g") if g.get("class") == "data" for t in g.iter(f"{ns}text")}
    for t in root.iter(f"{ns}text"):
        if id(t) in data:
            continue
        rotated = (t.get("transform") or "").startswith("rotate(")
        anchor = t.get("text-anchor") or "start"
        if t.text in columns and (rotated or anchor == "middle"):
            xs.append((float(t.get("x")), int(t.text.split()[0]) - 1))
        if t.text in rows and not rotated and anchor == "end":
            ys.append((float(t.get("y")), int(t.text.split()[0]) - 1))
    assert len(xs) == len(columns) and len(ys) == len(rows), (len(xs), len(ys))
    cells = {}
    for x, y, text in cell_texts:
        column = min(xs, key=lambda c: abs(c[0] - x))[1]
        row = min(ys, key=lambda r: abs(r[0] - y))[1]
        if row == column:
            assert text.startswith("["), text
        else:
            cells[(row, column)] = text
    return cells


def figure_cells(figure):
    table = next(t for t in figure["tables"] if t["id"] == "labels")
    column = {c["name"]: c["values"] for c in table["columns"]}

    def level(name, i):
        values = column[name]
        return int(values["levels"][values["codes"][i]].split()[0]) - 1

    cells = {}
    for i, text in enumerate(column["label"]["data"]):
        r, c = level("row", i), level("column", i)
        if r != c:
            cells[(r, c)] = text
    return cells


# ---- rendering ---------------------------------------------------------------------------------


def render(binary, spec, fmt, output, figure):
    """Renders at the first size its ledger fits: the renderer refuses a smaller one by name."""
    columns, rows = len(figure["x"]["levels"]), len(figure["y"]["levels"])
    width = max(760, 300 + 70 * columns)
    height = 360 + 50 * rows
    while True:
        try:
            record = json.loads(run(binary, "plot", "render", str(spec), "--format", fmt, "--output", str(output),
                                    "--width", str(width), "--height", str(height), "--dpi", DPI))
            return record, width, height
        except RuntimeError as error:
            if "does not fit" not in str(error):
                raise
            height += 100


def figures_of(binary, fixture, per_tile, n):
    """[(name suffix, extra args)] for the whole map, or each tile of it."""
    if per_tile is None:
        return [("", [])]
    count = -(-n // per_tile)
    return [(f"_tile_{t}", ["--tile-columns", str(per_tile), "--tile", str(t)]) for t in range(1, count + 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--binary", default="target/release/mantra")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    binary = str((root / args.binary) if not Path(args.binary).is_absolute() else Path(args.binary))
    layer = root / "validation" / "model_map"
    global V1ALPHA1_DIR, V1ALPHA1
    V1ALPHA1_DIR = layer / "fixtures" / "v1alpha1"
    index = json.loads((V1ALPHA1_DIR / "index.json").read_text())
    V1ALPHA1 = {entry["name"]: entry for entry in index["fixtures"]}
    for sub in ("reports", "maps", "assets"):
        (layer / sub).mkdir(parents=True, exist_ok=True)
    failures, entries = [], []
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        for name, fixture, per_tile in FIXTURES:
            path = root / fixture
            before = digest(path.read_bytes())
            check = json.loads(run(binary, "model", "check", fixture))
            m = json.loads(run(binary, "model", "show", fixture, "--view", "map", "--format", "json"))
            dep = json.loads(run(binary, "model", "show", fixture, "--view", "map", "--format", "json",
                                 "--profile", "dependency"))
            tables = json.loads(run(binary, "model", "show", fixture, "--view", "map", "--format", "tables",
                                    "--profile", "dependency"))
            expected = json_cells(m)
            readings = {"tables": (table_cells(tables), "rows")}
            texts = {}
            for charset, width in [("ascii", 1000), ("unicode", 1000), ("ascii", NARROW), ("ascii", LIST_WIDTH)]:
                text = run(binary, "model", "show", fixture, "--view", "map", "--charset", charset,
                           "--width", str(width))
                texts[(charset, width)] = text
                cells, layout = text_cells(text, charset)
                readings[f"{charset} at {width if width < 1000 else 'full'} width"] = (cells, layout)
            (layer / "maps" / f"{name}.txt").write_bytes(texts[("ascii", 1000)].encode())
            dep_text = run(binary, "model", "show", fixture, "--view", "map", "--profile", "dependency",
                           "--width", "1000")
            (layer / "maps" / f"{name}.dependency.txt").write_bytes(dep_text.encode())
            profile = dep["dependencies"]
            number = {node["id"]: str(i + 1) for i, node in enumerate(dep["nodes"])}
            display = {r["id"]: r["display_id"] for r in dep["relations"]}
            inputs = [i["id"] for i in profile["inputs"]]
            dep_expected = {(inputs.index(r["input"]), number.get(r["consumer"]) or display[r["consumer"]])
                            for r in profile["reads"]}
            dep_readings = {}
            for width in (1000, NARROW):
                text = dep_text if width == 1000 else run(
                    binary, "model", "show", fixture, "--view", "map", "--profile", "dependency", "--width", str(width))
                dep_readings[str(width)] = dependency_cells(text) == dep_expected

            figures = []
            for suffix, extra in figures_of(binary, fixture, per_tile, len(m["nodes"])):
                spec = scratch / f"{name}{suffix}.figure.json"
                run(binary, "plot", "model-map", fixture, *extra, "--output", str(spec))
                figure = json.loads(spec.read_text())
                stem = f"{name}{suffix}"
                svg_path = layer / "assets" / asset_name(stem, "svg", "full")
                png_path = layer / "assets" / asset_name(stem, "png", "full")
                renders = {}
                for fmt, out in (("svg", svg_path), ("png", png_path)):
                    record, width, height = render(binary, spec, fmt, out, figure)
                    first = out.read_bytes()
                    again = scratch / f"again.{fmt}"
                    run(binary, "plot", "render", str(spec), "--format", fmt, "--output", str(again),
                        "--width", str(width), "--height", str(height), "--dpi", DPI)
                    renders[fmt] = {
                        "bytes": len(first),
                        "digest": digest(first),
                        "identical_on_rerun": first == again.read_bytes(),
                        "record_digest_matches": record["byte_digest"] == digest(first),
                        "size": [width, height],
                    }
                if stem not in GALLERY:
                    png_path.unlink()
                    renders["png"]["committed"] = False
                svg = svg_path.read_text()
                metadata = json.loads(svg.split("<![CDATA[", 1)[1].split("]]></metadata>", 1)[0])
                figures.append({
                    "name": stem,
                    "figure_digest": digest(json.dumps(figure, sort_keys=True).encode()),
                    "columns": len(figure["x"]["levels"]),
                    "rows": len(figure["y"]["levels"]),
                    "notes": len(figure["notes"]),
                    "figure_cells": figure_cells(figure),
                    "svg_cells": svg_cells(svg, figure),
                    "metadata_semantic_hash": metadata["provenance"].get("model_semantic_hash"),
                    "renders": renders,
                })
            figure_union, svg_union = {}, {}
            for f in figures:
                figure_union.update(f.pop("figure_cells"))
                svg_union.update(f.pop("svg_cells"))
            readings["figure table"] = (figure_union, f"{len(figures)} figure(s)")
            readings["SVG"] = (svg_union, f"{len(figures)} figure(s)")
            # The v1alpha1 documents, migrated on reading: every figure drawn from each must hold the
            # v1alpha2 map's cells. A fixture whose model postdates v1alpha2 has none.
            old = V1ALPHA1.get(name)
            documents = [old[key] for key in ("map", "dependency", "tables") if key in old] if old else []
            migrated = {}
            for document in documents:
                union = {}
                for suffix, extra in figures_of(binary, fixture, per_tile, len(m["nodes"])):
                    spec = scratch / f"{name}{suffix}.v1alpha1.figure.json"
                    run(binary, "plot", "model-map", str(V1ALPHA1_DIR / document), *extra, "--output", str(spec))
                    union.update(figure_cells(json.loads(spec.read_text())))
                migrated[document] = union
            if documents:
                first = migrated[documents[0]]
                same = all(cells == first for cells in migrated.values())
                readings["v1alpha1 documents, migrated"] = (first if same else {}, f"{len(documents)} documents")

            agree = {k: v[0] == expected for k, v in readings.items()}
            entry = {
                "name": name,
                "fixture": fixture,
                "component_kind": m["component_kind"],
                "nodes": len(m["nodes"]),
                "relations": len(m["relations"]),
                "cells": len(expected),
                "readings": {k: {"agrees": agree[k], "layout": v[1]} for k, v in readings.items()},
                "dependency": {
                    "inputs": len(profile["inputs"]),
                    "consumers": len(profile["consumers"]),
                    "reads": len(profile["reads"]),
                    "text_agrees": dep_readings,
                },
                "dose_modifiers": sum(n["role"] == "dose_modifier" for n in m["nodes"]),
                "modify_relations": sum(r["kind"] == "modify" for r in m["relations"]),
                "annotations": sorted({a["code"] for x in m["nodes"] + m["relations"] for a in x.get("annotations", [])}),
                "omissions": [o["code"] for o in m["omissions"]],
                "package_unchanged": digest(path.read_bytes()) == before,
                "map_names_package_hash": m["semantic_hash"] == check["semantic_hash"],
                "figures": figures,
            }
            entries.append(entry)
            where = f"{name}"
            for k, ok in agree.items():
                if not ok:
                    failures.append(f"{where}: the {k} reading is not the JSON's cells")
            for width, ok in dep_readings.items():
                if not ok:
                    failures.append(f"{where}: the dependency matrix at width {width} is not the JSON's reads")
            if not entry["package_unchanged"] or not entry["map_names_package_hash"]:
                failures.append(f"{where}: the package changed or the map names another hash")
            for f in figures:
                if f["metadata_semantic_hash"] != m["semantic_hash"]:
                    failures.append(f"{where}: the SVG metadata names another model")
                for fmt, r in f["renders"].items():
                    if not (r["identical_on_rerun"] and r["record_digest_matches"]):
                        failures.append(f"{where} {f['name']} {fmt}: not the same bytes twice, or the record's digest is not the file's")
    report = {
        "schema": "mantra.model-map-evidence/v1alpha1",
        "narrow_width": NARROW,
        "list_width": LIST_WIDTH,
        "fixtures": entries,
        "component_kinds": sorted({e["component_kind"] for e in entries}),
    }
    if len(report["component_kinds"]) != 7:
        failures.append(f"the fixtures reach {len(report['component_kinds'])} of the 7 component kinds")
    evidence_provenance.stamp(report, root)
    report_path(layer / "reports", "model_map", "full").write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    if failures:
        raise SystemExit("model map evidence: " + "; ".join(failures))
    readings = sum(len(e["readings"]) for e in entries)
    print(f"model map evidence: {len(entries)} fixtures, {readings} readings, all the JSON's cells")


if __name__ == "__main__":
    main()
