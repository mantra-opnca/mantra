"""Renders validation/plotting/README.md's tables from reports/plotting.json and, where it has
been run, reports/plotters_spike.json.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_plotting.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Plot specification and renderer (issue #87)"


def summary_block(report):
    figures = report["figures"]
    renders = [r for f in figures for r in f["renders"]]
    identical = sum(1 for r in renders if r["identical_on_rerun"])
    rows = [
        ["Figures built from committed artifacts", str(len(figures))],
        ["Valid against `mantra.plot-spec/v1alpha2`", f"{sum(1 for f in figures if f['valid'])} / {len(figures)}"],
        ["Renders (3 themes x SVG and PNG)", str(len(renders))],
        ["Byte-identical on a second render", f"{identical} / {len(renders)}"],
        ["Rendering record names the file's digest", f"{sum(1 for r in renders if r['record_digest_matches'])} / {len(renders)}"],
        ["MANTRA revision", describe(report)],
    ]
    return table(["", ""], ["---", "---"], rows)


def figures_block(report):
    rows = []
    for f in report["figures"]:
        renders = f["renders"]
        same = sum(1 for r in renders if r["identical_on_rerun"])
        sizes = {r["format"]: r["bytes"] for r in renders if r["theme"] == "light"}
        rows.append([
            f"`{f['name']}`",
            f"`{f['command']}`",
            str(f["layers"]),
            str(f["rows"]),
            str(len(f["notes"])),
            f"{same}/{len(renders)}",
            f"{sizes.get('svg', 0):,} / {sizes.get('png', 0):,}",
        ])
    return table(
        ["Figure", "Built with", "Layers", "Rows drawn", "Notes", "Identical renders", "SVG / PNG bytes (light)"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def gallery_block(report):
    lines = []
    for f in report["figures"]:
        lines.append(f"**{f['title']}** (`{f['name']}`)")
        lines.append("")
        lines.append(f"![{f['title']}](assets/{f['name']}.png)")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def migration_block(report):
    m = report["migration"]
    rows = [
        ["Source", f"`{m['source']}`"],
        ["Read as", f"`{m['source_schema_version']}`"],
        ["Written as", f"`{m['migrated_schema_version']}`"],
        ["Valid after migration", "yes" if m["valid"] else "no"],
        ["Layers", str(m["layers"])],
    ]
    return table(["", ""], ["---", "---"], rows)


def plotters_block(root):
    path = root / "validation" / "plotting" / "reports" / "plotters_spike.json"
    if not path.exists():
        return "The plotters comparison has not been run (`just plotting-plotters-spike`).\n"
    s = json.loads(path.read_text())
    yes = lambda v: "yes" if v else "no"  # noqa: E731
    rows = [
        ["SVG bytes identical across two runs", yes(s["svg_bytes_identical_across_runs"]), "yes"],
        ["PNG bytes identical across two runs (bundled font)", yes(s["png_bytes_identical_across_runs"]), "yes"],
        ["SVG `<title>` and `<desc>` (accessible name)", yes(s["svg_has_title"] and s["svg_has_desc"]), "yes"],
        ["SVG `<metadata>` (provenance)", yes(s["svg_has_metadata"]), "yes"],
        ["PNG records its DPI (`pHYs`)", yes(s["png_has_phys_chunk"]), "yes"],
        ["A 2x PNG scales the same layout", "no: redrawn at pixel sizes", "yes: the SVG rasterized at the DPI"],
    ]
    return table(
        [f"plotters {s['plotters_version']}", "plotters", "mantra-plot-render"],
        ["---", "---", "---"],
        rows,
    ) + f"\n\nRun at {describe(s)}.\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / "validation" / "plotting"
    report = json.loads((layer / "reports" / "plotting.json").read_text())
    blocks = {
        "summary": summary_block(report),
        "figures": figures_block(report),
        "gallery": gallery_block(report),
        "migration": migration_block(report),
        "plotters": plotters_block(root),
    }
    if args.check:
        check_readme_blocks(layer, "full", blocks, TITLE, "plotting-evidence", "render_plotting.py")
    else:
        splice_readme_blocks(layer, "full", blocks, TITLE, "plotting-evidence")


if __name__ == "__main__":
    main()
