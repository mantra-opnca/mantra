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


def catalog_block(report):
    rows = []
    for c in report["catalog"]:
        rows.append([
            f"`{c['name']}`",
            c["title"],
            ", ".join(f"`{g}`" for g in dict.fromkeys(c["layers"])),
            ", ".join(f"`{s}`" for s in c["stats"] if s != "identity") or "—",
            ", ".join(f"`{p}`" for p in c["positions"]) or "—",
            c["fill"] or "—",
            "yes" if c["valid"] else "no",
            f"{c['identical']}/{c['renders']}",
        ])
    return table(
        ["Figure", "Title", "Geometries", "Recorded statistics", "Position", "Fill scale", "Valid", "Identical renders"],
        ["---", "---", "---", "---", "---", "---", "---", "---:"],
        rows,
    )


def catalog_gallery_block(report):
    cells = [f"![{c['title']}](assets/catalog_{c['name']}.png)" for c in report["catalog"]]
    lines = []
    for i in range(0, len(cells), 2):
        pair = cells[i:i + 2]
        lines.append("| " + " | ".join(pair) + (" |" if len(pair) == 2 else " |  |"))
        if i == 0:
            lines.insert(0, "|  |  |")
            lines.insert(1, "|---|---|")
    return "\n".join(lines) + "\n"


def theme_variants_block(report):
    lines = ["| Variant | Theme | Patches, in order | What changes | Forest notes printed / kept | Theme digest |",
             "|---|---|---|---|---|---|"]
    for v in report["theme_variants"]:
        patches = ", ".join(f"[`{p}`](fixtures/themes/{p}.json)" for p in v["patches"]) or "—"
        forest = next(r for r in v["renders"] if r["figure"] == "forest_relative")
        printed = "a count line" if forest["counted_notes"] else forest["printed_notes"]
        lines.append(f"| {v['name']} | `{v['base']}` | {patches} | {v['description']} | "
                     f"{printed} / {forest['notes_in_metadata']} | `{forest['theme_digest'][7:19]}` |")
    lines.append("")
    for v in report["theme_variants"]:
        lines.append(f"**{v['name']}**")
        lines.append("")
        cells = [f"![{r['title']} ({v['name']})](assets/theme_{v['name']}_{r['figure']}.png)" for r in v["renders"]]
        lines.append("|  |  |")
        lines.append("|---|---|")
        for i in range(0, len(cells), 2):
            pair = cells[i:i + 2]
            lines.append("| " + " | ".join(pair) + (" |" if len(pair) == 2 else " |  |"))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def accessibility_block(report):
    rows = []
    for a in report["accessibility"]:
        rows.append([
            a["theme"],
            f"`{a['background']}`",
            f"{a['text']:.2f}:1",
            f"{a['muted']:.2f}:1",
            f"{a['axis']:.2f}:1",
            f"{a['palette_minimum']:.2f}:1 (`{a['palette_minimum_colour']}`)",
            "—" if a["cvd_minimum_delta_e"] is None else f"{a['cvd_minimum_delta_e']:.1f}",
            a["cvd_closest_pair"],
        ])
    return table(
        ["Theme", "Background", "Text", "Notes", "Axis", "Least palette contrast", "Least ΔE (any vision)", "Closest pair"],
        ["---", "---", "---:", "---:", "---:", "---", "---:", "---"],
        rows,
    )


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


def labels_block(report):
    rows = []
    for e in report["display_labels"]:
        shown = ", ".join(f"`{x['exact']}` → {x['shown']}" for x in e["substitutions"][:4])
        more = len(e["substitutions"]) - 4
        if more > 0:
            shown += f" (and {more} more)"
        held = (e["shown_drawn"] and not e["exact_drawn"] and e["figure_digest_unchanged"]
                and e["metadata_lists_them"] and e["metadata_provenance_exact"])
        rows.append([f"`{e['figure']}`", f"`{e['patch']}`", str(len(e["substitutions"])), shown,
                     "yes" if held else "no"])
    text = table(
        ["Figure", "Theme patch", "Ids written otherwise", "For example", "Drawn as shown, kept exact in the figure and metadata"],
        ["---", "---", "---:", "---", "---"],
        rows,
    )
    figures = sorted({e["figure"] for e in report["display_labels"]})
    images = " ".join(f"![{f} with display labels](assets/labels_{f}.png)" for f in figures)
    return text + "\n\n" + images + "\n"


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
        "catalog": catalog_block(report),
        "catalog_gallery": catalog_gallery_block(report),
        "accessibility": accessibility_block(report),
        "theme_variants": theme_variants_block(report),
        "labels": labels_block(report),
        "plotters": plotters_block(root),
    }
    if args.check:
        check_readme_blocks(layer, "full", blocks, TITLE, "plotting-evidence", "render_plotting.py")
    else:
        splice_readme_blocks(layer, "full", blocks, TITLE, "plotting-evidence")


if __name__ == "__main__":
    main()
