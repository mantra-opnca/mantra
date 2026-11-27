"""Renders validation/contours/README.md's tables from reports/contours.json.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_contours.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Contour and filled-contour views (issue #351)"


def yes(value):
    return "yes" if value else "NO"


def count(items, key):
    return sum(1 for i in items if i.get(key))


def summary_block(report):
    figs = report["figures"]
    lines = [row for f in figs for row in f.get("lines", [])]
    bands = [f for f in figs if "bands" in f]
    fields = [f for f in figs if "field" in f]
    pngs = [f for f in figs if "png" in f]
    pieces = [f["pieces"] for f in bands]
    declared = [f for f in figs if f["aspect"]["declared"]]
    square_free = [f for f in figs if not f["aspect"]["declared"] and "grid_unit_ratio" in f["aspect"]]
    rows = [
        ["Analytical fixtures", str(len(report["fixtures"]))],
        ["Figures built (views of the fixtures)", str(len(figs))],
        ["Valid, and the same after `mantra plot migrate`",
         f"{sum(f['valid'] and f['round_trips'] for f in figs)} / {len(figs)}"],
        ["The same figure from the grid's rows in another order", f"{count(figs, 'row_order_invariant')} / {len(figs)}"],
        ["Isoline levels whose components and closed count equal the oracle's, every point a crossing",
         f"{sum(1 for r in lines if r['components'] == r['oracle_components'] and r['closed'] == r['oracle_closed'] and not r['unmatched_points'] and not r['missed_crossings'])} / {len(lines)}"],
        ["Band areas against the oracle's superlevel-set differences (largest error, share of the grid)",
         f"{max(f['band_area_error'] for f in bands):.1e} over {sum(len(f['bands']) for f in bands)} bands"],
        ["Serialized band pieces simple and counterclockwise",
         f"{sum(p['simple'] for p in pieces)} / {sum(p['count'] for p in pieces)}"],
        ["SVG band fills in the palette's colours and in band order", f"{count(bands, 'svg_fill_order_matches')} / {len(bands)}"],
        ["Field gradient stops checked against the oracle's bilinear colour (largest channel difference)",
         f"{sum(f['field']['stops_checked'] for f in fields):,} stops, {max(f['field']['max_channel_difference'] for f in fields)}"],
        ["PNG pixels sampled inside bands and fields (largest channel difference)",
         f"{sum(f['png']['samples'] for f in pngs):,} samples, {max(f['png']['max_channel_difference'] for f in pngs)}"],
        ["Levels labelled on their colour bar (labels moved apart and joined to their ticks)",
         f"{sum(f['colour_bar_labels']['labelled'] for f in figs)} / {sum(f['colour_bar_labels']['levels'] for f in figs)}"
         f" ({sum(1 for f in figs if f['colour_bar_labels']['leaders'])} figures with leaders)"],
        ["Equal aspect declared: a unit of x drawn as a unit of y (largest departure of the ratio from 1)",
         f"{len(declared)} figures, {max(abs(f['aspect']['grid_unit_ratio'] - 1) for f in declared if 'grid_unit_ratio' in f['aspect']):.1e}"],
        ["Equal aspect declared: each closed paraboloid ring's width to height",
         f"{min(r for f in declared for r in f['aspect'].get('ring_width_to_height', [])):.4f} to "
         f"{max(r for f in declared for r in f['aspect'].get('ring_width_to_height', [])):.4f}"],
        ["No aspect declared: a unit of x to a unit of y on the page (for contrast)",
         f"{min(f['aspect']['grid_unit_ratio'] for f in square_free):.2f} to {max(f['aspect']['grid_unit_ratio'] for f in square_free):.2f}"],
        ["Renders the same bytes twice (SVG and PNG)",
         f"{sum(r['identical_on_rerun'] for f in figs for r in f['renders'].values())} / {2 * len(figs)}"],
        ["Refusals named", f"{count(report['refusals'], 'refused_by_name')} / {len(report['refusals'])}"],
        ["MANTRA revision", describe(report)],
    ]
    return table(["", ""], ["---", "---"], rows)


def fixtures_block(report):
    rows = [[f"`{f['name']}`", f["description"], str(f["vertices"]), ", ".join(f"`{v}`" for v in f["views"])]
            for f in report["fixtures"]]
    return table(["Fixture", "What it states", "Vertices", "Views"], ["---", "---", "---:", "---"], rows)


def lines_block(report):
    rows = []
    for f in report["figures"]:
        for r in f.get("lines", []):
            rows.append([
                f"`{f['id']}`", f"{r['level']:g}",
                f"{r['components']} ({r['closed']} closed)",
                f"{r['oracle_components']} ({r['oracle_closed']} closed)",
                str(r["points"]), str(r["unmatched_points"] + r["missed_crossings"]),
                ", ".join(r.get("sides", [])) or "",
            ])
    return table(["Figure", "Level", "Components", "Oracle", "Points", "Points off the oracle's", "Open ends on"],
                 ["---", "---:", "---:", "---:", "---:", "---:", "---"], rows)


def bands_block(report):
    rows = []
    for f in report["figures"]:
        for b in f.get("bands", []):
            def edge(v):
                return "" if v is None else f"{v:g}"
            rows.append([
                f"`{f['id']}`", f"[{edge(b['lower'])}, {edge(b['upper'])})", b["range"], yes(b["drawn"]) if b["drawn"] else "no",
                str(b["pieces"]), str(b["components"]), str(b["holes"]), f"{b['area']:.6f}", f"{b['oracle_area']:.6f}",
            ])
    return table(["Figure", "Band", "Range", "Drawn", "Pieces", "Components", "Holes", "Area", "Oracle area"],
                 ["---", "---", "---", "---", "---:", "---:", "---:", "---:", "---:"], rows)


def renders_block(report):
    rows = []
    for f in report["figures"]:
        rows.append([
            f"`{f['id']}`", f"`{f['view']}`", f"{f['grid'][0]} x {f['grid'][1]}", str(f["masked_cells"]),
            f"{f['figure_bytes']:,}", f"{f['renders']['svg']['bytes']:,} / {f['renders']['png']['bytes']:,}",
            str(f["colour_bar_ticks"]), str(f["extension_marks"]),
            str(f["field"]["stops_checked"]) if "field" in f else "",
            f"{f['png']['samples']} (max {f['png']['max_channel_difference']})" if "png" in f else "",
        ])
    return table(["Figure", "View", "Grid", "Masked cells", "Figure bytes", "SVG / PNG bytes", "Bar ticks",
                  "Extension marks", "Gradient stops checked", "PNG samples"],
                 ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---"], rows)


def refusals_block(report):
    rows = [[f"`{r['id']}`", f"`{r['expected']}`", r["refusal"]] for r in report["refusals"]]
    return table(["Request", "Must name", "Refusal"], ["---", "---", "---"], rows)


def gallery_block(report):
    lines = []
    for name in report["gallery"]:
        lines.append(f"**`{name}`**")
        lines.append("")
        lines.append(f"![{name}](assets/{name.replace('.', '_')}.png)")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "contours"
    report = json.loads((layer / "reports" / "contours.json").read_text())
    blocks = {
        "summary": summary_block(report),
        "fixtures": fixtures_block(report),
        "lines": lines_block(report),
        "bands": bands_block(report),
        "renders": renders_block(report),
        "refusals": refusals_block(report),
        "gallery": gallery_block(report),
    }
    if args.check:
        check_readme_blocks(layer, "full", blocks, TITLE, "contours-evidence", "render_contours.py")
    else:
        splice_readme_blocks(layer, "full", blocks, TITLE, "contours-evidence")


if __name__ == "__main__":
    main()
