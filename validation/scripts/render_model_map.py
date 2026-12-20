"""Renders validation/model_map/README.md's tables from reports/model_map.json.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_model_map.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Model map renderers and profiles (issue #334)"
GALLERY = ["oral_one_compartment", "enterohepatic", "tmdd", "platelet_tile_1", "receptor_network"]


def yes(value):
    return "yes" if value else "no"


def summary_block(report):
    fixtures = report["fixtures"]
    readings = [r for f in fixtures for r in f["readings"].values()]
    renders = [r for f in fixtures for fig in f["figures"] for r in fig["renders"].values()]
    dependency = [ok for f in fixtures for ok in f["dependency"]["text_agrees"].values()]
    rows = [
        ["Committed fixtures mapped", str(len(fixtures))],
        ["Component kinds reached", f"{len(report['component_kinds'])} of 7"],
        ["Readings of the cells (JSON tables, ASCII, Unicode, narrow, list, figure, SVG, migrated v1alpha1)",
         f"{sum(r['agrees'] for r in readings)} / {len(readings)} equal to the JSON's"],
        ["Dependency matrices read back from the text (full and narrow width)",
         f"{sum(dependency)} / {len(dependency)} equal to the JSON's reads"],
        ["Renders the same bytes twice (SVG and PNG)",
         f"{sum(r['identical_on_rerun'] for r in renders)} / {len(renders)}"],
        ["Package unchanged, map names its semantic hash",
         f"{sum(f['package_unchanged'] and f['map_names_package_hash'] for f in fixtures)} / {len(fixtures)}"],
        ["MANTRA revision", describe(report)],
    ]
    return table(["", ""], ["---", "---"], rows)


def readings_block(report):
    names = list(dict.fromkeys(n for f in report["fixtures"] for n in f["readings"]))
    rows = []
    for f in report["fixtures"]:
        rows.append([f"`{f['name']}`", str(f["cells"])] + [
            ("equal" if f["readings"][n]["agrees"] else "DIFFERS") + f" ({f['readings'][n]['layout']})"
            if n in f["readings"] else "none (the model postdates v1alpha2)"
            for n in names
        ])
    return table(["Fixture", "Cells"] + names, ["---", "---:"] + ["---"] * len(names), rows)


def fixtures_block(report):
    rows = []
    for f in report["fixtures"]:
        d = f["dependency"]
        rows.append([
            f"`{f['name']}`",
            f"`{f['fixture']}`",
            f"`{f['component_kind']}`",
            str(f["nodes"]),
            str(f["relations"]),
            f"{f['dose_modifiers']} / {f['modify_relations']}",
            f"{d['inputs']} x {d['consumers']}, {d['reads']} reads",
            ", ".join(f"`{a}`" for a in f["annotations"]) or "none",
            ", ".join(f"`{o}`" for o in f["omissions"]),
        ])
    return table(
        ["Fixture", "Model", "Kind", "Nodes", "Relations", "Dose modifiers / modify relations", "Dependency matrix",
         "Annotations", "Not drawn"],
        ["---", "---", "---", "---:", "---:", "---:", "---", "---", "---"],
        rows,
    )


def figures_block(report):
    rows = []
    for f in report["fixtures"]:
        for fig in f["figures"]:
            svg, png = fig["renders"]["svg"], fig["renders"]["png"]
            rows.append([
                f"`{fig['name']}`",
                f"{fig['rows']} x {fig['columns']}",
                str(fig["notes"]),
                f"{svg['size'][0]} x {svg['size'][1]}",
                f"{svg['bytes']:,} / {png['bytes']:,}",
                f"{yes(svg['identical_on_rerun'])} / {yes(png['identical_on_rerun'])}",
                "yes" if png.get("committed", True) else "SVG only",
            ])
    return table(
        ["Figure", "Rows x columns", "Ledger notes", "Size (CSS px)", "SVG / PNG bytes", "Same bytes twice",
         "PNG committed"],
        ["---", "---:", "---:", "---", "---:", "---", "---"],
        rows,
    )


def gallery_block(report):
    lines = []
    for name in GALLERY:
        lines.append(f"**`{name}`**")
        lines.append("")
        lines.append(f"![model map {name}](assets/{name}.png)")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "model_map"
    report = json.loads((layer / "reports" / "model_map.json").read_text())
    blocks = {
        "summary": summary_block(report),
        "readings": readings_block(report),
        "fixtures": fixtures_block(report),
        "figures": figures_block(report),
        "gallery": gallery_block(report),
    }
    if args.check:
        check_readme_blocks(layer, "full", blocks, TITLE, "model-map-evidence", "render_model_map.py")
    else:
        splice_readme_blocks(layer, "full", blocks, TITLE, "model-map-evidence")


if __name__ == "__main__":
    main()
