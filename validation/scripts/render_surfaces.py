"""Renders validation/surfaces/README.md's tables from reports/surfaces.json.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_surfaces.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Surfaces in a 3-D scene (issue #361)"


def count(items, key):
    return sum(1 for i in items if i.get(key))


def all_checked(report):
    real = report["real"]
    framed = [f for scene in report["frames"] + [real["objective_frames"]] for f in scene["frames"]]
    return report["figures"] + [real["objective"], real["decision"]] + framed


def summary_block(report):
    figs = report["figures"]
    checked = all_checked(report)
    vis = [f["visibility"] for f in checked]
    rows = [
        ["Analytical fixtures (refusals included)", str(len(report["fixtures"]))],
        ["Scenes built from them", str(len(figs))],
        ["Valid, and the same after `mantra plot migrate`", f"{sum(f['valid'] and f['round_trips'] for f in figs)} / {len(figs)}"],
        ["The same figure from the samples in another order", f"{count(figs, 'row_order_invariant')} / {len(figs)}"],
        ["Vertices on one projection of the data (largest residual, CSS pixels)",
         f"{sum(f.get('projection_vertices', 0) for f in checked):,} vertices, {max(f.get('projection_residual_px', 0) for f in checked):.4f}"],
        ["Lattice points where the triangle painted last is the nearest",
         f"{sum(v['points'] - v['wrong'] for v in vis):,} of {sum(v['points'] for v in vis):,} ({sum(v['overlapping'] for v in vis):,} with surfaces overlapping)"],
        ["Triangle fills against the palette at their mean value (largest channel difference)",
         f"{sum(f['triangles'] for f in checked):,} triangles, {max(f['fill_max_channel_difference'] for f in checked)}"],
        ["PNG pixels inside the top triangle (largest channel difference)",
         f"{sum(f['png']['samples'] for f in checked):,} samples, {max(f['png']['max_channel_difference'] for f in checked)}"],
        ["Undersides seen, recorded as the oracle sees them",
         f"{sum(f['undersides']['recorded'] for f in checked):,} triangles; {sum(f['undersides']['oracle'] == f['undersides']['recorded'] for f in checked)} / {len(checked)} scenes agree"],
        ["Frames drawn alone that are the frame `plot frames` writes in the sequence",
         f"{sum(f['same_as_in_the_sequence'] for s in report['frames'] + [report['real']['objective_frames']] for f in s['frames'])} / {sum(len(s['frames']) for s in report['frames'] + [report['real']['objective_frames']])}"],
        ["HTML pages: poster the SVG, payload the oracle's cells, every row, every control named, nothing fetched",
         f"{sum(not p['problems'] and p['identical_on_rerun'] for p in report['pages'])} / {len(report['pages'])}"],
        ["Hole cells recorded as the oracle finds them", f"{sum(f['holes']['expected_hole_cells'] == f['holes']['recorded_hole_cells'] for f in checked)} / {len(checked)}"],
        ["Renders the same bytes twice (SVG and PNG)",
         f"{sum(r['identical_on_rerun'] for f in figs for r in f['renders'].values())} / {2 * len(figs)}"],
        ["Refusals named", f"{count(report['refusals'], 'refused_by_name')} / {len(report['refusals'])}"],
        ["MANTRA revision", describe(report)],
    ]
    return table(["", ""], ["---", "---"], rows)


def fixtures_block(report):
    rows = [[f"`{f['name']}`", f["description"], str(f["samples"]), ", ".join(f"`{v}`" for v in f["views"])]
            for f in report["fixtures"]]
    return table(["Fixture", "What it states", "Samples", "Scenes"], ["---", "---", "---:", "---"], rows)


def figures_block(report):
    rows = []
    for f in all_checked(report):
        r, c, v = f["record"], f["clipping"], f["visibility"]
        rows.append([
            f"`{f['id']}`", f["projection"], f"{r['grid'][0]} x {r['grid'][1]}", str(r["cells"]),
            f"{r['hole_cells']} / {f['holes']['expected_hole_cells']}",
            f"{f['undersides']['recorded']} / {f['undersides']['oracle']}",
            f"{c['recorded']['cut']}, {c['recorded']['outside']} / {c['oracle']['cut']}, {c['oracle']['outside']}",
            str(r["triangles_drawn"]), f"{f.get('projection_residual_px', 0):.4f}",
            f"{v['points'] - v['wrong']} / {v['points']} ({v['overlapping']})",
            str(f["fill_max_channel_difference"]), f"{f['png']['samples']} (max {f['png']['max_channel_difference']})",
        ])
    return table(["Scene", "Projection", "Grid", "Cells", "Holes (drawn / oracle)", "Undersides (drawn / oracle)",
                  "Cut, dropped (drawn / oracle)",
                  "Triangles", "Projection residual (px)", "Nearest painted last (overlapping)", "Fill difference",
                  "PNG samples"],
                 ["---", "---", "---", "---:", "---", "---", "---", "---:", "---:", "---", "---:", "---"], rows)


def real_block(report):
    real = report["real"]
    o, d, t = real["objective"], real["decision"], real["top_down"]
    rows = [
        ["The frozen exploration against a run of its request now",
         f"{real['frozen_bundle']['points']} points, largest relative difference {real['frozen_bundle']['largest_relative_difference_from_a_run_now']:.1e}"],
        ["The exploration's surface",
         f"`{o['quantity']}` over a {o['record']['grid'][0]} x {o['record']['grid'][1]} grid; heights are the point table's values: {'yes' if o['values_are_the_point_table'] else 'NO'}; sources {', '.join(f'`{s}`' for s in o['sources'])}"],
        ["The same figure from above (`--view top-down`)",
         f"a bilinear field: {'yes' if t['field'] else 'NO'}; no scene record: {'yes' if t['no_scene_record'] else 'NO'}"],
        ["The exploration repeated over a frame coordinate",
         f"`{real['objective_frames']['coordinate']}` at {len(real['objective_frames']['values'])} values ({real['objective_frames']['points']} points, `{real['objective_frames']['design']}`); the frame at the anchor is the unframed exploration bit for bit: {'yes' if real['objective_frames']['anchor_frame_is_the_unframed_exploration'] else 'NO'}; the frozen bundle against a run now, largest relative difference {real['objective_frames']['largest_relative_difference_from_a_run_now']:.1e}"],
        ["The decision report's declared grid",
         f"{', '.join(f'`{a}` ({n})' for a, n in d['grid'])}, `{d['order']}`; {d['candidates']} candidates, {d['mismatches']} not at their coordinates or criterion"],
    ]
    return table(["Artifact", "What the run holds"], ["---", "---"], rows)


def frames_block(report):
    rows = []
    for scene in report["frames"] + [report["real"]["objective_frames"]]:
        for f in scene["frames"]:
            rows.append([f"`{scene['id']}`", f"`{f['frame']}`", "poster" if f["frame"] == scene["poster"] else "",
                         str(f["record"]["triangles_drawn"]), str(f["record"]["hole_cells"]),
                         f"{f['visibility']['points'] - f['visibility']['wrong']} / {f['visibility']['points']}",
                         str(f["fill_max_channel_difference"]),
                         "yes" if f["ticker_on_figure"] else "NO", "yes" if f["same_as_in_the_sequence"] else "NO"])
    return table(["Scene", "Frame", "", "Triangles", "Hole cells", "Nearest painted last", "Fill difference",
                  "Ticker on the figure", "Same as in the sequence"],
                 ["---", "---", "---", "---:", "---:", "---", "---:", "---", "---"], rows)


def pages_block(report):
    rows = [[f"`{p['id']}`", str(p["frames"]), f"{p['bytes']:,}", str(p["cells"]),
             f"{p['box_coordinate_difference']:.1e}", str(p["colour_max_channel_difference"]),
             f"{p['table_rows']} / {p['csv_rows']}", str(p["controls"]), str(p["outside_references"]),
             "yes" if p["poster_is_the_svg"] else "NO", "yes" if p["rescale_warning"] else "",
             "yes" if p["identical_on_rerun"] else "NO"] for p in report["pages"]]
    return table(["Page", "Frames", "Bytes", "Cells", "Box coordinates against the oracle", "Colour difference",
                  "Rows (table / CSV)", "Controls, all named", "Outside references", "Poster is the SVG",
                  "Per-frame warning", "Same bytes twice"],
                 ["---", "---:", "---:", "---:", "---:", "---:", "---", "---:", "---:", "---", "---", "---"], rows)


def browser_block(layer):
    path = layer / "reports" / "browser.json"
    if not path.exists():
        return "Not run at this revision: `just on-demand surface-browser`.\n"
    b = json.loads(path.read_text())
    rows = []
    for p in b["pages"]:
        views = [p["declared"]] + p["turned"]
        rows.append([
            f"`{p['id']}`", str(p["frames"]), str(len(views)),
            f"{max(v['plane_difference'] for v in views):.1e}",
            f"{sum(v['lattice']['points'] - v['lattice']['wrong'] for v in views)} / {sum(v['lattice']['points'] for v in views)}",
            str(sum(v["sides_wrong"] for v in views)),
            "yes" if p["declared"]["same_order_and_fills_as_the_svg"] else "NO",
            f"{sum(v['pixels']['samples'] for v in views)} (max {max(v['pixels']['max_channel_difference'] for v in views)})",
            f"{sum(1 for k, v in p['behaviour'].items() if v is True)} / {sum(1 for k, v in p['behaviour'].items() if isinstance(v, bool))}",
            glyphs_cell(p, views),
        ])
    head = (f"Chromium {b['chromium']} through Playwright {b['playwright']}; "
            f"{describe(b)}.\n\n")
    return head + table(["Page", "Frames", "Cameras", "Plane against the oracle", "Nearest painted last",
                         "Wrong side's colour", "Declared camera is the SVG's order", "Canvas pixels",
                         "Behaviour checks", "Lifted glyphs"],
                        ["---", "---:", "---:", "---:", "---", "---:", "---", "---", "---", "---"], rows)


def glyphs_cell(page, views):
    """Pieces painted against the payload, their largest distance from the oracle's projection over
    every camera, and (where the poster cuts the same pieces) parts placed between the poster's triangles."""
    if "glyphs" not in page:
        return ""
    first = page["glyphs"]
    held = [first] + [v["glyphs"] for v in views if "glyphs" in v]
    cell = (f"{first['pieces']} / {first['payload_pieces']} pieces, "
            f"{max(h['page_difference'] for h in held):.0e} px")
    if "placed_as_the_poster" in first:
        cell += f"; {first['placed_as_the_poster'] - first['placed_otherwise']} / {first['placed_as_the_poster']} parts as the poster"
    return cell


def refusals_block(report):
    rows = [[f"`{r['id']}`", f"`{r['expected']}`", r["refusal"]] for r in report["refusals"]]
    return table(["Request", "Must name", "Refusal"], ["---", "---", "---"], rows)


def gallery_block(report):
    lines = []
    for name in report["gallery"]:
        lines += [f"**`{name}`**", "", f"![{name}](assets/{name.replace('.', '_')}.png)", ""]
    return "\n".join(lines).rstrip() + "\n"


def lifts_block(lifts):
    """Glyphs lifted onto a surface (`reports/lifts.json`, `surfaces_lift_evidence.py`)."""
    def classes(c):
        return ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in sorted(c.items(), key=lambda kv: str(kv[0])))
    rows = []
    for sc in lifts["scenes"]:
        if "frames" in sc:
            for fid, f in sc["frames"].items():
                rows.append([f"`{sc['id']}` frame `{fid}`", str(f["arrows"]), classes(f["classes"]) or "none drawn",
                             f"{f['line_distance_px']:.3f}", "", str(f["class_disagreements"])])
            continue
        tangency = f"{sc['tangency']:.1e}" if "tangency" in sc else ""
        rows.append([f"`{sc['id']}`" + (f" (bias {sc['bias_px']:g} px)" if sc.get("bias_px") else ""),
                     f"{sc['arrows']}" + (f" + {sc['marks']} marks" if sc["marks"] else ""),
                     classes(sc["classes"]), f"{sc['line_distance_px']:.3f}", tangency, str(sc["class_disagreements"])])
    out = table(["Scene", "Glyphs", "What the page shows", "Off the tangent's line (px)", "Tangency (closed form)",
                 "Disagreements with rays"], ["---", "---:", "---", "---:", "---:", "---:"], rows)
    page = next(sc["page"] for sc in lifts["scenes"] if "page" in sc)
    real = lifts["real"]
    real_rows = []
    for key, label in (("real_grid", "`lift.real_grid` (bias 8 px)"), ("real_grid_plain", "`lift.real_grid_plain`"),
                       ("failed_gradient", "`lift.real_grid_failed` (bias 8 px)")):
        r = real[key]
        join = "yes" if r.get("exact_join_and_derivative", True) else "no"
        rich = f"{r['richardson_relative']:.1e} over {r['richardson_rows']} rows" if "richardson_relative" in r else ""
        real_rows.append([label, f"{r['arrows']}" + (f" + {r['marks']} mark" if r.get("marks") else ""),
                          classes(r["classes"]), join, rich, str(r["class_disagreements"])])
    out += "\n\n" + table(["Real exploration", "Glyphs", "What the page shows",
                          "Height and change are the point's own, exactly", "Richardson along the arrow (relative)",
                          "Disagreements with rays"], ["---", "---:", "---", "---", "---:", "---:"], real_rows)
    out += (f"\n\nThe page of `lift.frames`: frames carry {', '.join(f'{n} glyphs (`{k}`)' for k, n in page['frames'].items())}; "
            f"every piece within {page['box_distance']:.1e} box units of the oracle's segment at the viewer's own scale; "
            f"the same bytes on a rerun: {'yes' if page['identical_on_rerun'] else 'no'}.\n\n")
    for name in lifts["gallery"]:
        out += f"**`{name}`**\n\n![{name}](assets/{name.replace('.', '_')}.png)\n\n"
    return out.rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "surfaces"
    report = json.loads((layer / "reports" / "surfaces.json").read_text())
    blocks = {"summary": summary_block(report), "fixtures": fixtures_block(report), "figures": figures_block(report),
              "real": real_block(report), "frames": frames_block(report), "pages": pages_block(report),
              "browser": browser_block(layer),
              "refusals": refusals_block(report), "gallery": gallery_block(report),
              "lifts": lifts_block(json.loads((layer / "reports" / "lifts.json").read_text()))}
    if args.check:
        check_readme_blocks(layer, "full", blocks, TITLE, "surfaces-evidence", "render_surfaces.py")
    else:
        splice_readme_blocks(layer, "full", blocks, TITLE, "surfaces-evidence")


if __name__ == "__main__":
    main()
