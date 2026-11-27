"""Asserts what validation/contours/README.md states against reports/contours.json.

    python3 validation/scripts/verify_contours.py [ROOT]
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "contours"
    report = json.loads((layer / "reports" / "contours.json").read_text())
    figs = report["figures"]
    problems = []

    def check(ok, what):
        if not ok:
            problems.append(what)

    views = {f["view"] for f in figs}
    check(views == {"contours", "filled_contours", "tiles_contours", "gradient_contours"},
          f"every contour view is exercised: {sorted(views)}")
    for f in figs:
        fid = f["id"]
        check(f["valid"] and f["round_trips"], f"{fid}: valid and round-trips through migrate")
        check(f["row_order_invariant"], f"{fid}: the same figure from another row order")
        check(all(r["identical_on_rerun"] for r in f["renders"].values()), f"{fid}: renders the same bytes twice")
        for r in f.get("lines", []):
            check(r["components"] == r["oracle_components"] and r["closed"] == r["oracle_closed"],
                  f"{fid} level {r['level']}: components equal the oracle's")
            check(r["unmatched_points"] == 0 and r["missed_crossings"] == 0,
                  f"{fid} level {r['level']}: every point an oracle crossing and every crossing drawn")
        if "line_error" in f:
            check(f["line_error"] <= 1e-12, f"{fid}: isolines on their analytical lines")
        if "bands" in f:
            check(f["band_area_error"] <= 1e-12, f"{fid}: band areas within 1e-12 of the grid's")
            check(f["area_sum_error"] <= 1e-12, f"{fid}: the bands cover the grid less its masked cells")
            check(f["pieces"]["simple"] == f["pieces"]["count"] == f["pieces"]["counterclockwise"],
                  f"{fid}: every piece simple and counterclockwise")
            check(f["svg_fill_order_matches"], f"{fid}: SVG fills in band order and the palette's colours")
            for e in f.get("disc_area_relative_error", []):
                check(e <= 0.03, f"{fid}: discs within 3% of pi c")
        if "field" in f:
            check(f["field"]["stops_checked"] > 0 and f["field"]["max_channel_difference"] <= 1,
                  f"{fid}: gradient stops in the oracle's colour")
        if "png" in f:
            check(f["png"]["samples"] >= 20, f"{fid}: PNG sampled")
        if "same_statistic_as" in f:
            check(f["same_statistic_as"]["equal"], f"{fid}: the reversed axes give the same statistic")
    # Issue #360: every level labelled on its colour bar; a declared equal aspect held.
    for f in figs:
        bar = f["colour_bar_labels"]
        check(bar["labelled"] == bar["levels"], f"{f['id']}: every level labelled on the colour bar")
        a = f["aspect"]
        if a["declared"] and "grid_unit_ratio" in a:
            check(abs(a["grid_unit_ratio"] - 1.0) <= 0.005, f"{f['id']}: a unit of x as long as a unit of y")
        if a["declared"] and "ring_width_to_height" in a:
            lo, hi = a["ring_width_to_height"]
            check(abs(lo - 1.0) <= 0.01 and abs(hi - 1.0) <= 0.01, f"{f['id']}: rings as wide as tall")
    declared = {f["id"] for f in figs if f["aspect"]["declared"]}
    check(declared == {"circle.filled", "circle.contours", "circle.gradient", "nested.filled"},
          f"the radial fixtures declare an equal aspect: {sorted(declared)}")
    saddle_filled = next(f for f in figs if f["id"] == "saddle.filled")
    check(saddle_filled["colour_bar_labels"]["leaders"] == 2,
          "the saddle's two close levels moved apart, each joined to its tick")
    names = {f["fixture"] for f in figs}
    for wanted in ["plane", "circle", "reversed", "saddle", "nonuniform", "exact", "degenerate", "disconnected",
                   "nested", "transformed", "masked", "boundary", "diverging", "extended"]:
        check(wanted in names, f"the {wanted} fixture is drawn")
    # Holes kept: the nested fixture's bands carry holes, the disconnected one's several components.
    nested = next(f for f in figs if f["id"] == "nested.filled")
    check(sum(b["holes"] for b in nested["bands"]) >= 3, "nested rings keep their holes")
    saddle = next(f for f in figs if f["id"] == "saddle.contours")
    check([r["components"] for r in saddle["lines"]] == [2, 2], "the saddle's both decider outcomes")
    masked = next(f for f in figs if f["id"] == "masked.filled")
    check(masked["masked_cells"] == 12, "the masked cells counted")
    clipped = next(f for f in figs if f["id"] == "boundary.clipped")
    check([b["drawn"] for b in clipped["bands"]][0] is False and clipped["bands"][-1]["drawn"] is False,
          "bands beyond the limits are not drawn under clip")
    extended = next(f for f in figs if f["id"] == "extended.filled")
    check(extended["extension_marks"] == 2, "extension marks under extend with values beyond the limits")
    check(all(r["refused_by_name"] for r in report["refusals"]) and len(report["refusals"]) == 4,
          "four requests refused by name")
    for name in report["gallery"]:
        check((layer / "assets" / f"{name.replace('.', '_')}.png").exists(), f"gallery image {name}")
    if problems:
        raise SystemExit("validation/contours/README.md does not hold:\n  " + "\n  ".join(problems))
    print(f"validation/contours/README.md holds: {len(figs)} figures, {len(report['refusals'])} refusals")


if __name__ == "__main__":
    main()
