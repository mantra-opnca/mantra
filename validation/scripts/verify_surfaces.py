"""Asserts what validation/surfaces/README.md states against reports/surfaces.json.

    python3 validation/scripts/verify_surfaces.py [ROOT]
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    report = json.loads((Path(args.root) / "validation" / "surfaces" / "reports" / "surfaces.json").read_text())
    figs = {f["id"]: f for f in report["figures"]}
    real = report["real"]
    checked = list(figs.values()) + [real["objective"], real["decision"]]
    problems = []

    def check(ok, what):
        if not ok:
            problems.append(what)

    check({f["projection"] for f in checked} == {"orthographic", "perspective"}, "both projections are drawn")
    for f in checked:
        fid = f["id"]
        check(f["visibility"]["wrong"] == 0, f"{fid}: the triangle painted last is the nearest everywhere")
        check(f.get("projection_residual_px", 0.0) <= 0.01, f"{fid}: vertices on one projection within 0.01 px")
        check(f["fill_max_channel_difference"] <= 1, f"{fid}: fills are the palette's colour at the mean value")
        check(f["png"]["max_channel_difference"] <= 3, f"{fid}: PNG pixels are their triangle's colour")
        check(f["holes"]["expected_hole_cells"] == f["holes"]["recorded_hole_cells"], f"{fid}: holes as the oracle finds them")
        check(f["undersides"]["oracle"] == f["undersides"]["recorded"], f"{fid}: undersides as the oracle sees them")
        c = f["clipping"]
        check(c["oracle"]["cut"] == c["recorded"]["cut"] and c["oracle"]["outside"] == c["recorded"]["outside"],
              f"{fid}: cut and dropped triangles as the oracle classifies them")
    for f in figs.values():
        check(f["valid"] and f["round_trips"] and f["row_order_invariant"], f"{f['id']}: valid, round-trips, order-invariant")
        check(all(r["identical_on_rerun"] for r in f["renders"].values()), f"{f['id']}: renders the same bytes twice")
    check(sum(f["visibility"]["overlapping"] for f in checked) > 5000, "the cameras see surfaces overlap")
    check(all(f["visibility"]["overlapping"] > 0 for fid, f in figs.items() if fid.startswith("saddle.")),
          "every saddle camera sees a fold")
    check(figs["clipped.limits"]["record"]["triangles_clipped"] > 0 and figs["clipped.limits"]["record"]["triangles_outside"] > 0,
          "declared limits cut and drop triangles")
    check(figs["holes.orthographic"]["record"]["hole_cells"] == 12, "three interior holes make twelve hole cells")
    check(figs["ellipsoid.above"]["record"]["hole_cells"] > 0, "the cap's rim is holes")
    check(figs["ellipsoid.below"]["undersides"]["recorded"] > 0, "the cap from below shows its underside")
    check(figs["ellipsoid.below_two_sided"]["undersides"]["recorded"] == figs["ellipsoid.below"]["undersides"]["recorded"],
          "two-sided shading changes colours, never what is drawn")
    check(all(r["refused_by_name"] for r in report["refusals"]) and len(report["refusals"]) == 6, "six refusals named")
    check(real["frozen_bundle"]["largest_relative_difference_from_a_run_now"] <= 1e-9, "the frozen exploration is current")
    check(real["objective_frames"]["largest_relative_difference_from_a_run_now"] <= 1e-9,
          "the frozen framed exploration is current")
    check(real["objective"]["values_are_the_point_table"], "the exploration's heights are its point table")
    check(real["objective"]["quantity"] == "laplace_continuous_observed_nll", "the objective is named exactly")
    check(real["top_down"]["field"] and real["top_down"]["no_scene_record"], "the top-down view is a field")
    check(real["decision"]["mismatches"] == 0, "every decision candidate is its grid coordinates and criterion")
    if problems:
        raise SystemExit("surfaces README:\n  " + "\n  ".join(problems))
    print(f"surfaces README: {len(checked)} scenes, every stated fact holds")


if __name__ == "__main__":
    main()
