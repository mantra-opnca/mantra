"""Asserts what validation/vectors/README.md states against reports/vectors.json.

    python3 validation/scripts/verify_vectors.py [ROOT]
"""

import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "vectors"
    report = json.loads((layer / "reports" / "vectors.json").read_text())
    figs = {f["id"]: f for f in report["figures"]}
    problems = []

    def check(ok, what):
        if not ok:
            problems.append(what)

    check({f["kind"] for f in figs.values()} >= {"supplied_vector", "displacement", "eigenaxis", "covector"},
          "the fixtures draw a supplied vector, a displacement, an eigenaxis and a covector")
    check({f["length"] for f in figs.values()} == {"signed_raw", "direction_only", "fixed_length"},
          "every length mode is drawn")
    check({f["anchor"] for f in figs.values()} == {"tail", "middle", "tip"}, "every anchor is drawn")
    for fid, f in figs.items():
        check(f["valid"] and f["round_trips"], f"{fid}: valid and round-trips through migrate")
        check(f["row_order_invariant"], f"{fid}: the same figure from another row order")
        check(f["selection_ignores_values"] and f["selection_ignores_a_mask"],
              f"{fid}: the selection reads ids alone")
        check(all(r["identical_on_rerun"] for r in f["renders"].values()), f"{fid}: renders the same bytes twice")
        check(f["largest_vertex_error"] <= 0.02, f"{fid}: every vertex within the scene's rounding of the oracle")
        check(f["png_max_channel_difference"] <= 2, f"{fid}: PNG shafts in their colour")
        check(f["stat"]["drawn"] == f["rows"], f"{fid}: the arrows table is the rows drawn")
    check(sum(f["vertices_checked"] for f in figs.values()) >= 400, "at least 400 vertices are checked")
    # Linear: nine equal arrows; reversed: the same lengths.
    check(len(set(figs["linear.signed"]["drawn_lengths"])) == 1, "linear: equal arrows")
    check(figs["reversed.signed"]["drawn_lengths"] == figs["linear.signed"]["drawn_lengths"],
          "reversed: the same lengths as the linear fixture")
    # Orthogonal: at a right angle to the radius, a unit of a as long as a unit of b, a zero at the centre.
    o = figs["orthogonal.signed"]
    check(o["largest_cosine_to_radius"] <= 1e-12, "orthogonal: every arrow at a right angle to its radius")
    check(abs(o["panel_unit_ratio"] - 1.0) <= 0.005, "orthogonal: a unit of a drawn as a unit of b")
    check(o["states"].get("exact_zero") == 1 and "exact_zero" in o["state_layers"],
          "orthogonal: the centre is an exact zero, drawn as a mark")
    # Unequal: lengths over more than two decades signed, one length when only direction is drawn.
    u = figs["unequal.signed"]["drawn_lengths"]
    check(max(u) / min(u) > 50.0, "unequal: signed lengths span a factor of more than 50")
    for fid in ("unequal.direction", "unequal.middle", "aspect.direction"):
        lengths = figs[fid]["drawn_lengths"]
        check(max(lengths) - min(lengths) <= 1e-9, f"{fid}: every arrow one length")
        check(figs[fid]["legend_says_length"], f"{fid}: the legend says the length is not a quantity")
    check(report["tangent_and_displacement_lengths_differ"],
          "a tangent and a displacement of the same numbers are drawn differently on a log axis")
    # Edges: five outcomes kept apart.
    check(figs["edges.signed"]["outcomes"] == {"drawn": 1, "clipped": 2, "outside_view": 1, "zero_pixels": 1},
          f"edges: the outcomes are {figs['edges.signed']['outcomes']}")
    check(len(figs["edges.signed"]["rendered_notes"]) == 3, "edges: each outcome but drawn is a rendered note")
    # Axes: no heads, and a negated eigenvector is the same line.
    check(figs["axes.middle"]["heads_drawn"] == 0, "axes: no head on an eigenaxis")
    check(figs["axes.middle"]["negated_axis_is_the_same_line"], "axes: a negated axis is the same line")
    # States: every state in the table, only valid rows arrows, the stride keeping its anchors.
    s = figs["states.all"]
    check(len(s["states"]) == 10 and s["states"]["valid"] == 3 and s["stat"]["drawn"] == 3,
          "states: ten states kept, three arrows")
    check(len(s["state_layers"]) == 9, "states: nine state layers")
    check(figs["states.stride"]["selected_ids"] == ["g00", "g02", "g10", "g12", "g20", "g22"],
          "states: the stride selects by grid index, valid or not")
    check(figs["states.ranked"]["stat"]["selected"] == 6, "states: the ranked selection keeps its budget of ids")
    # Raising.
    raising = {r["id"]: r for r in report["raising"]}
    check(all(abs(c) <= 1e-15 for c in raising["cross.restricted"]["components"]),
          "raising: restricted then raised is zero on the cross-term fixture")
    p = raising["cross.projected"]["components"]
    check(abs(p[0] + 1.0 / 3.0) <= 1e-15 and abs(p[1]) <= 1e-15, "raising: projected ambient is (-1/3, 0)")
    check(abs(raising["cross.projected"]["norm"] - math.sqrt(2.0 / 3.0)) <= 1e-15, "raising: its norm is sqrt(2/3)")
    check(raising["cross.descent"]["components"][0] > 0, "raising: descent is the negative")
    for r in raising.values():
        if "error_against_numpy" in r:
            check(r["error_against_numpy"] <= 1e-12, f"raising {r['id']}: equal to numpy's solve")
        else:
            check(r["refused_by_name"], f"raising {r['id']}: refused by name")
    check(max(raising["chart.y"]["chart_change"].values()) <= 1e-12, "raising: one tangent in both charts")
    for r in report["refusals"]:
        check(r["refused_by_name"], f"{r['id']}: refused by name")
    # Real artifacts.
    real = report["real"]
    check(real["frozen_bundle"]["largest_relative_difference_from_a_run_now"] <= 1e-9,
          "real: the frozen exploration is what its request gives now")
    check(real["bare_covector_refused"], "real: a bare covector is refused")
    g = real["gradients"]
    check(g["kind"] == "covector" and g["representation"] == "identity_chart_euclidean" and g["restriction"] == "restricted",
          "real: differentials are covectors under the declared Euclidean reading")
    check(g["rows"] == g["points"] and g["largest_difference_from_the_point_table"] == 0.0,
          "real: every point's differential is the point table's")
    check(g["notes_name_the_treatments"] and g["objective"] == "laplace_continuous_observed_nll",
          "real: the objective, nuisance and latent treatment are named")
    check(real["gradient_states"]["states"].get("failed_derivative") == 2
          and real["gradient_states"]["states"].get("unqualified") == 1
          and real["gradient_states"]["rows"] == g["points"],
          "real: failed and unqualified points keep their rows")
    r = real["raised"]
    check(r["kind"] == "raised_direction" and r["restriction"] == "restricted_then_raised"
          and r["metric"]["base"]["kind"] == "frozen_at" and r["never_called_natural_gradient"],
          "real: a raised direction names its frozen metric and is not called a natural gradient")
    check(r["largest_relative_difference_from_numpy"] <= 1e-10, "real: raised rows equal a NumPy solve")
    t = real["tangents"]
    check(t["kind"] == "point_tangent" and t["largest_departure_of_the_metric_norm_from_one"] <= 1e-9,
          "real: geodesic tangents have unit metric norm")
    check(t["arrows_after_a_path_failed"] == t["branches"] and t["failed_path_is_noted"],
          "real: a tangent is drawn though its path failed")
    n = real["natural_tangents"]
    check(n["approximate"] and n["largest_relative_difference_from_the_exact_pushforward"] <= 1e-6,
          "real: natural-scale tangents are approximate, within 1e-6 of the pushforward")
    check(n["states_when_unavailable"].get("failed_derivative") == 1 and n["states_when_unavailable"].get("missing") == 1
          and n["unavailable_rows_have_no_components"], "real: an unavailable natural tangent is not a zero")
    check(real["displacements"]["kind"] == "displacement", "real: a chart_delta is a displacement")
    check(real["eigenaxes"]["head"] == "headless" and real["eigenaxes"]["largest_difference_from_numpy_up_to_sign"] <= 1e-8,
          "real: eigenaxes are headless and numpy's up to sign")
    check(all(v["identical_on_rerun"] for v in real["renders"].values()), "real: every figure renders the same bytes twice")
    # Differentials over their surface.
    grid = real["grid"]
    check(grid["bundle"]["largest_relative_difference_from_a_run_now"] <= 1e-9,
          "grid: the frozen grid is what its request gives now")
    check(grid["bundle"]["opt_out_table_is_the_table_without_gradients"] and grid["bundle"]["opt_out_has_no_gradient"],
          "grid: without the summary the point table is the same with no gradient in it")
    check(grid["bundle"]["design"] == "tensor_grid:9_per_axis" and grid["bundle"]["summary"]["coordinates"] == ["log_CL", "log_V"],
          "grid: 9 x 9 over log_CL and log_V")
    for c in grid["central_differences"]:
        check(3.8 < c["ratio"] < 4.2, f"grid {c['axis']}: central differences converge at second order")
        check(c["richardson_error"] <= 1e-4 and c["richardson_error"] <= c["one_step_error"] / 10,
              f"grid {c['axis']}: the Richardson combination removes at least nine tenths of the error")
    o = grid["overlay"]
    check(o["joined_by_point_id"] == o["rows"] == grid["bundle"]["points"]
          and o["largest_difference_from_the_point_table"] == 0.0,
          "grid: every arrow is its point's, joined by id")
    check(o["panel_reaches_half_a_step_past_the_grid"] and o["anchor"] == "middle" and o["notes_once"],
          "grid: centred arrows, the panel half a step past the grid, no note repeated")
    check(o["shaft_colours"] == ["#1A1A1A"] and o["halos"] == o["rows"], "grid: arrows in ink over a halo")
    f = grid["failed_gradient"]
    check(f["failed_row_kept_with_its_reason"] and f["states"].get("failed_derivative") == 1 and f["arrows"] == 24,
          "grid: a failed gradient keeps its row, and the stride thins arrows only")
    if problems:
        raise SystemExit("vectors README:\n  " + "\n  ".join(problems))
    print(f"vectors README: {len(figs)} figures, every stated fact holds")


if __name__ == "__main__":
    main()
