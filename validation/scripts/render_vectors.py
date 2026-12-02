"""Renders validation/vectors/README.md's tables from reports/vectors.json.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_vectors.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Typed vector and tangent-vector plots (issue #363)"


def count(items, key):
    return sum(1 for i in items if i.get(key))


def summary_block(report):
    figs = report["figures"]
    real = report["real"]
    raises = [r for r in report["raising"] if "error_against_numpy" in r]
    rows = [
        ["Analytical fixtures", str(len(report["fixtures"]))],
        ["Figures built (views of the fixtures)", str(len(figs))],
        ["Valid, and the same after `mantra plot migrate`",
         f"{sum(f['valid'] and f['round_trips'] for f in figs)} / {len(figs)}"],
        ["The same figure from the rows in another order", f"{count(figs, 'row_order_invariant')} / {len(figs)}"],
        ["The same rows selected with every valid vector resized", f"{count(figs, 'selection_ignores_values')} / {len(figs)}"],
        ["The same rows selected with one selected row masked", f"{count(figs, 'selection_ignores_a_mask')} / {len(figs)}"],
        ["Shaft and head vertices against the oracle (largest difference, CSS pixels)",
         f"{sum(f['vertices_checked'] for f in figs):,} vertices, {max(f['largest_vertex_error'] for f in figs):.4f}"],
        ["Rows whose display outcome equals the oracle's", f"{sum(f['rows'] for f in figs)} of {sum(f['rows'] for f in figs)}"],
        ["PNG pixels sampled on shafts (largest channel difference from the shaft's colour)",
         f"{sum(f['png_samples'] for f in figs)} samples, {max(f['png_max_channel_difference'] for f in figs)}"],
        ["Raises against `numpy.linalg.solve` (largest difference)",
         f"{len(raises)} raises, {max(r['error_against_numpy'] for r in raises):.1e}"],
        ["Renders the same bytes twice (SVG and PNG)",
         f"{sum(r['identical_on_rerun'] for f in figs for r in f['renders'].values())} / {2 * len(figs)}"],
        ["Refusals named", f"{count(report['refusals'], 'refused_by_name') + count(report['raising'], 'refused_by_name')} / "
                           f"{len(report['refusals']) + sum(1 for r in report['raising'] if 'refused_by_name' in r)}"],
        ["Real-artifact figures", str(len(real["renders"]))],
        ["MANTRA revision", describe(report)],
    ]
    return table(["", ""], ["---", "---"], rows)


def fixtures_block(report):
    rows = [[f"`{f['name']}`", f["description"], str(f["rows"]), ", ".join(f"`{v}`" for v in f["views"])]
            for f in report["fixtures"]]
    return table(["Fixture", "What it states", "Rows", "Views"], ["---", "---", "---:", "---"], rows)


def figures_block(report):
    rows = []
    for f in report["figures"]:
        outcomes = ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in sorted(f["outcomes"].items()))
        rows.append([
            f"`{f['id']}`", f["kind"].replace("_", " "), f["length"].replace("_", " "), f["anchor"],
            f"{f['stat']['supplied']} / {f['stat']['eligible']} / {f['stat']['selected']} / {f['stat']['drawn']}",
            outcomes, str(f["vertices_checked"]), f"{f['largest_vertex_error']:.4f}", str(f["png_samples"]),
        ])
    return table(["Figure", "Kind", "Length", "Anchor", "Supplied / valid / selected / arrows", "Display outcomes",
                  "Vertices checked", "Largest difference (px)", "PNG samples"],
                 ["---", "---", "---", "---", "---:", "---", "---:", "---:", "---:"], rows)


def states_block(report):
    rows = []
    for f in report["figures"]:
        if f["fixture"] != "states":
            continue
        rows.append([
            f"`{f['id']}`", f["algorithm"].replace("_", " "),
            ", ".join(f"`{i}`" for i in f["selected_ids"]),
            ", ".join(f"{n} {s.replace('_', ' ')}" for s, n in f["states"].items()),
            ", ".join(f"`{l}`" for l in f["state_layers"]),
        ])
    return table(["Figure", "Selection", "Rows selected", "States in the table", "State layers drawn"],
                 ["---", "---", "---", "---", "---"], rows)


def numbers(values):
    return "(" + ", ".join(f"{v:.6g}" for v in values) + ")"


def raising_block(report):
    rows = []
    for r in report["raising"]:
        if "refused_by_name" in r:
            detail = r["refusal"]
            if "numpy_smallest_eigenvalue" in r:
                detail += f" (numpy's smallest eigenvalue: {r['numpy_smallest_eigenvalue']:.3g})"
            rows.append([f"`{r['id']}`", r["how"].replace("_", " "), r["sense"], "refused", "", detail])
            continue
        note = f"{r['error_against_numpy']:.1e} from numpy"
        if "chart_change" in r:
            c = r["chart_change"]
            note += (f"; against the other chart: components {c['component_error']:.1e}, norm "
                     f"{c['norm_difference']:.1e}, pairing {c['pairing_difference']:.1e}")
        rows.append([f"`{r['id']}`", r["how"].replace("_", " "), r["sense"], numbers(r["components"]),
                     numbers(r["omitted"]) if r["omitted"] else "", note])
    return table(["Case", "Restriction", "Sense", "Components", "Omitted components", "Check"],
                 ["---", "---", "---", "---", "---", "---"], rows)


def real_block(report):
    real = report["real"]
    g, r, t, n, d, e = (real[k] for k in ("gradients", "raised", "tangents", "natural_tangents", "displacements", "eigenaxes"))
    s = real["gradient_states"]
    rows = [
        ["The frozen exploration against a run of its request now",
         f"{real['frozen_bundle']['points']} points, largest relative difference {real['frozen_bundle']['largest_relative_difference_from_a_run_now']:.1e}"],
        ["A bare differential (`--from gradients` alone)", "refused by name" if real["bare_covector_refused"] else "DRAWN"],
        ["Differentials under the declared Euclidean reading",
         f"`{g['kind']}`, `{g['representation']}`, `{g['restriction']}`; {g['rows']} rows of {g['points']} points ({g['design']}); "
         f"largest difference from the point table {g['largest_difference_from_the_point_table']:g}"],
        ["The same exploration with a failed point, a failed gradient and a profile not converged",
         f"{s['rows']} rows kept, {s['arrows']} arrows; " + ", ".join(f"{k} {v.replace('_', ' ')}" for v, k in s["states"].items())],
        ["Raised on the slice by the geometry report's information",
         f"`{r['kind']}`, `{r['sense']}`, `{r['restriction']}`, metric `{r['metric']['kind']}` `{r['metric']['base']['kind']}`; "
         f"largest relative difference from a NumPy 2 x 2 solve {r['largest_relative_difference_from_numpy']:.1e}"],
        ["Geodesic initial tangents",
         f"{t['branches']} branches; metric norm within {t['largest_departure_of_the_metric_norm_from_one']:.1e} of one; "
         f"difference from the report {t['largest_difference_from_the_report']:g}; with one path failed, "
         f"{t['arrows_after_a_path_failed']} arrows still drawn"],
        ["Natural-scale tangents (approximate)",
         f"largest relative difference from the exact pushforward {n['largest_relative_difference_from_the_exact_pushforward']:.1e}; "
         "with two unavailable: " + ", ".join(f"{k} {v.replace('_', ' ')}" for v, k in n["states_when_unavailable"].items())],
        ["Weak-direction steps", f"`{d['kind']}`, {d['steps']} steps, each to the report's point plus its `chart_delta`"],
        ["Eigendirections",
         f"{e['directions']} axes, `{e['head']}`; largest difference from `numpy.linalg.eigh` up to sign {e['largest_difference_from_numpy_up_to_sign']:.1e}"],
    ]
    return table(["Source", "What the run holds"], ["---", "---"], rows)


def grid_block(report):
    grid = report["real"]["grid"]
    b, o, f = grid["bundle"], grid["overlay"], grid["failed_gradient"]
    rows = [
        ["The frozen grid against a run of its request now",
         f"{b['points']} points ({b['design']}), largest relative difference {b['largest_relative_difference_from_a_run_now']:.1e}"],
        ["The same request without `grid_differential`",
         ("its point table is this one without the gradients" if b["opt_out_table_is_the_table_without_gradients"]
          and b["opt_out_has_no_gradient"] else "DIFFERS")],
        ["Points with a gradient", f"{b['summary']['points_with_gradient']} of {b['summary']['points_total']} "
                                   f"({b['summary']['points_gradient_failed']} failed, {b['summary']['points_failed']} not evaluated)"],
        ["Over the surface (`plot slice --view filled-contours --vectors`)",
         f"{o['rows']} rows, {o['joined_by_point_id']} joined by point id; largest difference from the point table "
         f"{o['largest_difference_from_the_point_table']:g}; anchor `{o['anchor']}`, `{o['length']}`; panel half a step past the grid: "
         f"{'yes' if o['panel_reaches_half_a_step_past_the_grid'] else 'NO'}"],
        ["The arrows' ink", f"shafts in {', '.join(f'`{c}`' for c in o['shaft_colours'])} (the theme's text), "
                            f"each over a halo ({o['halos']})"],
        ["A failed gradient, thinned by `--stride 2,2`",
         f"{f['rows']} rows kept, {f['arrows']} arrows; " + ", ".join(f"{k} {v.replace('_', ' ')}" for v, k in f["states"].items())],
    ]
    first = table(["", ""], ["---", "---"], rows)
    conv = [[f"`{c['axis']}`", f"{c['step']:.4f}", f"{c['one_step_error']:.1e}", f"{c['two_step_error']:.1e}",
             f"{c['ratio']:.3f}", f"{c['richardson_error']:.1e}"] for c in grid["central_differences"]]
    second = table(["Axis", "Step", "Central difference, one step", "Two steps", "Ratio", "Richardson"],
                   ["---", "---:", "---:", "---:", "---:", "---:"], conv)
    return first + "\n\n" + second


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
    layer = Path(args.root) / "validation" / "vectors"
    report = json.loads((layer / "reports" / "vectors.json").read_text())
    blocks = {
        "summary": summary_block(report),
        "fixtures": fixtures_block(report),
        "figures": figures_block(report),
        "states": states_block(report),
        "raising": raising_block(report),
        "real": real_block(report),
        "grid": grid_block(report),
        "refusals": refusals_block(report),
        "gallery": gallery_block(report),
    }
    if args.check:
        check_readme_blocks(layer, "full", blocks, TITLE, "vectors-evidence", "render_vectors.py")
    else:
        splice_readme_blocks(layer, "full", blocks, TITLE, "vectors-evidence")


if __name__ == "__main__":
    main()
