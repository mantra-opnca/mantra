"""Renders validation/covariate_plotset/README.md's tables from reports/covariate_plotset.json.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_covariate_plotset.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Covariate-analysis starter plotsets (issue #380)"
RECIPE = "covariate-plotset"


def yes(value):
    return "yes" if value else "no"


def summary_block(report):
    a = report["analyses"]
    v = report["verification"]
    rendering = report["rendering"]
    plots = sum(len(r["plots"]) for r in rendering.values())
    rows = [
        ["Population", f"`{report['population']['events']}`: {report['population']['subjects']} subjects; "
                       f"{report['population']['truth']}"],
        ["FREM", f"{a['frem']['objective']}; {a['frem']['uncertainty_draws']} uncertainty draws, "
                 f"{a['frem']['failed_draws']} failed; {a['frem']['retained_quantities']} contrast quantities "
                 f"retained per draw; uncertainty report qualified: {yes(a['frem']['uncertainty_qualified'])}"],
        ["Search", f"`{a['search']['method']}` on {a['search']['objective']}: selected "
                   f"`{a['search']['selected']}` ({a['search']['fits']} structures fitted, "
                   f"{a['search']['failed_fits']} with no fit)"],
        ["Base and refit objectives", f"{a['base_objective']:.3f} and {a['refit_objective']:.3f}; the refit is "
                                      f"the search's selected fit: {yes(a['refit_is_the_searchs_selected_fit'])}"],
        ["Interval-only source", f"PostRe full model under {a['full_model']['objective']} "
                                 f"(maturity `{a['full_model']['maturity']}`)"],
        ["Simulations", f"{a['simulations']['replicates']} replicates of each fit, seed {a['simulations']['seed']}"],
        ["Starter figures", f"{plots} plots in two plotsets, "
                            f"{sum(r['written'] for r in rendering.values())} written, "
                            f"{sum(r['failed'] for r in rendering.values())} failed"],
        ["Exports verified", f"{v['exports_drawn_again_to_the_same_bytes']} exports of {v['figures']} figures drawn "
                             f"again to the same bytes; all figures verify: {yes(v['valid'])}"],
        ["MANTRA revision", describe(report)],
    ]
    return table(["", ""], ["---", "---"], rows)


def starters_block(report):
    out = []
    for name, r in report["rendering"].items():
        rows = [[f"`{p['plot']}`", f"`{p['builder']}`", ", ".join(f"`{c}`" for c in p["checks"]), p["outcome"],
                 ", ".join(p.get("formats", []))] for p in r["plots"]]
        rows += [[f"`{o['name']}`", f"`{o['builder']}`", "", "omitted", o["reason"]] for o in r["omitted"]]
        out.append(
            f"`{name}` (second rendering: {r['unchanged_on_second_rendering']} unchanged, "
            f"{r['written_on_second_rendering']} written; `omitted` repeated by `validate-plotset`: "
            f"{yes(r['omitted_reported_by_validation'])}, by `render-plotset`: "
            f"{yes(r['omitted_reported_by_rendering'])}):\n\n"
            + table(["Plot", "Builder", "Named checks", "Outcome", "Formats, or why not"],
                    ["---", "---", "---", "---", "---"], rows))
    return "\n\n".join(out)


def forest_rows(rows, source):
    return [[source, r["series"], str(r["plotted"]), str(r["in_report"]), str(r["matched"]),
             r["qualification"] if r["qualification_reason"] is None else f"{r['qualification']}: {r['qualification_reason']}"] for r in rows]


def readback_block(report):
    r = report["readback"]
    forests = table(
        ["Source", "Series", "Rows plotted", "Contrasts in the report", "Estimate and interval equal", "Interval qualification on the figure"],
        ["---", "---", "---:", "---:", "---:", "---"],
        forest_rows(r["frem_forest"], "FREM report") + forest_rows(r["full_model_forest"], "PostRe full model"),
    )
    s = r["search"]
    search = table(["", ""], ["---", "---"], [
        ["Marks by status", ", ".join(f"{k}: {v}" for k, v in s["statuses_plotted"].items())],
        ["Chosen on the figure", ", ".join(f"`{c}`" for c in s["chosen"])],
        ["Chosen in the report", ", ".join(f"`{c}`" for c in s["accepted_in_report"])],
        ["Each mark's statistic is the report's", yes(s["chosen_values_are_the_reports"])],
        ["Threshold line; the report's thresholds", f"{s['threshold_line']:.4f}; "
                                                    + ", ".join(f"{t:.4f}" for t in s["report_thresholds"])],
    ])
    vpc = table(
        ["Column", "Model", "Strata, in order", "Replicates", "Values plotted", "Equal to the named check's summary"],
        ["---", "---", "---", "---:", "---:", "---:"],
        [[f"`{v['model']}`", f"`{v['model_hash']}`", "; ".join(v["strata"]), str(v["replicates"]), str(v["values"]),
          str(v["matched"])] for v in r["matched_vpc"]],
    )
    outside = table(
        ["Model", "Stratum", "Bins", "Observed median above the simulated interval", "Below it"],
        ["---", "---", "---:", "---:", "---:"],
        [[f"`{v['model']}`", name, str(o["bins"]), str(o["observed_above"]), str(o["observed_below"])]
         for v in r["matched_vpc"] for name, o in v["observed_median_outside_interval"].items()],
    )
    vpc += "\n\nWhere the observed median leaves the 90% interval of the simulated medians:\n\n" + outside
    c = r["combined"]
    return (
        forests
        + f"\n\nThe combined figure has {c['ridge_layers']} ridge layers over {c['draws']} retained draws "
          f"({c['failed_draws']} failed); the interval-only source's figure has "
          f"{r['full_model_distribution_layers']} distribution layers.\n\n"
        + "The search's candidate figure against its report:\n\n" + search
        + f"\n\nThe matched VPC against the two named checks' summaries (one request: "
          f"{yes(r['matched_vpc_one_request'])}):\n\n" + vpc
    )


def insufficient_block(report):
    rows = []
    for row in report["lesser_starters"]:
        for o in row["omitted"]:
            rows.append([row["case"], f"`{o['name']}`", o["reason"], yes(row["none_drawn"])])
    lesser = table(["Starter written from", "Plot", "Reason recorded in `omitted`", "Not drawn"],
                   ["---", "---", "---", "---"], rows)
    refusals = table(["Request", "Refused with"], ["---", "---"],
                     [[r["case"], r["message"]] for r in report["refusals"]])
    return lesser + "\n\nBuilders asked directly for what their source cannot give:\n\n" + refusals


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "covariate_plotset"
    report = json.loads((layer / "reports" / "covariate_plotset.json").read_text())
    blocks = {
        "summary": summary_block(report),
        "starters": starters_block(report),
        "readback": readback_block(report),
        "insufficient": insufficient_block(report),
    }
    if args.check:
        check_readme_blocks(layer, "full", blocks, TITLE, RECIPE, "render_covariate_plotset.py")
    else:
        splice_readme_blocks(layer, "full", blocks, TITLE, RECIPE)


if __name__ == "__main__":
    main()
