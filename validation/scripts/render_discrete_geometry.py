#!/usr/bin/env python3
"""Render `validation/discrete_geometry` (issue #57) from its reports: `README.md` and its figure
from the full study, `README.smoke.md` from the smoke slice.

    python3 validation/scripts/render_discrete_geometry.py [ROOT] [--check] [--mode smoke|full]

Fails when a criterion the report recorded no longer holds.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import discrete_geometry_evidence as study  # noqa: E402
import discrete_geometry_oracle as oracle  # noqa: E402
from evidence_tier import check_readme_blocks, report_path, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

LAYER = study.LAYER
RECIPE = "on-demand discrete-geometry"
TITLE = "Information for discrete, count and event-time data"
OPERATOR = {
    "conditional_at_zero": "conditional, effect at zero",
    "conditional_at_modes": "conditional, at the modes",
    "laplace_score": "Laplace score outer product",
    "laplace_hessian": "Laplace Hessian",
}


def design(cell):
    c = oracle.CELLS[cell]
    noun = {"binary": "binary", "count": "count", "ordinal": "three-category"}.get(c["family"])
    records = ("one event time, 24 h of follow-up" if noun is None
               else f"{c['records']} {noun} record{'s' if c['records'] > 1 else ''}")
    x = 0.0
    labels, m, p, _ = oracle.law(cell, oracle.truth(cell), x)
    if c["family"] == "event":
        seen = f"{1 - p[-1]:.1%} have the event"
    elif c["family"] == "ordinal":
        rate = sum(q * (label[1] + label[2]) for label, q in zip(labels, p)) / c["records"]
        seen = f"{rate:.1%} above the lowest category"
    else:
        rate = sum(q * label for label, q in zip(labels, p)) / c["records"]
        seen = f"{rate:.1%} are 1" if c["family"] == "binary" else f"mean {rate:.2f}"
    return records, seen, f"{c['OMEGA']:g}"


def number(value, digits=2):
    if value is None:
        return "infinite"
    return f"{value:.{digits}f}" if value < 1000 else f"{value:.1e}"


def graded(item, key="factor"):
    if "class" not in item:
        return item.get("class", "-")
    if item["class"] in ("unavailable", "failed"):
        return item["class"]
    text = number(item[key])
    return f"**{text}**" if item["class"] == "supported" else text


def blocks(report):
    cells = report["cells"]
    regular = {n: c for n, c in cells.items() if not c["singular"]}
    out = {"stamp": f"Computed at `{(report['provenance']['head'] or 'unknown')[:10]}`. Each cell: "
                    f"{report['replicates']} data sets of {report['subjects']} subjects, half in each arm."}
    out["cells"] = table(["cell", "a subject has", "in the reference arm", "variance of the effect"],
                         ["---", "---", "---", "---:"], [[f"`{n}`", *design(n)] for n in cells])
    out["expected"] = table(
        ["cell", *OPERATOR.values()], ["---", *["---:"] * len(OPERATOR)],
        [[f"`{n}`", *(graded(c["expected"]["operators"][o]) for o in OPERATOR)]
         for n, c in regular.items()])
    rows = []
    for n, c in regular.items():
        row = [f"`{n}`"]
        for arm, kind in (("laplace", "observed"), ("quadrature", "observed"), ("laplace", "blocks")):
            f = c["fits"][arm]
            r = f[kind]
            row += [f"{r['qualified']}/{f['planned']}",
                    graded({"class": r["class"], "factor": r["factor_90"]}) if "class" in r
                    else f"({number(r['converged_factor_90'])})" if "converged_factor_90" in r else "refused"]
        rows.append(row)
    out["fits"] = table(
        ["cell", "Laplace Hessian: qualified", "factor", f"{report['quadrature_nodes']}-node quadrature "
         "Hessian: qualified", "factor", "expected blocks: qualified", "factor"],
        ["---", *["---:"] * 6], rows)
    why = {}
    for c in cells.values():
        for kind, f in (("Laplace", c["fits"]["laplace"]), ("quadrature", c["fits"]["quadrature"])):
            for line, count in f["observed"]["fit_diagnostics"].items():
                line = re.sub(r"in \d+ of \d+ metric assemblies", "in some metric assemblies", line)
                why[kind, line] = why.get((kind, line), 0) + count
    if why:
        out["fits"] += "\n\n" + table(["fits under", "diagnostic that unqualifies the report", "data sets"],
                                      ["---", "---", "---:"], [[k, line, str(count)]
                                      for (k, line), count in sorted(why.items(), key=lambda i: -i[1])])
    rows = []
    for n, c in regular.items():
        for name in ("B1", "OMEGA"):
            row = [f"`{n}`" if name == "B1" else "", "arm effect" if name == "B1" else "log SD of the effect"]
            for arm, kind in (("laplace", "observed"), ("quadrature", "observed"), ("laplace", "blocks")):
                cover = c["fits"][arm][kind].get("coverage", {}).get(name)
                if cover is None:
                    row.append("-")
                    continue
                low, high = cover["interval"]
                rate = f"{100 * cover['rate']:.0f}% of {cover['of']}"
                row.append(rate if low <= 0.95 <= high else f"*{rate}*")
            rows.append(row)
    out["coverage"] = table(["cell", "coordinate", "Laplace Hessian", "quadrature Hessian", "expected blocks"],
                            ["---", "---", "---:", "---:", "---:"], rows)
    rows = []
    for n, c in cells.items():
        if not c["singular"]:
            continue
        for o in OPERATOR:
            item = c["expected"]["operators"][o]
            rows.append([f"`{n}`", f"{OPERATOR[o]} ({', '.join(item['coordinates'])})",
                         f"{item['smallest_unit_eigenvalue']:.1e}", "-"])
        for arm, kind, label in (("laplace", "observed", "Laplace Hessian at the fit"),
                                 ("quadrature", "observed",
                                  f"{report['quadrature_nodes']}-node quadrature Hessian at the fit"),
                                 ("quadrature_more", "observed",
                                  f"{report['more_quadrature_nodes']}-node quadrature Hessian at the fit"),
                                 ("laplace", "blocks", "expected blocks at the fit")):
            values = sorted(d["arms"][arm][kind]["smallest_unit_eigenvalue"] or 0.0
                            for d in c["data_sets"] if kind in d["arms"][arm])
            rows.append([f"`{n}`", label, f"{values[len(values) // 2]:.1e} (median)" if values else "-",
                         f"{c['fits'][arm][kind]['qualified']}/{c['fits'][arm]['planned']}"])
        rows.insert(0, [f"`{n}`", "exact", f"{abs(c['expected']['smallest_unit_eigenvalue']):.0e}", "-"])
    if rows:
        out["singular"] = table(["cell", "information", "smallest eigenvalue at unit diagonal",
                                 "reports called qualified"], ["---", "---", "---:", "---:"], rows)
    rows = []
    for n, c in regular.items():
        size = next(s for s in c["wald"]["sizes"] if s["subjects"] == 200)
        r = c["conditional_scalar_curvature"]
        rows.append([f"`{n}`", number(size["largest_standard_error"]), f"{size['smallest_unit_eigenvalue']:.2f}",
                     f"{c['wald']['scalar_curvature_one_subject']:.2f}",
                     "-" if r is None else f"{abs(r):.0e}", f"{math.exp(size['largest_log_departure']):.2f}"])
    out["curvature"] = table(
        ["cell", "largest standard error", "smallest eigenvalue at unit diagonal",
         "scalar curvature of the exact metric (one subject)", "of the conditional metric",
         "worst Wald limit, factor off the likelihood"], ["---", *["---:"] * 5], rows)
    v = report["curvature"]
    if v["verdict"] != "not_assessed":
        out["curvature"] += "\n\n" + table(
            ["predictors of the worst Wald departure", "error in a cell left out (log units)"], ["---", "---:"],
            [["largest standard error", f"{v['largest_standard_error_alone']:.3f}"],
             ["largest standard error and smallest eigenvalue", f"{v['metric_alone']:.3f}"],
             ["both, and the scalar curvature", f"{v['metric_and_curvature']:.3f}"],
             ["scalar curvature alone", f"{v['curvature_alone']:.3f}"]])
        out["curvature"] += (f"\n\nAdding curvature changes that error by {-100 * v['error_reduction']:+.0f}%; the rule asked "
                             f"for a fall of {100 * report['curvature_adds']:.0f}%. Verdict: "
                             f"**{v['verdict'].replace('_', ' ')}**.")
    z = max(c["expected"].get("monte_carlo", {}).get("largest_z", 0.0) for c in cells.values())
    q = max(c["fits"]["quadrature"]["observed"].get("median_factor") or 1.0 for c in regular.values())
    rel = max(c["expected"].get("conditional_relative", 0.0) for c in cells.values())
    k = report["criteria"]
    out["controls"] = table(
        ["control", "found", "limit"], ["---", "---:", "---:"],
        [["conditional information against the reference's law with the effect at zero, relative",
          f"{rel:.0e}", f"{k['conditional_relative']:.0e}"],
         ["Monte Carlo score information against its exact expectation, standard errors", f"{z:.1f}",
          f"{k['monte_carlo_z']:.0f}"],
         ["quadrature Hessian against the exact one, median factor less one", f"{q - 1:.0e}",
          f"{k['quadrature_factor'] - 1:.0e}"]])
    return out


def figure(root, report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import dashboard_style as ds

    ds.use()
    cells = {n: c for n, c in report["cells"].items() if not c["singular"]}
    names = list(cells)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axes[0]
    for (o, label), color, marker in zip(OPERATOR.items(), ds.SERIES, "osD^"):
        points = [(cells[n]["expected"]["operators"][o].get("factor"), i) for i, n in enumerate(names)]
        ax.scatter(*zip(*[p for p in points if p[0]]), color=color, marker=marker, s=34, label=label)
    # An operator with no inverse has no ratio to draw, and is the worst answer rather than none.
    for i, n in enumerate(names):
        if cells[n]["expected"]["operators"]["laplace_hessian"].get("class") == "unsupported"                 and not cells[n]["expected"]["operators"]["laplace_hessian"].get("factor"):
            ax.text(1.6, i, "Laplace Hessian: not positive definite", color=ds.SERIES[3], fontsize=8, va="center")
    for limit in (1.1, 1.5):
        ax.axvline(limit, color=ds.TEXT_MUTED, linewidth=1, linestyle=":")
    ax.set_xscale("log")
    ax.set_xlim(left=0.97)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("largest ratio to the exact information (log scale)")
    ax.set_title("Expected information at the truth\n(dotted: the class limits 1.1 and 1.5)", fontsize=10)
    ax.legend(fontsize=8, loc="center right")
    ax = axes[1]
    series = (("quadrature", "observed", "quadrature Hessian"), ("laplace", "observed", "Laplace Hessian"),
              ("laplace", "blocks", "expected blocks"))
    for j, ((arm, kind, label), color) in enumerate(zip(series, (ds.SERIES[0], ds.SERIES[3], ds.SERIES[1]))):
        for i, n in enumerate(names):
            cover = cells[n]["fits"][arm][kind].get("coverage", {}).get("OMEGA")
            if cover:
                y = i + 0.22 * (1 - j)
                ax.plot([100 * v for v in cover["interval"]], [y, y], color=color, linewidth=1.5)
                ax.scatter(100 * cover["rate"], y, color=color, s=22, zorder=3,
                           label=label if label not in ax.get_legend_handles_labels()[1] else None)
    ax.axvline(95, color=ds.TEXT_MUTED, linewidth=1)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("coverage of the 95% interval, % of qualified fits")
    ax.set_title("Interval for the effect's log SD\n(bars: 95% limits of the rate)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[2]
    families = {"binary": "o", "ordinal": "s", "count": "^", "event": "D"}
    for family, marker, color in zip(families, families.values(), ds.SERIES):
        points = [(s["largest_standard_error"], math.exp(s["largest_log_departure"]))
                  for n, c in cells.items() if oracle.CELLS[n]["family"] == family
                  for s in c["wald"]["sizes"]]
        ax.scatter(*zip(*points), color=color, marker=marker, s=28, label=family)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("largest standard error in the chart (log scale)")
    ax.set_ylabel("worst Wald limit, factor off the likelihood (log scale)")
    ax.set_title("The standard error already says it\n(each cell at 50 to 3,200 subjects)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    (root / LAYER / "assets").mkdir(parents=True, exist_ok=True)
    fig.savefig(root / LAYER / "assets/information.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--mode", choices=("smoke", "full"), default="full")
    args = parser.parse_args()
    root = Path(args.root)
    report = json.loads(report_path(root / LAYER / "reports", "study", args.mode).read_text())
    found = study.verdicts(report["cells"])
    if found:
        raise SystemExit("discrete geometry: " + "; ".join(found))
    arguments = (root / LAYER, args.mode, blocks(report), TITLE, RECIPE)
    if args.check:
        check_readme_blocks(*arguments, Path(__file__).name)
        return
    splice_readme_blocks(*arguments)
    if args.mode == "full":
        figure(root, report)


if __name__ == "__main__":
    main()
