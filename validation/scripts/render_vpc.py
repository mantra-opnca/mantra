"""Renders validation/vpc/README.md's tables from reports/vpc.json.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_vpc.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Visual predictive checks (issue #87)"


def summary_block(report):
    p, f = report["population"], report["fit"]
    checks = report["checks"]
    compared = sum(c["compared"] for c in checks)
    mismatches = sum(len(c["mismatches"]) for c in checks)
    estimates = ", ".join(f"{k} {v:.4g}" for k, v in f["estimates"].items())
    rows = [
        ["Population", f"{p['subjects']} subjects, {p['observations']} observations, {p['censored']} below {p['lloq']} mg/L"],
        ["Fit", f"`{f['model']}`: {estimates} (objective {f['objective']:.4f}, {'converged' if f['converged'] else 'not converged'})"],
        ["Simulations", f"{report['simulation']['replicates']} replicates (seed {report['simulation']['seed']}; reference seed {report['simulation']['reference_seed']}), {report['simulation']['failures']} failed"],
        ["Statistics compared with the oracle", f"{compared:,} across {len(checks)} checks"],
        ["Disagreements beyond a relative 1e-9", str(mismatches)],
        ["MANTRA revision", describe(report)],
    ]
    return table(["", ""], ["---", "---"], rows)


def checks_block(report):
    rows = []
    for c in report["checks"]:
        if c.get("smoothing"):
            continue
        rows.append([
            f"`{c['name']}`",
            f"`{c['kind']}`",
            ", ".join(c["strata"]),
            str(c["bins"]),
            str(c["records"]),
            str(c["censored"]),
            str(c["undefined_observed"]),
            str(c["compared"]),
            str(len(c["mismatches"])),
            f"{100 * c['pooled_control_largest_gap']:.1f}%",
        ])
    return table(
        ["Check", "Kind", "Strata", "Bins", "Records", "Censored", "Undefined observed percentiles",
         "Statistics compared", "Disagreements", "Pooled control, largest gap"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
        rows,
    )


def binless_block(report):
    rows = []
    for c in report["checks"]:
        if not c.get("smoothing"):
            continue
        parts = []
        for sm in c["smoothing"]:
            if sm.get("bandwidth") is not None:
                parts.append(f"bandwidth {sm['bandwidth']:.3g} h")
            else:
                parts.append("lambda " + ", ".join(f"{q['lambda']:g}" for q in sm["lambdas"]))
        gap = c.get("largest_curve_gap")
        rows.append([
            f"`{c['name']}`",
            f"`{c['smoothing'][0]['method']}`",
            "; ".join(parts),
            str(c["bins"]),
            str(c["compared"]),
            str(len(c["mismatches"])),
            f"{c['tolerance']:g}",
            "—" if gap is None else f"{100 * gap:.2f}% ({c['curve_definition_differences']} defined-or-not)",
        ])
    return table(
        ["Check", "Method", "Smoothing", "Grid points", "Compared", "Disagreements", "Tolerance",
         "Curves: largest gap from the oracle's minimizer"],
        ["---", "---", "---", "---:", "---:", "---:", "---:", "---"],
        rows,
    )


def r_block(root):
    path = root / "validation" / "vpc" / "reports" / "r_comparison.json"
    if not path.exists():
        return "The R comparison has not been run (`just vpc-r-comparison`).\n"
    r = json.loads(path.read_text())
    rows = []
    for c in r["binned"]:
        rows.append([f"`{c['check']}` against `vpc` {r['versions']['vpc']}", f"{c['bins_compared']} of {c['bins']}",
                     str(c["statistics"]), f"{c['largest_relative_gap']:.1e}", str(len(c["mismatches"]))])
    first = table(["Comparison", "Bins compared", "Statistics", "Largest relative gap", "Disagreements"],
                  ["---", "---:", "---:", "---:", "---:"], rows)
    choices = ", ".join(f"{100 * c['tau']:g}th: {c['mantra']:g} / {c['rqss']:g}" for c in r["lambda_choices"])
    rows = [
        ["Fits (3 percentiles x 7 smoothing parameters)", str(r["fits"])],
        ["`rqss` above the exact minimum (HiGHS), largest relative", f"{r['rqss_above_highs_relative']:.1e}"],
        ["MANTRA's minimum against `rqss`'s, largest relative gap", f"{r['minimum_gap']:.1e}"],
        ["AIC equal (within 1e-6)", f"{r['aic_agreements']} of {r['fits']}"],
        ["Smoothing parameter AIC chooses (MANTRA / `rqss`)", choices],
        ["quantreg", r["versions"]["quantreg"]],
        ["Run at", describe(r)],
    ]
    return first.rstrip("\n") + "\n\n" + table(["`quantreg::rqss`", ""], ["---", "---"], rows)


def gallery_block(report):
    lines = []
    for f in report["figures"]:
        flags = " ".join(f["flags"])
        lines.append(f"**{f['title']}** (`{f['name']}`: `mantra plot vpc` of `{f['source']}` {flags})")
        lines.append("")
        lines.append(f"![{f['title']}](assets/{f['name']}.png)")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def discrete_blocks(root):
    """The categorical and Kaplan-Meier checks (`vpc_discrete_evidence.py`)."""
    path = root / "validation" / "vpc" / "reports" / "discrete.json"
    r = json.loads(path.read_text())
    rows = [
        ["Counts", f"`{r['counts']['model']}`: {r['counts']['subjects']} subjects, {r['counts']['records']} records"],
        ["Event times", f"`{r['events']['model']}`: {r['events']['subjects']} subjects followed for "
                        f"{r['events']['follow_up']:g} h, {r['events']['censored']} right-censored"],
        ["Simulations", f"{r['simulation']['replicates']} replicates (seed {r['simulation']['seed']}) per check"],
        ["Values compared with the oracle", f"{sum(c['compared'] for c in r['checks']):,} across {len(r['checks'])} checks"],
        [f"Disagreements beyond a relative {r['tolerance']:.0e}",
         str(sum(c["mismatch_count"] for c in r["checks"]))],
        ["Requests refused by name", f"{sum(x['refused'] and x['phrase_found'] for x in r['refusals'])} of {len(r['refusals'])}"],
        ["MANTRA revision", describe(r)],
    ]
    summary = table(["", ""], ["---", "---"], rows)
    rows = [[f"`{c['name']}`", "Kaplan-Meier" if c["kind"] == "survival" else "categorical", c["description"],
             ", ".join(c["strata"]), f"{c['compared']:,}", str(c["mismatch_count"]),
             f"{c['outside_interval']} of {c['statistics']}"] for c in r["checks"]]
    checks = table(["Check", "Kind", "What", "Strata", "Values compared", "Disagreements",
                    "Observed outside the 90% interval"],
                   ["---", "---", "---", "---", "---:", "---:", "---:"], rows)
    rows = [[x["case"], "yes" if x["refused"] and x["phrase_found"] else "**no**", x["message"].replace("|", "\\|")]
            for x in r["refusals"]]
    refusals = table(["Request", "Refused by name", "Message"], ["---", "---", "---"], rows)
    lines = []
    for c in r["checks"]:
        lines.append(f"**{c['description']}** (`{c['name']}`)")
        lines.append("")
        lines.append(f"![{c['description']}]({c['figure']})")
        lines.append("")
    return {"discrete_summary": summary, "discrete_checks": checks, "discrete_refusals": refusals,
            "discrete_gallery": "\n".join(lines).rstrip() + "\n"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / "validation" / "vpc"
    report = json.loads((layer / "reports" / "vpc.json").read_text())
    blocks = {
        "summary": summary_block(report),
        "checks": checks_block(report),
        "gallery": gallery_block(report),
        "binless": binless_block(report),
        "r_comparison": r_block(root),
        **discrete_blocks(root),
    }
    if args.check:
        check_readme_blocks(layer, "full", blocks, TITLE, "vpc-evidence", "render_vpc.py")
    else:
        splice_readme_blocks(layer, "full", blocks, TITLE, "vpc-evidence")


if __name__ == "__main__":
    main()
