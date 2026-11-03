"""Renders validation/plotsets/README.md's tables from reports/plotsets.json.

`--check` writes nothing and fails when the page is out of date.

    python3 validation/scripts/render_plotsets.py [ROOT] [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import check_readme_blocks, splice_readme_blocks  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Plotsets and figures (issue #87)"


def yes(value):
    return "yes" if value else "no"


def summary_block(report):
    r = report["rendering"]
    reproduction = report["reproduction"]
    tampering = report["tampering"]
    rows = [
        ["Fit", f"`{report['fit']}`, simulated {report['replicates']} times (seed {report['seed']}) at 1 and at 4 threads"],
        ["Plotset", f"`{report['plotset']}`: {r['plots']} plots"],
        ["First rendering", f"{r['written']} figures written, {r['failed']} failed"],
        ["Second rendering, nothing changed", f"{r['unchanged_on_second_rendering']} unchanged, {r['written_on_second_rendering']} written"],
        ["Exports drawn again to the same bytes", f"{reproduction['identical']} / {reproduction['exports_drawn_again']} ({reproduction['figures']} figures)"],
        ["Tamperings found", f"{sum(1 for t in tampering if not t['figure_valid'] and not t['project_valid'])} / {len(tampering)}"],
        ["Requests refused by name", f"{sum(1 for x in report['refusals'] if x['refused'])} / {len(report['refusals'])}"],
        ["MANTRA revision", describe(report)],
    ]
    return table(["", ""], ["---", "---"], rows)


def rendering_block(report):
    rows = []
    for row in report["rendering"]["rows"]:
        rows.append([
            f"`{row['plot']}`",
            f"`{row['builder']}`",
            ", ".join(row["source_rules"]) + (f" ({row['sources']} runs)" if row["sources"] > 1 else ""),
            f"`{row['check']}`" if row["check"] else "",
            ", ".join(f"`{d}`" for d in row["documents"]),
            ", ".join(row["formats"]),
            row["size"],
            str(row["theme_patches"]),
        ])
    return table(
        ["Plot", "Builder", "Source rules", "Check", "Documents", "Formats", "Page", "Theme patches over the record"],
        ["---", "---", "---", "---", "---", "---", "---", "---:"],
        rows,
    ) + (
        f"\n\nThe plotset's theme names the record `house` by ref; it was pinned to the record's id when "
        f"the plotset was recorded: {yes(report['rendering']['theme_pinned_to_record'])}. The `latest` rule "
        f"resolved to the fit's attempt: {yes(report['latest_rule_resolved_to_the_fit'])}.\n"
    )


def threads_block(report):
    t = report["threads"]
    rows = [
        ["The simulation reports, but the threads each records", "identical", yes(t["simulation_reports_identical_but_their_threads"])],
        ["The checks' summaries, but the simulation each names", "identical", yes(t["summaries_identical_but_their_sources"])],
        ["The checks' summaries' sources", "differ", yes(t["summaries_differ_only_in_sources"])],
        ["The figures, but their provenance", "identical", yes(t["figures_identical_but_their_provenance"])],
    ]
    recorded = " and ".join(str(n) for n in t["simulation_threads_recorded"])
    return table(["Compared (1 thread against 4)", "Expected", "Holds"], ["---", "---", "---"], rows) + (
        f"\n\nThe simulation reports record the threads they were given ({recorded}).\n"
    )


def lifecycle_block(report):
    rows = []
    for row in report["lifecycle"]:
        if row["outcome"] == "recorded":
            rows.append([row["move"], "recorded", "supersedes the figure it moved" if row["supersedes_the_last"] else "does not supersede it"])
        else:
            rows.append([row["move"], "refused", row["message"]])
    marks = [[state, m["watermark"] or "none", yes(m["footer_status"])] for state, m in report["marks"].items()]
    return table(["Move", "Outcome", "Detail"], ["---", "---", "---"], rows) + "\n\n" + table(
        ["State", "Watermark", "Footer prints the state"], ["---", "---", "---"], marks
    )


def footer_block(report):
    return table(["Default or override", "Holds"], ["---", "---"], [[r["check"], yes(r["holds"])] for r in report["footer"]])


def resolution_block(report):
    return table(
        ["Given", "Resolved by", "To the figure"],
        ["---", "---", "---"],
        [[r["case"], f"`{r['by']}`", yes(r["resolved"])] for r in report["resolution"]],
    )


def tampering_block(report):
    rows = []
    for t in report["tampering"]:
        rows.append([t["tamper"], ", ".join(f"`{c}`" for c in t["failed_checks"]), yes(not t["figure_valid"]), yes(not t["project_valid"])])
    return table(
        ["Tampered", "Checks that fail (`verify-figure`)", "Figure refused", "Project refused (`project verify`)"],
        ["---", "---", "---", "---"],
        rows,
    )


def relocation_block(report):
    c = report["collection"]
    rows = [[r["case"], str(r["figures"]), yes(r["valid"])] for r in report["relocation"]]
    text = table(["Project", "Figures verified", "All verify"], ["---", "---:", "---"], rows)
    gc = [
        ["Runs kept because a figure read them", str(c["runs_reached_by_figures"])],
        ["Runs no root reaches", str(c["unreached_runs"])],
        ["Objects the figures name", str(c["figure_objects"])],
        ["Of those, listed for removal", str(c["figure_objects_orphaned"])],
    ]
    return text + "\n\nGarbage collection (a dry run) over the same project:\n\n" + table(["", ""], ["---", "---:"], gc)


def starter_block(report):
    s = report["starter"]
    return (
        f"Plots: {', '.join(f'`{p}`' for p in s['plots'])}. Rendered: {s['written']} written, "
        f"{s['unchanged']} unchanged, {s['failed']} failed.\n"
    )


def refusals_block(report):
    return table(
        ["Request", "Refused", "Problems named"],
        ["---", "---", "---"],
        [[r["case"], yes(r["refused"]), "<br>".join(r["problems"])] for r in report["refusals"]],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    layer = root / "validation" / "plotsets"
    report = json.loads((layer / "reports" / "plotsets.json").read_text())
    blocks = {
        "summary": summary_block(report),
        "rendering": rendering_block(report),
        "threads": threads_block(report),
        "lifecycle": lifecycle_block(report),
        "footer": footer_block(report),
        "resolution": resolution_block(report),
        "tampering": tampering_block(report),
        "relocation": relocation_block(report),
        "starter": starter_block(report),
        "refusals": refusals_block(report),
    }
    if args.check:
        check_readme_blocks(layer, "full", blocks, TITLE, "plotsets-evidence", "render_plotsets.py")
    else:
        splice_readme_blocks(layer, "full", blocks, TITLE, "plotsets-evidence")


if __name__ == "__main__":
    main()
