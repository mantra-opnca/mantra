#!/usr/bin/env python3
"""Render the population searches' study (issue #306) into its README.

Full tier: the generated blocks of the hand-written `validation/global_start/README.md`. Smoke tier:
`README.smoke.md`, the same blocks under the smoke notice. `--check` writes nothing and fails when
the page differs from what the reports render.

    python3 validation/scripts/render_global_start.py [ROOT] --mode smoke|full [--check]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from evidence_tier import add_mode_argument, asset_name, rendered_readme, report_path  # noqa: E402
from render_parallel_readmes import table  # noqa: E402

TITLE = "Population searches: gage and cma-es (issue #306)"
FULL_RECIPE = "global-start-full"


def number(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if value == 0:
        return "0"
    magnitude = abs(value)
    if 1e-3 <= magnitude < 1e5:
        return f"{value:.{digits}g}"
    return f"{value:.{digits - 1}e}"


def oracle_block(oracle):
    rows = [[f"`{kind}`", str(count)] for kind, count in oracle["checks"].items()]
    deviations = table(
        ["Quantity", "Largest deviation from the independent recomputation"],
        ["---", "---:"],
        [[f"`{k}`", number(v, 3)] for k, v in oracle["largest_deviation"].items()],
    )
    verdict = (
        f"The NumPy oracle re-derived every recorded update of {len(oracle['cases'])} searches "
        f"({sum(c['candidates'] for c in oracle['cases'])} candidates): "
        f"{sum(oracle['checks'].values())} checks, {len(oracle['failures'])} failed. "
        f"Computed at {describe(oracle)}."
    )
    return (
        verdict + "\n\n"
        + table(["Check", "Count"], ["---", "---:"], rows) + "\n\n" + deviations
    )


def analytic_block(study):
    rows = []
    for row in study["analytic"]:
        runs = row["runs"]
        rows.append([
            f"`{row['surface']}`",
            f"`{row['algorithm']}`",
            str(row["budget"]),
            str(len(runs)),
            f"{row['mean_minima_found']:.2f} of {row['known_minima']}",
            f"{row['runs_finding_every_minimum']} / {len(runs)}",
            f"{row['runs_finding_the_global_minimum']} / {len(runs)}",
            number(min(r["best"] for r in runs)),
            number(max(r["best"] for r in runs)),
            ", ".join(sorted({r["stop"] for r in runs})),
        ])
    return table(
        ["Surface", "Algorithm", "Budget", "Runs", "Known minima in the inventory (mean)",
         "Runs holding every minimum", "Runs reaching a global minimum (value <= 0.05)",
         "Best value (min)", "Best value (max)", "Stops"],
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---"],
        rows,
    )


def s3_block(study):
    s3 = study["s3"]
    rows = []
    for arm in s3["arms"]:
        twins = sorted({"KA > KE" if p["KA"] > p["KE"] else "KA < KE"
                        for p in arm["polished"] if p["converged"]})
        rows.append([
            f"`{arm['optimizer']}`",
            str(arm["evaluated"]),
            number(arm["search_best"], 7),
            f"`{arm['search_stop']}`",
            str(arm["basins"]),
            str(len(arm["polished"])),
            number(arm["objective"], 10),
            "yes" if arm["converged"] else "no",
            "yes" if arm["reaches_reference"] else "**no**",
            ", ".join(twins) or "—",
            str(arm["alternative_optima"]),
            str(arm["same_optimum"]),
        ])
    return (
        f"Reference minimum {s3['reference_objective']} (`validation/uncertainty_failure`). "
        "Each search ranks by `LaplaceContinuous` over all six coordinates, and its two best "
        "basins are polished by `rtr`.\n\n"
        + table(
            ["Search", "Candidates", "Search's best", "Search stop", "Basins", "Polished",
             "Fit objective", "Converged", "Reaches the reference", "Twins reached",
             "Alternative optima", "Same optimum"],
            ["---", "---:", "---:", "---", "---:", "---:", "---:", "---", "---", "---", "---:", "---:"],
            rows,
        )
    )


def unpolished_block(study):
    s3 = study["s3"]
    rows = [[f"`{arm['optimizer']}`", str(arm["evaluated"]), number(arm["objective"], 7),
             number(arm["gap_to_reference"], 4), f"`{arm['stop']}`", "yes" if arm["converged"] else "no",
             str(arm["local_iterations"]), number(arm["KA"]), number(arm["KE"]),
             number(arm["nearest_twin_log_distance"], 3)]
            for arm in s3["unpolished"]]
    return (
        "The same searches with no polish: the result is the search's best candidate, and no local "
        "optimizer runs on it.\n\n"
        + table(["Search", "Candidates", "Fit objective", "Above the reference", "Stop", "Converged",
                 "Local iterations", "KA", "KE", "Log distance to the nearer twin"],
                ["---", "---:", "---:", "---:", "---", "---", "---:", "---:", "---:", "---:"], rows)
    )


def threads_block(study):
    rows = [[f"`{row['optimizer']}`", " vs ".join(str(t) for t in row["threads"]),
             "yes" if row["identical"] else "**no**", f"`{row['sha256'][:16]}`"]
            for row in study["thread_invariance"]]
    return table(["Search (S3, 120 candidates)", "Threads", "Result and archive bitwise equal",
                  "SHA-256 (prefix)"], ["---", "---", "---", "---"], rows)


def figure_block(mode):
    return f"![The population searches' study](assets/{asset_name('global-start', 'svg', mode)})"


def blocks(study, oracle, mode):
    return {
        "provenance": f"The study was computed at {describe(study)} (`{mode}` tier).",
        "figure": figure_block(mode),
        "oracle": oracle_block(oracle),
        "analytic": analytic_block(study),
        "s3": s3_block(study),
        "unpolished": unpolished_block(study),
        "threads": threads_block(study),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    add_mode_argument(parser)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation" / "global_start"
    study = json.loads(report_path(layer / "reports", "study", args.mode).read_text())
    oracle = json.loads(report_path(layer / "reports", "oracle", args.mode).read_text())
    path, text = rendered_readme(layer, args.mode, blocks(study, oracle, args.mode), TITLE, FULL_RECIPE)
    if args.check:
        if not path.exists() or path.read_text() != text:
            raise SystemExit(f"{path} is out of date; run python3 validation/scripts/render_global_start.py "
                             f". --mode {args.mode}")
        return
    path.write_bytes(text.encode())


if __name__ == "__main__":
    main()
