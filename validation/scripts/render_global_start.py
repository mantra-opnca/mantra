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

TITLE = "Population searches: gage, cma-es and multistart (issue #306)"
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
            "—" if arm["optimizer"] == "multistart" else str(arm["basins"]),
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
        "basins are polished by `rtr`. `multistart` scores the package start and eight Sobol' "
        "points in the same box and fits each by `rtr`; it builds no basin inventory.\n\n"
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
    return table(["Search (S3: 120 candidates, unpolished; multistart: 5 starts, each fitted)", "Threads", "Result and archive bitwise equal",
                  "SHA-256 (prefix)"], ["---", "---", "---", "---"], rows)


def figure_block(mode):
    return f"![The population searches' study](assets/{asset_name('global-start', 'svg', mode)})"


PILOT_ARMS = {"direct": "direct `rtr`", "sobol_multistart": "Sobol' multistart", "gage_full": "`gage`",
              "cma_ipop": "`cma-es`"}


def pilot_block(pilot):
    """The visual pilot (full tier only): one development start per fixture, four arms, two boxes."""
    if pilot is None:
        return "Not run: `just global-start-pilot` writes `reports/comparison_pilot.json`."
    rows = []
    for name, fixture in pilot["fixtures"].items():
        for scenario in ("near", "wide"):
            entry = fixture["scenarios"][scenario]
            for arm in entry["arms"]:
                r = arm["result"]
                bands = arm["bands"] or {}
                failed = bands.get("failed_subject_simulations")
                # The check refuses a simulation that failed as a whole and says so.
                if failed is None and "failed" in bands:
                    failed = "all (no check)"
                rows.append([f"`{name}`", scenario, PILOT_ARMS[arm["arm"]], number(r.get("gap")), number(r.get("success")),
                             number(r.get("converged")), f"{r.get('work', 0):,}", f"{r.get('wall_seconds', 0):.1f}",
                             "—" if failed is None else str(failed)])
    summary = []
    for scenario in ("near", "wide"):
        for arm in PILOT_ARMS:
            results = [a["result"] for f in pilot["fixtures"].values() for a in f["scenarios"][scenario]["arms"]
                       if a["arm"] == arm]
            summary.append([scenario, PILOT_ARMS[arm], f"{sum(bool(r.get('success')) for r in results)} of {len(results)}",
                            f"{sum(r.get('work', 0) for r in results):,}",
                            f"{sum(r.get('wall_seconds', 0) for r in results) / 60:.1f}"])
    figures = "\n\n".join(f"![{name} ({scenario}): data and simulations from each fitted model]"
                           f"(assets/global-start-pilot-{name}-{scenario}.svg)"
                           for name in pilot["fixtures"] for scenario in ("near", "wide"))
    return (f"The pilot was computed at {describe(pilot)}, from development start {pilot['development_start']} "
            "(never a held-out start). A success is a converged fit within 0.01 of the reference.\n\n"
            + table(["Box", "Arm", "Successes", "Work, all fixtures (calls)", "Wall, all fixtures (min)"],
                    ["---", "---", "---:", "---:", "---:"], summary)
            + "\n\n"
            + table(["Fixture", "Box", "Arm", "Objective above the reference", "Success", "Converged",
                     "Work (calls)", "Wall (s)", "Failed subject simulations (of 100 replicates)"],
                    ["---", "---", "---", "---:", "---", "---", "---:", "---:", "---:"], rows)
            + "\n\n" + figures)


WIDE_ARMS = {"direct": "direct `rtr`", "multistart": "`multistart`", "gage_full": "`gage`", "cma_ipop": "`cma-es`"}


def wide_block(analysis, calibration):
    """Amendment 4's wide-box confirmation (full tier only): the budgets, the pooled decision and
    each fixture's rates."""
    if analysis is None or "wide" not in analysis or calibration is None:
        return "Not run: `just global-start-wide` writes `reports/comparison.json`."
    wide = analysis["wide"]
    budgets = [[f"`{name}`", f"{entry['target_work']:,.0f}",
                *(f"{entry['budgets'][arm]['budget']:,} (first {entry['budgets'][arm]['first_budget']:,})"
                  for arm in ("gage_full", "cma_ipop"))]
               for name, entry in calibration.items() if isinstance(entry, dict) and "budgets" in entry]
    pooled = []
    for arm in ("gage_full", "cma_ipop", "direct"):
        row = wide["pooled"][arm]
        paired = row["paired"]
        pooled.append([WIDE_ARMS[arm], f"{row['successes']} of {paired['n']}",
                       f"{row['multistart_successes']} of {paired['n']}",
                       f"{paired['only_candidate']} / {paired['only_control']}",
                       f"{100 * paired['difference']:+.1f}",
                       f"[{100 * paired['interval'][0]:+.1f}, {100 * paired['interval'][1]:+.1f}]",
                       number(row["median_work_ratio"], 3),
                       "—" if row["passes"] is None else ("yes" if row["passes"] else "no")])
    per_fixture = [[f"`{row['fixture']}`", WIDE_ARMS[row["arm"]], f"{row['successes']} of {row['runs']}",
                    f"[{100 * row['interval'][0]:.0f}, {100 * row['interval'][1]:.0f}]",
                    f"{row['median_work']:,.0f}", number(row["work_ratio_to_multistart"], 3),
                    f"{row['median_wall_seconds']:.1f}", str(row["failed_runs"])]
                   for row in wide["arms"]]
    statement = analysis["recommendation"]["statement"]
    partial = ", ".join(f"`{box}`" for box in wide["partial_boxes"]) or "none"
    return (f"The confirmation was computed at {describe(analysis)}. Of {wide['planned_boxes']} planned held-out "
            f"boxes, {wide['boxes']} ran in every arm; partly run: {partial}; the rest were not run "
            f"(`PROTOCOL.md`, deviation 1). Decision: {statement}.\n\n"
            "Budgets, set on the development box (multistart's work there is the target):\n\n"
            + table(["Fixture", "Multistart's work (calls)", "`gage` candidates", "`cma-es` candidates"],
                    ["---", "---:", "---:", "---:"], budgets)
            + "\n\nPooled over every box, each arm against `multistart` on the same box (Newcombe's "
            "method-10 interval of the paired difference, in percentage points):\n\n"
            + table(["Arm", "Successes", "Multistart's", "Boxes only it / only multistart solved",
                     "Difference (points)", "95% interval", "Median work / multistart's", "Passes"],
                    ["---", "---:", "---:", "---:", "---:", "---", "---:", "---"], pooled)
            + "\n\nPer fixture (Wilson 95% interval of the success rate, in percent):\n\n"
            + table(["Fixture", "Arm", "Successes", "Interval (%)", "Median work (calls)",
                     "Work / multistart's", "Median wall (s)", "Runs that failed outright"],
                    ["---", "---", "---:", "---", "---:", "---:", "---:", "---:"], per_fixture)
            + "\n\n![Wide-box confirmation: success per fixture and arm, and work per box](assets/global-start-wide.svg)")


REASONS = {
    "not_a_plain_individual": "not exactly one individual parameter reads it as `fixed(P)` (read by {readers})",
    "read_elsewhere": "read in {count} {places} outside one endpoint's output, such as `{first}`",
    "not_a_scaled_output": "the endpoint's output is not a quotient or product by it",
    "no_closed_form_profile": "the endpoint's likelihood admits no closed-form profile",
}


def prover_block(prover):
    """Stage 6's prover over every protocol fixture (full tier only): which structural parameters it
    proves a pure output scale, and why it refuses the rest."""
    if prover is None:
        return "Not run: `just global-start-prover` writes `reports/scale_separation.json`."
    rows = []
    for name, entry in prover["fixtures"].items():
        for parameter, verdict in entry["parameters"].items():
            if "proven" in verdict:
                proof = verdict["proven"]
                rows.append([f"`{name}`", f"`{parameter}`", "proven",
                             f"`{proof['output']}` of `{proof['endpoint']}` is a {proof['form']} by "
                             f"`{proof['individual']}`; {proof['profile']} profile"])
                continue
            reason = verdict["refused"]
            places = reason.get("places", [])
            text = REASONS[reason["kind"]].format(
                readers=", ".join(f"`{r}`" for r in reason.get("readers", [])),
                count=len(places), places="place" if len(places) == 1 else "places",
                first=places[0] if places else "")
            rows.append([f"`{name}`", f"`{parameter}`", "refused", text])
    proven = sum(entry["proven"] for entry in prover["fixtures"].values())
    total = sum(len(entry["parameters"]) for entry in prover["fixtures"].values())
    return (f"The prover ran at {describe(prover)}: {proven} of {total} structural parameters over "
            f"{len(prover['fixtures'])} fixtures {'is' if proven == 1 else 'are'} proven a pure output scale.\n\n"
            + table(["Fixture", "Parameter", "Verdict", "Why"], ["---", "---", "---", "---"], rows))


def blocks(study, oracle, mode, pilot=None, analysis=None, calibration=None, prover=None):
    extra = ({"pilot": pilot_block(pilot), "wide": wide_block(analysis, calibration),
              "prover": prover_block(prover)} if mode == "full" else {})
    return {**extra, 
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
    pilot_path = layer / "reports" / "comparison_pilot.json"
    pilot = json.loads(pilot_path.read_text()) if args.mode == "full" and pilot_path.exists() else None
    loaded = {}
    for key, name in (("analysis", "comparison.json"), ("calibration", "comparison_wide_calibration.json"),
                      ("prover", "scale_separation.json")):
        source = layer / "reports" / name
        loaded[key] = json.loads(source.read_text()) if args.mode == "full" and source.exists() else None
    path, text = rendered_readme(layer, args.mode, blocks(study, oracle, args.mode, pilot, **loaded), TITLE,
                                 FULL_RECIPE)
    if args.check:
        if not path.exists() or path.read_text() != text:
            raise SystemExit(f"{path} is out of date; run python3 validation/scripts/render_global_start.py "
                             f". --mode {args.mode}")
        return
    path.write_bytes(text.encode())


if __name__ == "__main__":
    main()
