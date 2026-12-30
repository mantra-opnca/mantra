#!/usr/bin/env python3
"""Render `validation/contracted_adjoint_width/README.md`'s tables from
`reports/contracted_adjoint_width.json` (issue #502), and hold the report to what the page's prose
states. `--check` writes nothing and fails when the page is out of date. `--preview` prints the
blocks of `target/contracted_adjoint_width_preview.json`.

    python3 validation/scripts/render_contracted_adjoint_width.py [ROOT] [--check | --preview]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence_provenance import describe  # noqa: E402
from readme_blocks import render, table  # noqa: E402

COMMAND = "python3 validation/scripts/render_contracted_adjoint_width.py"
NAMES = {"contracted:tsit45_jet": "contracted, tsit45_jet", "contracted:vern7_jet": "contracted, vern7_jet",
         "network_forward:tsit45_jet": "network-forward, tsit45_jet",
         "network_forward:vern7_jet": "network-forward, vern7_jet", "direct:tsit45_jet": "direct, tsit45_jet"}


def by_route(cell):
    return {row["route"]: row for row in cell["routes"]}


def seconds(row):
    if row is None:
        return "not run"
    if "median_seconds" in row:
        mark = "" if row.get("rounds") != "one pass" else " (one pass)"
        return f"{1e3 * row['median_seconds']:.3g}{mark}"
    return row.get("budget_stop") or f"failed: {row.get('error', 'no message')[:60]}"


def cells_block(report, model):
    cells = [c for c in report["cells"] if c["model"] == model]
    routes = [r for r in NAMES if any(r in by_route(c) for c in cells)]
    rows = []
    for cell in cells:
        found = by_route(cell)
        ours = [found[r] for r in routes if r.startswith("contracted") and "peak_rss_bytes" in found.get(r, {})]
        theirs = [found[r] for r in routes if not r.startswith("contracted") and "peak_rss_bytes" in found.get(r, {})]
        gaps = [r["gap_to_same_stepper_forward"] for r in ours if "gap_to_same_stepper_forward" in r]
        rows.append([*([cell["weights"]] if model == "network" else []), cell.get("random_effects", cell["label"].split("q")[-1]),
                     cell["omega"], *(seconds(found.get(r)) for r in routes),
                     f"{cell['median_ratio']:.4f}" if "median_ratio" in cell else "no existing route ended",
                     f"{max(gaps):.1e}" if gaps else "not compared",
                     f"{max(r['peak_rss_bytes'] for r in ours) / 2**20:.0f}" if ours else "",
                     f"{max(r['peak_rss_bytes'] for r in theirs) / 2**20:.0f}" if theirs else ""])
    head = [*(["weights"] if model == "network" else []), "random effects", "Omega",
            *(f"{NAMES[r]} (ms)" for r in routes), "time ratio", "largest gap to the same stepper's forward route",
            "contracted peak memory (MiB)", "existing routes' peak memory (MiB)"]
    return table(head, ["---:"] * len(head), rows)


def stack_block(report):
    rows = [[q, f"{s['least_stack_kib']}" if s.get("ends_on_worker_stack") else "does not end",
             s["worker_stack_kib"]] for q, s in report["stack"].items()]
    return table(["random effects", "least thread stack one subject's pass ends on (KiB)", "a worker's stack (KiB)"],
                 ["---:"] * 3, rows)


def ended(fit):
    """How a fit ended, from its own record."""
    said = " ".join(fit.get("boundary_diagnostics", []))
    if fit["converged"]:
        return "converged"
    if "stopped at the point before the last step it accepted" in said:
        return "a subject's Laplace term was lost at an accepted step; ended at the point before it"
    if "accepted no step" in said:
        return "the line search accepted no step"
    return "its iterations"


def fits_block(report):
    cells = {c["label"]: c for c in report["cells"]}
    rows = []
    for q, fit in report["fits"].items():
        if "wall_seconds" not in fit or "iterations" not in fit:
            rows.append([q, fit.get("budget_stop") or f"failed: {fit.get('error', '')[:80]}", "", "", "", "", "", "", "", ""])
            continue
        tier = "w41" if report["preview"] else "w125"
        cell = cells.get(f"{tier} correlated q{q}")
        one = by_route(cell)["contracted:tsit45_jet"]["median_seconds"] if cell else None
        in_gradients = one * fit["evaluations"]["gradient"] if one else None
        rows.append([q, f"{fit['wall_seconds']:.1f}", f"{fit['processor_seconds']:.1f}", fit["iterations"],
                     fit["evaluations"]["objective"], fit["evaluations"]["gradient"],
                     f"{in_gradients:.1f} ({100 * in_gradients / fit['wall_seconds']:.0f}%)" if in_gradients else "",
                     f"{(fit.get('last_iteration') or {}).get('gradient_norm') or float('nan'):.2g}",
                     "yes" if any("nearly singular against the random-effect prior" in line
                                  for line in fit.get("boundary_diagnostics", [])) else "no",
                     ended(fit)])
    return table(["random effects", "wall (s)", "processor (s)", "iterations", "objective evaluations", "gradients",
                  "of which in gradients, from the cell above (s)", "gradient norm at the last iteration",
                  "a subject's conditional Hessian nearly singular at the end", "ended on"],
                 ["---:"] * 8 + [":---", ":---"], rows)


def build_block(report):
    build = report["build"]
    if "growth" not in build:
        return f"The build record is missing: {build.get('missing')}."
    before, after, growth = build["before"], build["after"], build["growth"]
    mib = lambda b: f"{b / 2**20:.1f}"  # noqa: E731
    rows = [
        ["binary, heavy profile (MiB)", mib(before["binary_bytes"]["heavy"]), mib(after["binary_bytes"]["heavy"]),
         f"{100 * growth['binary']['heavy']:+.2f}%", "at most +5%"],
        ["binary, release profile (MiB)", mib(before["binary_bytes"]["release"]), mib(after["binary_bytes"]["release"]),
         f"{100 * growth['binary']['release']:+.2f}%", "at most +5%"],
        ["engine rebuild, heavy (s, median of 3)", f"{before['engine_rebuild_seconds']:.1f}",
         f"{after['engine_rebuild_seconds']:.1f}", f"{100 * growth['engine_rebuild']:+.0f}%", "at most +25%"],
        ["binary rebuild, heavy (s, median of 3)", f"{before['binary_rebuild_seconds']['heavy']:.1f}",
         f"{after['binary_rebuild_seconds']['heavy']:.1f}", f"{100 * growth['binary_rebuild']['heavy']:+.0f}%", "none"],
        ["binary rebuild, release (s, once)", f"{before['binary_rebuild_seconds']['release']:.0f}",
         f"{after['binary_rebuild_seconds']['release']:.0f}", f"{100 * growth['binary_rebuild']['release']:+.0f}%", "none"],
    ]
    return table(["", "before", "after", "change", "cap"], [":---", "---:", "---:", "---:", ":---"], rows)


def recommendation_block(report):
    found = report["recommendation"]
    say = {True: "holds", False: "FAILS", None: "not measured"}
    rows = [[q, say[w["every_contracted_run_ended"]],
             f"{w['W1_worst_gap']:.1e} over {w['W1_cells_compared']} runs" if w["W1_worst_gap"] is not None else "none compared",
             say[w["W1_holds"]], say[w["ends_on_worker_stack"]], say[w["measured_parts_hold"]]]
            for q, w in found["by_width"].items()]
    existing = report["existing_widths"]
    load = report["load_average"]
    return (table(["random effects", "every contracted run within 600 s and 8 GiB", "W1, worst gap", "W1 within 1e-8",
                   "pass ends on a worker's stack", "all"], ["---:"] + [":---"] * 5, rows)
            + f"\n\nBuild caps: {say[found['build_caps_hold']]}. W5, the widths compiled before give the earlier "
              f"build's bytes: {say[existing.get('same_bytes')]} over {len(existing.get('rows', []))} runs.\n\n"
              f"Computed at {describe(report)} on {report['machine']['processor']} ({report['machine']['cores']} "
              f"cores), {report['threads']} threads, build profile `{report['build_profile']}`. The machine was "
              f"not idle: load average {load['before'][0]:.0f} before and {load['after'][0]:.0f} after.")


def deviations_block(report):
    return "\n".join(f"{i}. {text}" for i, text in enumerate(report["deviations"], 1))


def blocks(report):
    return {"recommendation": recommendation_block(report), "network": cells_block(report, "network"),
            "conventional": cells_block(report, "conventional"), "stack": stack_block(report),
            "fits": fits_block(report), "build": build_block(report), "deviations": deviations_block(report)}


def verify(report):
    """What the page's prose states, held to the report."""
    found = report["recommendation"]
    assert set(found["by_width"]) == {"7", "8", "12", "16"}, found["by_width"].keys()
    assert all(w["measured_parts_hold"] for w in found["by_width"].values()), "a width fails a measured part"
    assert found["build_caps_hold"] is True, "a build cap fails"
    assert found["W5_existing_widths_same_bytes"] is True, "an existing width moved"
    assert set(report["fits"]) == {"6", "8", "16"}, report["fits"].keys()
    for q, fit in report["fits"].items():
        # Every fit ends with a result, under the declared route and the declared option.
        assert fit.get("gradient_realization") == "contracted_adjoint", (q, fit)
        assert fit.get("declared_few_subjects"), f"the fit at {q} effects did not name its declaration"
        assert not fit["converged"], f"the page says no fit converged; the one at {q} effects did"
    # What the page says of the wide fits: each ends beside a nearly singular conditional Hessian.
    for q in ("8", "16"):
        assert any("nearly singular against the random-effect prior" in line
                   for line in report["fits"][q]["boundary_diagnostics"]), q
    assert "error" in report["fits_superseded"]["8"], "the page says the study's 8-effect fit ended in an error"
    for cell in report["cells"]:
        for row in cell["routes"]:
            if row["route"].startswith("contracted"):
                assert "one_pass_seconds" in row, (cell["label"], row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.preview:
        report = json.loads((args.root / "target/contracted_adjoint_width_preview.json").read_text())
        for name, body in blocks(report).items():
            print(f"## {name}\n\n{body}\n")
        return
    study = args.root / "validation/contracted_adjoint_width"
    report = json.loads((study / "reports/contracted_adjoint_width.json").read_text())
    # The whole fits were run again by themselves (`--fits`); the page shows those.
    again = json.loads((study / "reports/contracted_adjoint_width_fits.json").read_text())
    report["fits"], report["fits_superseded"] = again["fits"], again["superseded"]
    verify(report)
    render(study / "README.md", blocks(report), args.check, COMMAND)


if __name__ == "__main__":
    main()
