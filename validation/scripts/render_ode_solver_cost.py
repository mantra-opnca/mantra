#!/usr/bin/env python3
"""Render `validation/ode_solver_cost/README.md` from its report (issue #437), and fail where a
stage changed a result: every gated arm must give the baseline's output bytes at every stage, and
the lane loop's fit must be the fit with no lanes apart from its lane counts. `--check` writes
nothing and fails when the page is out of date.

    python3 validation/scripts/render_ode_solver_cost.py [ROOT] [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from ode_solver_cost import CASES, DECLARED, FERX_PAIRS, GATED, INTEGRATOR, OPTIMIZERS, OWN_BACKEND  # noqa: E402
from readme_blocks import table  # noqa: E402

TITLE = "The cost of an integrated generic_ode fit (issue #437)"
RECIPE = "ode-solver-cost"


def fail(message):
    raise SystemExit(f"validation/ode_solver_cost: {message}")


def key(row):
    return (row["realization"], row["case"], row["optimizer"])


def gate(report):
    """Every gated arm gives the baseline's bytes (a refusal the baseline's refusal) at every stage,
    and the lane loop's fits are the fits with no lanes apart from the lane counts."""
    first = {key(r): r for r in report["stages"][0]["result"]["arms"]}
    for stage in report["stages"]:
        for row in stage["result"]["arms"]:
            base = first.get(key(row))
            if base is None:
                fail(f"{stage['label']}: {key(row)} has no baseline arm")
            if ("failed" in row) != ("failed" in base):
                fail(f"{stage['label']}: {key(row)} failed where the baseline did not, or the reverse")
            if "failed" not in row and row["output_sha256"] != base["output_sha256"]:
                fail(f"{stage['label']}: {key(row)} gave other output bytes than the baseline")
    lanes = report["stages"][-1]["result"].get("lanes", [])
    for case in CASES:
        rows = [r for r in lanes if r["case"] == case]
        if any("failed" in r for r in rows):
            fail(f"lanes {case}: a fit failed")
        if len({r["result_without_lane_counts_sha256"] for r in rows}) != 1:
            fail(f"lanes {case}: the fits differ apart from their lane counts")


def provenance(report):
    ferx = report["ferx"]
    return (f"Run at `{(report.get('head') or 'unknown')[:8]}`"
            + (" on a modified tree" if report.get("working_tree_dirty") else "")
            + f", every stage on {report['threads']} thread in one sitting on {report['host']} "
            f"(load average {report['load_average_at_start'][0]:.2f} at the start). FeRx is "
            f"`{ferx['harness']}` on {ferx['model']}, one thread, timed in the same sitting at "
            + " and at ".join(dict.fromkeys(f"{r['ode_tolerance']} ({r['tolerance']})" for r in ferx["rows"])) + ".")


def stages_block(report):
    rows = [[s["label"], f"`{s['revision'][:8]}`", s["change"]] for s in report["stages"]]
    return table(["stage", "commit", "change"], ["---", "---", "---"], rows)


def arm(stage, realization, case, optimizer):
    return next(r for r in stage["result"]["arms"]
                if r["realization"] == realization and r["case"] == case and r["optimizer"] == optimizer)


def ferx_wall(report, case, optimizer, tolerance):
    """FeRx's comparable optimizer at `tolerance`, where it is comparable: never against an
    integrated case FeRx does not integrate."""
    pair = FERX_PAIRS.get(optimizer)
    return next((r for r in report["ferx"]["rows"] if r["case"] == case and r["optimizer"] == pair
                 and r["tolerance"] == tolerance), None)


def label(case):
    return f"`{case}`" + (" (integrator)" if case in INTEGRATOR else "")


def ms(row):
    return "refused" if "failed" in row else f"{row['wall_seconds'] * 1000:.1f}"


def cost_block(report):
    stages = report["stages"]
    rows = []
    for realization in GATED:
        for case in CASES:
            for optimizer in OPTIMIZERS:
                cells = [f"`{realization}`", label(case), f"`{optimizer}`"]
                cells += [ms(arm(s, realization, case, optimizer)) for s in stages]
                last = arm(stages[-1], realization, case, optimizer)
                cells.append("" if "failed" in last else str(last["iterations"]))
                rows.append(cells)
    head = ["realization", "case", "optimizer", *[f"{s['label']}: ms" for s in stages], "iterations"]
    return table(head, ["---", "---", "---"] + ["---:"] * (len(head) - 3), rows)


def declared(stage, realization, tolerance, case, optimizer):
    return next((r for r in stage["result"].get("declared", []) if r["realization"] == realization
                 and r["tolerance"] == tolerance and r["case"] == case and r["optimizer"] == optimizer), None)


def declared_block(report):
    last = report["stages"][-1]
    realizations = ["default", *DECLARED]
    rows, refusals = [], {}
    for tolerance in ("default", "ferx"):
        for case in CASES:
            for optimizer in OPTIMIZERS:
                base = arm(last, "default", case, optimizer)
                cells = [tolerance, label(case), f"`{optimizer}`"]
                for realization in realizations:
                    row = (base if realization == "default" and tolerance == "default"
                           else declared(last, realization, tolerance, case, optimizer))
                    if row is None:
                        cells.append("")
                    elif "failed" in row:
                        cells.append("refused")
                        refusals.setdefault(realization, row["failed"])
                    else:
                        cells.append(f"{row['wall_seconds'] * 1000:.1f} ({row['iterations']} it, "
                                     f"{row['objective'] - base['objective']:+.1e})")
                ferx = None if case in INTEGRATOR else ferx_wall(report, case, optimizer, tolerance)
                cells.append("" if ferx is None else f"{ferx['wall_seconds'] * 1000:.1f}")
                rows.append(cells)
    head = ["tolerance", "case", "optimizer", *[f"`{r}`: ms (iterations, objective - default's)" for r in realizations],
            "FeRx ms"]
    text = table(head, ["---", "---", "---"] + ["---:"] * (len(head) - 3), rows)
    if refusals:
        text += "\n\nRefused by name, before any evaluation: " + "; ".join(
            f"`{realization}` ({message.replace('`', '').replace('|', '/')})"
            for realization, message in refusals.items()) + "."
    return text


def ladder_block(report):
    rows = report["stages"][-1]["result"].get("ladder", [])
    tightest = {r["optimizer"]: r for r in rows if r["rtol"] == min(x["rtol"] for x in rows)}
    out = []
    for row in rows:
        if "failed" in row:
            out.append([f"{row['rtol']:g}", f"`{row['optimizer']}`", "refused", "", ""])
            continue
        out.append([f"{row['rtol']:g}", f"`{row['optimizer']}`", f"{row['wall_seconds'] * 1000:.1f}",
                    str(row["iterations"]), f"{row['objective'] - tightest[row['optimizer']]['objective']:+.1e}"])
    return table(["relative tolerance", "optimizer", "ms", "iterations", "objective - tightest's (nats)"],
                 ["---:", "---", "---:", "---:", "---:"], out)


def own_backend_block(report):
    rows = report["stages"][-1]["result"].get("own_backend", [])
    out = []
    for row in rows:
        ferx = ferx_wall(report, row["case"], row["optimizer"], "default")
        out.append([f"`{row['realization']}`", f"`{row['optimizer']}`", ms(row),
                    "" if "failed" in row else str(row["iterations"]),
                    "" if ferx is None else f"{ferx['wall_seconds'] * 1000:.1f} ({ferx['iterations']} it)",
                    "" if ferx is None or "failed" in row else f"{row['wall_seconds'] / ferx['wall_seconds']:.2f}"])
    text = table(["realization", "optimizer", "ms", "iterations", "FeRx ms", "MANTRA / FeRx"],
                 ["---", "---", "---:", "---:", "---:", "---:"], out)
    case = OWN_BACKEND["case"]
    by = {r["tolerance"]: r for r in report["ferx"]["rows"] if r["case"] == case and r["optimizer"] == "nlopt_lbfgs"}
    if len(by) == 2:
        text += (f"\n\nFeRx's `nlopt_lbfgs` on `{case}` takes {by['default']['wall_seconds'] * 1000:.1f} ms at "
                 f"{by['default']['ode_tolerance']} and {by['ferx']['wall_seconds'] * 1000:.1f} ms at "
                 f"{by['ferx']['ode_tolerance']}, "
                 + (f"with the same objective to the bit at both ({by['default']['objective']!r})"
                    if by['default']['objective'] == by['ferx']['objective'] else
                    f"with objectives {by['default']['objective']!r} and {by['ferx']['objective']!r}")
                 + f". FeRx does not integrate this case: its `ode_method = auto` "
                 f"resolves to its exact linear route for an affine `[odes]` program (ferx-core f636379, "
                 f"`OdeSpec::effective_solver_opts`), a degree-13 Pade matrix exponential with an error at "
                 f"roundoff (`crates/ferx-model/src/ode/linear.rs`), which is MANTRA's own backend for it.")
    return text


def lanes_block(report):
    rows = []
    for row in report["stages"][-1]["result"].get("lanes", []):
        rows.append([label(row["case"]), str(row["lanes"]), ms(row), str(row.get("iterations", "")),
                     str(row.get("passes_in_lanes", ""))])
    return table(["case", "lanes", "ms", "iterations", "node passes in lanes"],
                 ["---", "---:", "---:", "---:", "---:"], rows)


def bits_block(report):
    count = len(report["stages"][0]["result"]["arms"])
    return (f"Every stage gives each of the {count} gated arms the baseline's output bytes (the fit's whole "
            f"JSON result, hashed), which this page's renderer checks, and every repeat of an arm gave the "
            f"same bytes as its first run. The lane loop's fits are the fits with no lanes apart from their "
            f"lane counts, also checked here.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    layer = Path(args.root) / "validation/ode_solver_cost"
    path = layer / "reports" / "ode_solver_cost.json"
    if path.is_file():
        report = json.loads(path.read_text())
        gate(report)
        blocks = {"provenance": provenance(report), "stages": stages_block(report), "cost": cost_block(report),
                  "declared": declared_block(report), "ladder": ladder_block(report),
                  "lanes": lanes_block(report), "own_backend": own_backend_block(report), "bits": bits_block(report)}
    else:
        not_run = f"The study has not run (`just on-demand {RECIPE}`)."
        blocks = {name: not_run for name in ("provenance", "stages", "cost", "declared", "ladder", "lanes",
                                             "own_backend", "bits")}
    if args.check:
        evidence_tier.check_readme_blocks(layer, "full", blocks, TITLE, RECIPE, "render_ode_solver_cost.py")
    else:
        print(evidence_tier.splice_readme_blocks(layer, "full", blocks, TITLE, RECIPE))


if __name__ == "__main__":
    main()
