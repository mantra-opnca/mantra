#!/usr/bin/env python3
"""Render the per-fit solver study's tables into `validation/ode_solver_cost/README.md` (full) or
`README.smoke.md` from its report (issue #476). `--check` writes nothing and fails when the page is
out of date.

    uv run python3 validation/scripts/render_per_fit_solver.py --mode smoke|full [ROOT] [--check]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence_tier  # noqa: E402
from per_fit_solver import LAYER, STEM, label_of  # noqa: E402
from readme_blocks import table  # noqa: E402

TITLE = "One ODE solver chosen per fit (issue #476)"
RECIPE = "per-fit-solver"
DID = {"kept today's": "kept today's", "restarted": "restarted on today's", "no choice": "no choice",
       "failed": "failed"}


def text(message):
    return message.replace("`", "").replace("|", "/")


def ending(arm):
    if "failed" in arm:
        return "failed"
    return f"{arm['iterations']}{'' if arm['converged'] else ' (not converged)'}"


def provenance(report):
    repeats = sorted({len(r["today"]["walls"]) for r in report["rows"] if "walls" in r["today"]})
    return (f"Run at `{(report.get('head') or 'unknown')[:8]}`"
            + (" on a modified tree" if report.get("working_tree_dirty") else "")
            + f" on {report['host']} (load average {report['load_average_at_start'][0]:.0f} at the start: the machine "
            f"is shared, so only the ratio of two alternating arms is read), "
            f"{'/'.join(map(str, repeats))} repeats, one thread, {report['total_seconds'] / 60:.0f} minutes in all.")


def after_a_restart(worst):
    """The worst ratio of a stiff fit that restarted, or that none did: zero is no measurement."""
    return f"after a restart {worst:.2f}" if worst else "no stiff fit restarted"


def verdict_block(report):
    v, parts = report["verdict"], report["rule"]["parts"]
    word = lambda passes: "pass" if passes else "**fail**"  # noqa: E731
    a, b, c, d = (v[k] for k in ("a_no_new_failure", "b_stiff_cost", "c_objective", "d_ordinary_gain"))
    listed = lambda items: "; ".join(items) if items else "none"  # noqa: E731
    excess = "none compared" if c["largest_excess_nats"] is None else f"{c['largest_excess_nats']:.1e} nats"
    rows = [
        ["(a) no new failure", f"at most {parts['a_no_new_failure']['new_failures_allowed']}",
         f"new: {listed(a['new_failures'])}. Not converged under today's: {listed(a['today_failures'])}. "
         f"Under the choice: {listed(a['per_fit_failures'])}", word(a["passes"])],
        ["(b) stiff models, per_fit / today", f"{parts['b_stiff_cost']['kept_today_solver_limit']}, or "
         f"{parts['b_stiff_cost']['restarted_limit']} after a restart",
         f"worst {b['worst_ratio']['kept']:.2f}, {after_a_restart(b['worst_ratio']['restarted'])}. "
         f"Over: {listed(b['over'])}", word(b["passes"])],
        ["(c) objective", f"solver error {parts['c_objective']['solver_error_relative']:g} relative; estimates "
         f"{parts['c_objective']['estimate_excess_nats']:g} nats",
         f"largest solver error {c['largest_solver_error']:.1e}, largest excess {excess}. "
         f"Failing: {listed(c['failing'] + c['without_a_reference'])}", word(c["passes"])],
        ["(d) ordinary models, today / per_fit", f"geometric mean {parts['d_ordinary_gain']['geometric_mean_gain']}, "
         f"worst per_fit / today {parts['d_ordinary_gain']['worst_ratio']}",
         f"{d['geometric_mean_gain']:.2f}, worst {d['worst']['ratio']:.2f} ({d['worst']['arm']})", word(d["passes"])],
        ["same bytes at every thread count", "every arm", f"differing: {listed(v['threads']['differing'])}",
         word(v["threads"]["passes"])]]
    return table(["part", "limit", "measured", "outcome"], ["---"] * 4, rows)


def cost_block(report):
    rows = []
    for r in report["rows"]:
        what = label_of(r)
        rows.append([r["kind"], f"`{r['model']}`" + (" (dev)" if r["development"] else ""), f"`{r['optimizer']}`",
                     f"{r['today']['wall_seconds']:.2f}", f"{r['per_fit']['wall_seconds']:.2f}", f"{r['ratio']:.2f}",
                     ending(r["today"]), ending(r["per_fit"]), DID.get(what, f"`{what}`")])
    return table(["kind", "model", "optimizer", "today, s", "per_fit, s", "ratio", "iterations today",
                  "iterations per_fit", "the fit ran on"], ["---"] * 3 + ["---:"] * 5 + ["---"], rows)


def choice_block(report):
    rows = []
    for r in report["rows"]:
        choice = r["per_fit"].get("choice")
        name = [f"`{r['model']}`", f"`{r['optimizer']}`"]
        if not choice:
            rows.append(name + ["", "", "", "", ""])
            continue
        probe, restart = choice.get("probe"), choice.get("restart")
        rows.append(name + [
            f"`{choice['reason']}`" + (f": {text(choice['detail'])}" if choice.get("detail") else ""),
            f"{probe['explicit_steps']} / {probe['declared_steps']}" if probe else "",
            str(probe["explicit_failures"]) if probe else "",
            str(restart["completed_iterations"]) if restart else "",
            (f"{restart['discarded_objective_evaluations']} / {restart['discarded_gradient_evaluations']}"
             if restart else "")])
    return table(["model", "optimizer", "reason", "probe steps, explicit / today's", "failed probe solves",
                  "iterations thrown away", "objectives / gradients thrown away"],
                 ["---"] * 3 + ["---:"] * 4, rows)


def objective_block(report):
    rows = []
    for r in report["rows"]:
        cells = [f"`{r['model']}`", f"`{r['optimizer']}`"]
        tight = {}
        for arm in ("today", "per_fit"):
            tight[arm] = r[arm].get("tight", {}).get("objective")
        for arm in ("today", "per_fit"):
            cells.append("failed" if "failed" in r[arm] else f"{r[arm]['objective']:.6f}")
        for arm in ("today", "per_fit"):
            cells.append("" if tight[arm] is None or "failed" in r[arm]
                         else f"{r[arm]['objective'] - tight[arm]:+.1e}")
        cells.append("" if None in tight.values() else f"{tight['per_fit'] - tight['today']:+.1e}")
        rows.append(cells)
    return table(["model", "optimizer", "objective, today", "objective, per_fit", "today - its reference",
                  "per_fit - its reference", "references, per_fit - today"], ["---"] * 2 + ["---:"] * 5, rows)


def failures_block(report):
    lines = [f"- `{r['model']}` `{r['optimizer']}`, {arm}: {text(r[arm]['failed'])}"
             for r in report["rows"] for arm in ("today", "per_fit") if "failed" in r[arm]]
    return "\n".join(lines) if lines else "Every run returned a fit."


def blocks(report, mode):
    asset = evidence_tier.asset_name(STEM, "png", mode)
    return {"per-fit-provenance": provenance(report),
            "per-fit-verdict": verdict_block(report),
            "per-fit-figure": f"![Wall time of a fit left to choose its solver over the same fit on today's solver, "
                              f"by model and optimizer, with the declared limits](assets/{asset})",
            "per-fit-cost": cost_block(report),
            "per-fit-choice": choice_block(report),
            "per-fit-objective": objective_block(report),
            "per-fit-failures": failures_block(report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", default=".")
    evidence_tier.add_mode_argument(parser)
    parser.add_argument("--check", action="store_true", help="fail when the page is out of date, writing nothing")
    args = parser.parse_args()
    layer = Path(args.root) / LAYER
    report = json.loads(evidence_tier.report_path(layer / "reports", STEM, args.mode).read_text())
    rendered = blocks(report, args.mode)
    if args.check:
        evidence_tier.check_readme_blocks(layer, args.mode, rendered, TITLE, RECIPE,
                                          f"render_per_fit_solver.py --mode {args.mode}")
    else:
        evidence_tier.splice_readme_blocks(layer, args.mode, rendered, TITLE, RECIPE)


if __name__ == "__main__":
    main()
